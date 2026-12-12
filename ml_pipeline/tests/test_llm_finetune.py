import json
import random
from pathlib import Path

import pytest

from ml_pipeline.llm_finetune.evaluate import parse_reply, score
from ml_pipeline.llm_finetune.prepare_dataset import (
    RecordError,
    augment,
    normalize_answer,
    normalize_raw,
    prepare,
    split_of,
)
from ml_pipeline.llm_finetune.prompts import ILLEGIBLE, RAW_FIELDS, SYSTEM_PROMPT, build_messages

SAMPLES = Path(__file__).resolve().parents[1] / "llm_finetune" / "examples" / "sample_rows.jsonl"

GOLD = {
    "khewat_no": "7",
    "khatooni_no": None,
    "owner": {"name": "احمد", "relation": "ولد", "parent": "علی", "qaum": None, "sakin": None},
    "share_fraction": "1/2",
    "land_area": {"kanal": 2, "marla": 5, "sarsahi": 0},
}


def test_normalize_answer_canonicalizes() -> None:
    out = normalize_answer(
        {"khewat_no": "۷", "share_fraction": "۱ / ۲", "land_area": {"kanal": 2, "marla": 5}, "owner": None}
    )
    assert out == {**GOLD, "owner": None}


@pytest.mark.parametrize(
    "bad",
    [
        {"land_area": {"kanal": 1, "marla": 20}},
        {"land_area": {"kanal": 1, "marla": 2, "sarsahi": 9}},
        {"share_fraction": "3/2"},
        {"share_fraction": "1/0"},
        {"owner": {"name": "x", "relation": "بھائی"}},
        {"plot": "1"},
    ],
)
def test_normalize_answer_rejects_impossible_labels(bad: dict) -> None:
    with pytest.raises(RecordError):
        normalize_answer(bad)


def test_raw_must_have_text() -> None:
    with pytest.raises(RecordError):
        normalize_raw({"khewat_no": " "})


def test_split_is_by_page_and_deterministic() -> None:
    assert split_of("fard_1.jpg", 0.05, 0.15) == split_of("fard_1.jpg", 0.05, 0.15)
    names = [split_of(f"p{i}", 0.05, 0.15) for i in range(2000)]
    assert 0.11 < names.count("test") / 2000 < 0.19


def test_augment_only_nulls_what_it_blanks() -> None:
    raw = normalize_raw(
        {"khewat_no": "۷", "share_fraction": "1/2", "land_area": "2-5-0", "owner_details": "احمد ولد علی"}
    )
    rng = random.Random(1)
    for _ in range(200):
        noisy, gold = augment(raw, GOLD, rng)
        for raw_key, ans_key in [
            ("khewat_no", "khewat_no"),
            ("share_fraction", "share_fraction"),
            ("land_area", "land_area"),
            ("owner_details", "owner"),
        ]:
            if noisy[raw_key] in ("", ILLEGIBLE):
                assert gold[ans_key] is None
            else:
                assert gold[ans_key] == GOLD[ans_key]


def test_prepare_on_samples(tmp_path: Path) -> None:
    report = prepare(SAMPLES, tmp_path, augment_copies=1)
    assert report["rows_ok"] == 10 and report["rows_rejected"] == 2
    pages = {}
    for split in ("train", "val", "test"):
        for line in (tmp_path / f"{split}.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            assert row["messages"][0]["content"] == SYSTEM_PROMPT
            assert json.loads(row["messages"][2]["content"]) == row["gold"]
            pages.setdefault(row["page"], set()).add(split)
    assert all(len(s) == 1 for s in pages.values())  # no page in two splits


def test_user_message_has_fixed_keys() -> None:
    msg = json.loads(build_messages({"land_area": "2-5"})[1]["content"])
    assert list(msg) == list(RAW_FIELDS) and msg["land_area"] == "2-5" and msg["khewat_no"] == ""


def test_score_counts_invented_values() -> None:
    perfect = score([(GOLD, GOLD)])
    assert perfect["row_exact_accuracy"] == 1.0 and perfect["invented_rate"] == 0.0
    guess = {**GOLD, "khatooni_no": "12"}  # gold is null -> made up
    report = score([(GOLD, guess), (GOLD, None)])
    assert report["valid_json_rate"] == 0.5
    assert report["invented_by_field"] == {"khatooni_no": 1}
    assert report["field_accuracy"]["khewat_no"] == 0.5


def test_parse_reply() -> None:
    assert parse_reply('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_reply("nothing") is None


def test_synthetic_rows_pass_validation_and_split_by_page(tmp_path):
    from ml_pipeline.llm_finetune.prepare_dataset import normalize_answer, normalize_raw, prepare
    from ml_pipeline.llm_finetune.synthesize_rows import synthesize

    rows = synthesize(600, seed=3)
    for row in rows:
        normalize_raw(row["raw"])
        assert normalize_answer(row["correct"]) == row["correct"]
        assert row["correct"]["owner"]["name"] in row["raw"]["owner_details"]  # names copied as written, slips kept
    path = tmp_path / "synth.jsonl"
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    report = prepare(path, tmp_path / "out", augment_copies=1)
    assert report["rows_rejected"] == 0 and report["split_rows"]["test"] > 0

    def pages(split: str) -> set[str]:
        lines = (tmp_path / "out" / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
        return {json.loads(x)["page"] for x in lines}

    assert not pages("train") & pages("test")
