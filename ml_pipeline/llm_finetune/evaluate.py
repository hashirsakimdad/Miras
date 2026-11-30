"""Score the fine-tuned row parser on the held-out ``test.jsonl``.

Metrics: valid-JSON rate, per-field exact-match accuracy, whole-row accuracy, and the safety metric
**invented_rate**: how often the model returned a value where the correct answer is ``null`` (a guess). Aim for 0.

Predict with the exported GGUF on a CPU (needs ``llama-cpp-python``)::

    python -m ml_pipeline.llm_finetune.evaluate --test data/llm/prepared/test.jsonl \
        --gguf checkpoints/miras-qwen2.5-3b-q4_k_m.gguf --out data/llm/eval_report.json

or score predictions made elsewhere (the Kaggle notebook writes them): ``--predictions preds.jsonl`` with one
``{"pred": <json or raw text>}`` per test line, in the same order.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from ml_pipeline.llm_finetune.prompts import OWNER_KEYS, SYSTEM_PROMPT, user_message

FIELDS: tuple[str, ...] = ("khewat_no", "khatooni_no", "share_fraction", "land_area") + tuple(
    f"owner.{k}" for k in OWNER_KEYS
)


def parse_reply(text: str) -> dict[str, Any] | None:
    text = (text or "").strip()
    for candidate in (text, text[text.find("{") : text.rfind("}") + 1] if "{" in text else ""):
        try:
            value = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return None


def get_field(answer: dict[str, Any] | None, field: str) -> Any:
    if answer is None:
        return None
    if field.startswith("owner."):
        owner = answer.get("owner")
        return owner.get(field.split(".", 1)[1]) if isinstance(owner, dict) else None
    value = answer.get(field)
    if field == "land_area" and isinstance(value, dict):
        try:
            return {k: int(value.get(k, 0) or 0) for k in ("kanal", "marla", "sarsahi")}
        except (TypeError, ValueError):
            return value
    if isinstance(value, str):
        return value.strip() or None
    return value


def score(pairs: Iterable[tuple[dict[str, Any], dict[str, Any] | None]]) -> dict[str, Any]:
    n = valid = rows_exact = 0
    correct = dict.fromkeys(FIELDS, 0)
    gold_null = dict.fromkeys(FIELDS, 0)
    invented = dict.fromkeys(FIELDS, 0)
    for gold, pred in pairs:
        n += 1
        valid += pred is not None
        all_ok = True
        for f in FIELDS:
            g, p = get_field(gold, f), get_field(pred, f)
            if g == p:
                correct[f] += 1
            else:
                all_ok = False
            if g is None:
                gold_null[f] += 1
                invented[f] += p is not None
        rows_exact += all_ok
    total_null = sum(gold_null.values())
    return {
        "rows": n,
        "valid_json_rate": valid / n if n else 0.0,
        "row_exact_accuracy": rows_exact / n if n else 0.0,
        "field_accuracy": {f: correct[f] / n if n else 0.0 for f in FIELDS},
        "invented_rate": sum(invented.values()) / total_null if total_null else 0.0,
        "invented_by_field": {f: invented[f] for f in FIELDS if invented[f]},
    }


def gguf_predictor(path: Path, n_ctx: int = 2048, n_threads: int | None = None) -> Callable[[dict[str, str]], str]:
    from llama_cpp import Llama

    llm = Llama(model_path=str(path), n_ctx=n_ctx, n_threads=n_threads, verbose=False)

    def predict(raw: dict[str, str]) -> str:
        out = llm.create_chat_completion(
            messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_message(raw)}],
            temperature=0.0,
            max_tokens=384,
            response_format={"type": "json_object"},
        )
        return out["choices"][0]["message"]["content"] or ""

    return predict


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--test", type=Path, required=True)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--gguf", type=Path)
    group.add_argument("--predictions", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    tests = [json.loads(line) for line in args.test.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.gguf:
        predict = gguf_predictor(args.gguf)
        preds = []
        for i, t in enumerate(tests, 1):
            preds.append(predict(t["raw"]))
            if i % 25 == 0:
                print(f"{i}/{len(tests)}")
    else:
        lines = [json.loads(line) for line in args.predictions.read_text(encoding="utf-8").splitlines() if line]
        preds = [p["pred"] if isinstance(p["pred"], str) else json.dumps(p["pred"]) for p in lines]
        if len(preds) != len(tests):
            raise SystemExit(f"{len(preds)} predictions for {len(tests)} test rows")
    report = score((t["gold"], parse_reply(p)) for t, p in zip(tests, preds, strict=True))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
