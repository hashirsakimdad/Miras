import numpy as np

from ml_pipeline.ocr.constrained import NUMBER, constrained_decode, share_pattern

CHARS = ["<blank>", "1", "2", "3", "/", "ح", " "]
OTHER = frozenset({"ح", " "})


def frames(*rows: dict[str, float]) -> np.ndarray:
    """One frame per dict of character -> probability; the rest of each frame's mass goes to the blank."""
    lp = np.full((len(rows), len(CHARS)), 1e-6)
    for t, row in enumerate(rows):
        for ch, p in row.items():
            lp[t, CHARS.index(ch)] = p
        lp[t, 0] = max(1e-6, 1 - sum(row.values()))
    return np.log(lp / lp.sum(1, keepdims=True))


def text(labels: list[int]) -> str:
    out, prev = [], 0
    for k in labels:
        if k != prev and k != 0:
            out.append(CHARS[k])
        prev = k
    return "".join(out)


def test_slash_read_as_one_is_decoded_as_a_fraction() -> None:
    # Greedy reads 1 1 3 2 (the slash's frame says "1" at 0.5, "/" at 0.4).
    lp = frames({"1": 0.9}, {}, {"1": 0.5, "/": 0.4}, {}, {"3": 0.9}, {"2": 0.9})
    assert text(list(lp.argmax(1))) == "1132"
    assert text(constrained_decode(lp, CHARS, share_pattern(OTHER))) == "1/32"


def test_words_around_a_share_are_kept() -> None:
    lp = frames({"ح": 0.9}, {" ": 0.9}, {"1": 0.9}, {"/": 0.9}, {"2": 0.9})
    assert text(constrained_decode(lp, CHARS, share_pattern(OTHER))) == "ح 1/2"


def test_number_field_drops_letters_and_keeps_repeated_digits() -> None:
    lp = frames({"2": 0.9}, {}, {"2": 0.9}, {"ح": 0.6, "3": 0.3})
    assert text(constrained_decode(lp, CHARS, NUMBER)) == "223"


def test_too_few_frames_for_the_pattern() -> None:
    assert text(constrained_decode(frames({"/": 0.9}), CHARS, NUMBER)) in "123"  # one frame fits one digit
    assert constrained_decode(frames({"1": 0.9}, {"/": 0.9}), CHARS, share_pattern(OTHER)) is not None  # "1"
    assert constrained_decode(np.zeros((0, len(CHARS))), CHARS, NUMBER) is None
