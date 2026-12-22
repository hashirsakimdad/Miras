"""Run real photos through the live API (upload -> restore -> audit) and check the safety rules on each.

For every image this records: damage-mask ratio, locked tiles, rows found, amber/illegible fields, audit status,
and whether the pixel lock held (restored == cleaned binary wherever mask == 0, Core Rule 1). It also writes a
contact sheet (page | damage overlay) so a person can judge whether the mask found real damage.

    python -m ml_pipeline.evaluation.real_page_run data/samples/real_pages --out data/validation/real_run

Uses its own store under ``--out`` so test documents do not mix with the clerks' records. The LLM is off: these
checks are about the vision pipeline, and the audit math does not use it.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


def _read_png(path: Path) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    return img


def _thumb(img: np.ndarray, height: int) -> np.ndarray:
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    scale = height / img.shape[0]
    return cv2.resize(img, (max(1, int(img.shape[1] * scale)), height), interpolation=cv2.INTER_AREA)


def _damage_view(dewarped: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """The cleaned page with the damage mask in red, so tears and holes can be judged by eye."""
    out = dewarped.copy()
    sel = mask > 0
    red = np.zeros_like(out)
    red[:] = (40, 40, 230)
    out[sel] = cv2.addWeighted(out, 0.4, red, 0.6, 0)[sel]
    return out


def run(image_dir: Path, out_dir: Path, limit: int | None) -> list[dict]:
    store = out_dir / "store"
    os.environ["LOCAL_STORE_DIR"] = str(store.resolve())
    os.environ["LLM_PROVIDER"] = "none"
    for var in ("SUPABASE_URL", "SUPABASE_SERVICE_ROLE_KEY"):
        os.environ.pop(var, None)

    from fastapi.testclient import TestClient

    from backend.app.config import get_settings

    get_settings.cache_clear()
    from backend.app.main import app

    files = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)[:limit]
    results: list[dict] = []
    tiles: list[np.ndarray] = []
    with TestClient(app) as client:
        for path in files:
            t0 = time.perf_counter()
            r = client.post("/api/documents/upload", files={"file": (path.name, path.read_bytes())})
            r.raise_for_status()
            doc_id = r.json()["id"]
            r = client.post(f"/api/documents/{doc_id}/restore")
            if r.status_code != 200:
                results.append({"file": path.name, "error": f"restore {r.status_code}: {r.text[:200]}"})
                print(f"{path.name}: restore failed {r.status_code}")
                continue
            doc = r.json()
            audit = client.post(f"/api/documents/{doc_id}/audit")
            seconds = time.perf_counter() - t0

            blobs = store / doc_id / "blobs"
            binary = _read_png(blobs / "binary.png")
            restored = _read_png(blobs / "restored.png")
            mask = _read_png(blobs / "mask.png") > 0
            changed_outside_mask = int(((binary != restored) & ~mask).sum())

            rows = doc["record"]["rows"]
            audit_status = audit.json()["audit"]["status"] if audit.status_code == 200 else f"http {audit.status_code}"
            row = {
                "file": path.name,
                "size": [doc["width"], doc["height"]],
                "mask_ratio": doc["mask_ratio"],
                "locked_tiles": len(doc["locked_tiles"]),
                "model_used": doc["model_used"],
                "rows": len(rows),
                # Amber = restored by the model; flagged = everything the clerk must check (restored or OCR-unsure).
                "amber_fields": sum(len(x["reconstructed_flags"]) for x in rows),
                "low_confidence_fields": sum(len(x["low_confidence_fields"]) for x in rows),
                "flagged_fields": sum(
                    len(set(x["reconstructed_flags"]) | set(x["low_confidence_fields"])) for x in rows
                ),
                "illegible_fields": sum(len(x["illegible_fields"]) for x in rows),
                "audit_status": audit_status,
                "pixels_changed_outside_mask": changed_outside_mask,
                "seconds": round(seconds, 1),
            }
            results.append(row)
            print(json.dumps(row, ensure_ascii=False))

            dewarped = _read_png(blobs / "dewarped.png")
            pair = np.hstack([_thumb(dewarped, 300), _thumb(_damage_view(dewarped, mask), 300)])
            label = f"{path.name}  mask {row['mask_ratio']:.1%}  rows {row['rows']}"
            cv2.putText(pair, label, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(pair, label, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(pair)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_sheets(tiles, out_dir)
    return results


def _write_sheets(tiles: list[np.ndarray], out_dir: Path, per_sheet: int = 12, width: int = 1800) -> None:
    for n in range(0, len(tiles), per_sheet):
        rows, line, line_w = [], [], 0
        for tile in tiles[n : n + per_sheet]:
            if line and line_w + tile.shape[1] > width:
                rows.append(line)
                line, line_w = [], 0
            line.append(tile)
            line_w += tile.shape[1] + 8
        if line:
            rows.append(line)
        strips = []
        for line in rows:
            strip = np.full((300, width, 3), 255, np.uint8)
            x = 0
            for tile in line:
                w = min(tile.shape[1], width - x)
                strip[:, x : x + w] = tile[:, :w]
                x += w + 8
            strips.append(strip)
            strips.append(np.full((8, width, 3), 255, np.uint8))
        cv2.imwrite(str(out_dir / f"sheet_{n // per_sheet + 1:02d}.png"), np.vstack(strips))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("image_dir", type=Path)
    parser.add_argument("--out", type=Path, default=Path("data/validation/real_run"))
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    results = run(args.image_dir, args.out, args.limit)
    ok = [r for r in results if "error" not in r]
    print(
        f"\n{len(ok)}/{len(results)} pages processed. "
        f"Pixel lock broken on {sum(r['pixels_changed_outside_mask'] > 0 for r in ok)} pages. "
        f"Rows found on {sum(r['rows'] > 0 for r in ok)} pages (none of these are register tables). "
        f"Mean mask {np.mean([r['mask_ratio'] for r in ok]):.1%}."
    )


if __name__ == "__main__":
    main()
