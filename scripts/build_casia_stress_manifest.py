"""Append a deterministic, leak-free ``resaved_clean`` stress test from CASIA test Au images."""

from __future__ import annotations

import csv
from pathlib import Path
import random

import cv2
import numpy as np

MANIFEST_PATH = Path("data/manifest.csv")
STRESS_DIR = Path("data/casia2_stress_resaved")
QUALITIES: tuple[int, ...] = (75, 82, 90, 95)
SAMPLE_COUNT = 200
RANDOM_SEED = 42


def main() -> None:
    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(f"Manifest bulunamadı: {MANIFEST_PATH}")

    with MANIFEST_PATH.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = list(reader.fieldnames or [])
        rows = [r for r in reader if r.get("split") != "stress_test"]

    train_groups = {r["source_group"] for r in rows if r["split"] == "train"}
    test_clean = [r for r in rows if r["split"] == "test" and int(r["label"]) == 0]
    if len(test_clean) < SAMPLE_COUNT:
        raise ValueError(
            f"Test temiz görsel sayısı yetersiz: {len(test_clean)} < {SAMPLE_COUNT}"
        )

    rng = random.Random(RANDOM_SEED)
    chosen = rng.sample(test_clean, SAMPLE_COUNT)
    chosen.sort(key=lambda r: r["image_id"])

    STRESS_DIR.mkdir(parents=True, exist_ok=True)
    # Remove any stale stress files from previous runs.
    for old_file in STRESS_DIR.glob("*.jpg"):
        old_file.unlink()

    stress_rows: list[dict[str, str]] = []
    for idx, rec in enumerate(chosen, start=1):
        src_path = Path(rec["path"])
        raw = src_path.read_bytes()
        img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None or img.size == 0:
            raise RuntimeError(f"Görsel çözülemedi: {src_path}")
        q = QUALITIES[(idx - 1) % len(QUALITIES)]
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(q)])
        if not ok:
            raise RuntimeError(f"JPEG kodlama başarısız: {src_path} (Q={q})")
        out_path = STRESS_DIR / f"stress_{idx:03d}_q{q}_{src_path.stem}.jpg"
        out_path.write_bytes(buf.tobytes())

        sg = rec["source_group"]
        if sg in train_groups:
            raise RuntimeError(f"Sızıntı tespit edildi: {sg} train içinde var!")

        stress_rows.append(
            {
                "image_id": f"stress_{idx:03d}",
                "path": out_path.as_posix(),
                "label": "0",
                "source_group": sg,
                "edit_type": "resaved_clean",
                "width": str(img.shape[1]),
                "height": str(img.shape[0]),
                "split": "stress_test",
            }
        )

    all_rows = rows + stress_rows
    with MANIFEST_PATH.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    print(
        f"Stres testi eklendi: {len(stress_rows)} resaved_clean JPEG -> {STRESS_DIR} "
        f"(kaliteler={QUALITIES}, train grup kesişimi=0)"
    )
    print(f"Toplam manifest satırı: {len(all_rows)} (ana={len(rows)}, stress={len(stress_rows)})")


if __name__ == "__main__":
    main()
