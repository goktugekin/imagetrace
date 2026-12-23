"""Dataset scanning, hygiene, audit, and leak-free splitting for ImageTrace (Faz 1).

Supports three input modes:
- ``--raw-dir``      : ``clean/``, ``resaved_clean/``, ``splice/``, ``copy_move/``
- ``--metadata-csv`` : Explicit manifest source CSV with optional ``extra_source_groups``
- ``--casia-dir``    : CASIA v2.0 ``Au/`` and ``Tp/`` layout with JPEG & source-link checks

Validates JPEG integrity via SOI header + OpenCV decode, rejects exact and
cross-label duplicates using SHA-256, merges multi-source links via Union-Find,
audits resolution / JPEG DQT shortcut-learning biases, and writes a locked
``manifest.csv`` using StratifiedGroupKFold with edit_type-aware fold selection.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

DEFAULT_RAW_DIR = Path("data/raw")
DEFAULT_AUDIT_PATH = Path("reports/data_audit.json")
DEFAULT_MANIFEST_PATH = Path("data/manifest.csv")
DEFAULT_N_SPLITS = 5
DEFAULT_RANDOM_STATE = 42

JPEG_SOI = b"\xff\xd8\xff"
MAX_SCAN_FILE_BYTES = 50 * 1024 * 1024

MANIFEST_COLUMNS: tuple[str, ...] = (
    "image_id",
    "path",
    "label",
    "source_group",
    "edit_type",
    "width",
    "height",
    "split",
)

FOLDER_SPEC: dict[str, tuple[int, str]] = {
    "clean": (0, "none"),
    "resaved_clean": (0, "resaved_clean"),
    "splice": (1, "splice"),
    "copy_move": (1, "copy_move"),
}

_VARIANT_SUFFIXES: tuple[str, ...] = (
    "_resaved_clean",
    "_copy_move",
    "_copymove",
    "_original",
    "_clean",
    "_orig",
    "_splice",
    "_spliced",
    "_edited",
    "_edit",
    "_tampered",
    "_resaved",
    "_cm",
    "_tp",
    "_au",
)

_CASIA_AU_RE = re.compile(r"^au_([a-z]{3})_(\d+)$", re.IGNORECASE)
_CASIA_TP_RE = re.compile(
    r"^tp_([ds])_.*_([a-z]{3})(\d{5})_([a-z]{3})(\d{5})_\d+$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class JpegInfo:
    width: int
    height: int
    file_size_bytes: int
    sha256: str
    jpeg_luma_q_mean: float | None
    jpeg_dqt_sig: str
    bytes_per_pixel: float


@dataclass(frozen=True)
class ScannedImage:
    image_id: str
    path: str
    label: int
    source_group: str
    edit_type: str
    width: int
    height: int
    file_size_bytes: int
    sha256: str
    jpeg_luma_q_mean: float | None
    jpeg_dqt_sig: str
    bytes_per_pixel: float


@dataclass(frozen=True)
class ManifestRow:
    image_id: str
    path: str
    label: int
    source_group: str
    edit_type: str
    width: int
    height: int
    split: str


@dataclass(frozen=True)
class RejectedFile:
    path: str
    reason: str


@dataclass(frozen=True)
class ScanResult:
    accepted: list[ScannedImage]
    rejected: list[RejectedFile]


class _UnionFind:
    """Disjoint-set structure for merging multi-source image links."""

    def __init__(self) -> None:
        self._parent: dict[str, str] = {}

    def add(self, key: str) -> None:
        if key not in self._parent:
            self._parent[key] = key

    def find(self, key: str) -> str:
        root = key
        while self._parent[root] != root:
            root = self._parent[root]
        while self._parent[key] != key:
            nxt = self._parent[key]
            self._parent[key] = root
            key = nxt
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        # Always keep the lexicographically smallest tag as canonical group ID.
        if ra < rb:
            self._parent[rb] = ra
        else:
            self._parent[ra] = rb


def _merge_linked_groups(
    images: list[ScannedImage],
    source_tags_list: list[list[str]],
) -> list[ScannedImage]:
    """Assign each image the canonical connected-component source_group."""
    uf = _UnionFind()
    for tags in source_tags_list:
        for tag in tags:
            uf.add(tag)
        for tag in tags[1:]:
            uf.union(tags[0], tag)

    merged: list[ScannedImage] = []
    for img, tags in zip(images, source_tags_list):
        canonical = uf.find(tags[0]) if tags else img.source_group
        merged.append(replace(img, source_group=canonical))
    return merged


def _normalize_group_tag(raw_tag: str) -> str:
    tag = raw_tag.strip().lower()
    if tag.isdigit():
        return f"g{tag}"
    return tag


def infer_source_group(file_path: Path) -> str:
    """Infer a canonical source_group ID by stripping known variant suffixes."""
    stem = file_path.stem.strip().lower()
    changed = True
    while changed:
        changed = False
        for suffix in _VARIANT_SUFFIXES:
            if stem.endswith(suffix) and len(stem) > len(suffix):
                stem = stem[: -len(suffix)]
                changed = True
                break
    return _normalize_group_tag(stem)


def _read_jpeg_dqt(raw_bytes: bytes) -> tuple[float | None, str]:
    """Extract JPEG luminance quantization mean and a short DQT signature."""
    try:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            quant = getattr(im, "quantization", None)
    except Exception:
        return None, "unknown"

    if not isinstance(quant, dict) or not quant:
        return None, "unknown"

    luma_mean: float | None = None
    luma_table = quant.get(0)
    if luma_table:
        luma_mean = round(sum(luma_table) / len(luma_table), 3)

    canonical = tuple(
        (int(table_id), tuple(int(v) for v in values))
        for table_id, values in sorted(quant.items())
    )
    sig = hashlib.sha256(repr(canonical).encode("ascii")).hexdigest()[:8]
    return luma_mean, sig


def inspect_jpeg(file_path: Path) -> JpegInfo:
    """Validate JPEG header + OpenCV decode and extract size, SHA-256, and DQT metadata."""
    try:
        raw_bytes = file_path.read_bytes()
    except OSError as exc:
        raise ValueError("read_error") from exc

    if not raw_bytes:
        raise ValueError("empty_file")
    if len(raw_bytes) > MAX_SCAN_FILE_BYTES:
        raise ValueError("file_too_large")
    if not raw_bytes.startswith(JPEG_SOI):
        raise ValueError("not_jpeg_header")

    buffer = np.frombuffer(raw_bytes, dtype=np.uint8)
    try:
        image = cv2.imdecode(buffer, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    except cv2.error as exc:
        raise ValueError("decode_failed") from exc

    if image is None or image.size == 0:
        raise ValueError("decode_failed")

    height, width = image.shape[:2]
    file_size = len(raw_bytes)
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    luma_q_mean, dqt_sig = _read_jpeg_dqt(raw_bytes)
    bytes_per_pixel = round(file_size / float(width * height), 4)
    return JpegInfo(
        width=width,
        height=height,
        file_size_bytes=file_size,
        sha256=sha256,
        jpeg_luma_q_mean=luma_q_mean,
        jpeg_dqt_sig=dqt_sig,
        bytes_per_pixel=bytes_per_pixel,
    )


def _relative_posix(file_path: Path, base_dir: Path) -> str:
    try:
        return file_path.resolve().relative_to(base_dir.resolve()).as_posix()
    except ValueError:
        return file_path.as_posix()


def _check_duplicate(
    sha256: str,
    rel_path: str,
    label: int,
    seen_hashes: dict[str, tuple[str, int]],
) -> str | None:
    if sha256 in seen_hashes:
        first_path, first_label = seen_hashes[sha256]
        if first_label != label:
            return f"cross_label_duplicate_of:{first_path}"
        return f"exact_duplicate_of:{first_path}"
    seen_hashes[sha256] = (rel_path, label)
    return None


def _reindex_images(images: list[ScannedImage]) -> list[ScannedImage]:
    return [
        replace(img, image_id=f"img_{idx + 1:03d}")
        for idx, img in enumerate(images)
    ]


def scan_raw_dataset(
    raw_dir: Path = DEFAULT_RAW_DIR,
    *,
    base_dir: Path | None = None,
) -> ScanResult:
    """Scan raw dataset folders deterministically with integrity and duplicate checks."""
    resolved_base = base_dir if base_dir is not None else Path.cwd()
    accepted: list[ScannedImage] = []
    rejected: list[RejectedFile] = []
    seen_hashes: dict[str, tuple[str, int]] = {}

    for folder_name, (label, edit_type) in FOLDER_SPEC.items():
        subdir = raw_dir / folder_name
        if not subdir.is_dir():
            continue

        candidates = [
            p
            for p in subdir.rglob("*")
            if p.is_file() and not p.name.startswith(".")
        ]
        candidates.sort(key=lambda p: _relative_posix(p, resolved_base))

        for file_path in candidates:
            rel_path = _relative_posix(file_path, resolved_base)
            try:
                info = inspect_jpeg(file_path)
            except ValueError as exc:
                rejected.append(RejectedFile(path=rel_path, reason=str(exc)))
                continue

            dup_reason = _check_duplicate(info.sha256, rel_path, label, seen_hashes)
            if dup_reason is not None:
                rejected.append(RejectedFile(path=rel_path, reason=dup_reason))
                continue

            accepted.append(
                ScannedImage(
                    image_id=f"img_{len(accepted) + 1:03d}",
                    path=rel_path,
                    label=label,
                    source_group=infer_source_group(file_path),
                    edit_type=edit_type,
                    width=info.width,
                    height=info.height,
                    file_size_bytes=info.file_size_bytes,
                    sha256=info.sha256,
                    jpeg_luma_q_mean=info.jpeg_luma_q_mean,
                    jpeg_dqt_sig=info.jpeg_dqt_sig,
                    bytes_per_pixel=info.bytes_per_pixel,
                )
            )

    return ScanResult(accepted=accepted, rejected=rejected)


def scan_metadata_csv(
    csv_path: Path,
    *,
    base_dir: Path | None = None,
) -> ScanResult:
    """Load an explicit metadata CSV with optional pipe-separated ``extra_source_groups``."""
    resolved_base = base_dir if base_dir is not None else Path.cwd()
    accepted: list[ScannedImage] = []
    source_tags_list: list[list[str]] = []
    rejected: list[RejectedFile] = []
    seen_hashes: dict[str, tuple[str, int]] = {}

    required_cols = {"path", "label", "source_group", "edit_type"}
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = set(reader.fieldnames or [])
        missing = sorted(required_cols - fieldnames)
        if missing:
            raise ValueError(f"metadata CSV içinde eksik sütunlar: {', '.join(missing)}")
        raw_rows = list(reader)

    raw_rows.sort(key=lambda r: (r.get("path") or "").strip())
    for row in raw_rows:
        raw_path_text = (row.get("path") or "").strip()
        if not raw_path_text:
            rejected.append(RejectedFile(path="<boş>", reason="missing_path"))
            continue

        file_path = Path(raw_path_text)
        if not file_path.is_absolute():
            candidate = resolved_base / file_path
            if not candidate.exists():
                candidate = csv_path.parent / file_path
            file_path = candidate
        rel_path = _relative_posix(file_path, resolved_base)

        try:
            label = int((row.get("label") or "").strip())
            if label not in (0, 1):
                raise ValueError("invalid_label")
        except ValueError:
            rejected.append(RejectedFile(path=rel_path, reason="invalid_label"))
            continue

        edit_type = (row.get("edit_type") or "").strip() or ("none" if label == 0 else "splice")
        primary_group = _normalize_group_tag(row.get("source_group") or "")
        if not primary_group:
            primary_group = infer_source_group(file_path)

        extra_raw = (row.get("extra_source_groups") or "").strip()
        tags = [primary_group]
        if extra_raw:
            for part in extra_raw.split("|"):
                cleaned = _normalize_group_tag(part)
                if cleaned and cleaned not in tags:
                    tags.append(cleaned)

        try:
            info = inspect_jpeg(file_path)
        except ValueError as exc:
            rejected.append(RejectedFile(path=rel_path, reason=str(exc)))
            continue

        dup_reason = _check_duplicate(info.sha256, rel_path, label, seen_hashes)
        if dup_reason is not None:
            rejected.append(RejectedFile(path=rel_path, reason=dup_reason))
            continue

        accepted.append(
            ScannedImage(
                image_id=f"img_{len(accepted) + 1:03d}",
                path=rel_path,
                label=label,
                source_group=primary_group,
                edit_type=edit_type,
                width=info.width,
                height=info.height,
                file_size_bytes=info.file_size_bytes,
                sha256=info.sha256,
                jpeg_luma_q_mean=info.jpeg_luma_q_mean,
                jpeg_dqt_sig=info.jpeg_dqt_sig,
                bytes_per_pixel=info.bytes_per_pixel,
            )
        )
        source_tags_list.append(tags)

    merged = _reindex_images(_merge_linked_groups(accepted, source_tags_list))
    return ScanResult(accepted=merged, rejected=rejected)


def _find_subdir_case_insensitive(parent: Path, target_name: str) -> Path | None:
    target_lower = target_name.lower()
    if not parent.is_dir():
        return None
    for child in parent.iterdir():
        if child.is_dir() and child.name.lower() == target_lower:
            return child
    return None


def _parse_casia_filename(file_path: Path, is_authentic: bool) -> tuple[str, list[str], bool]:
    """Return (edit_type, source_tags, parsed_ok) for a CASIA v2.0 filename."""
    stem = file_path.stem.strip()
    if is_authentic:
        match = _CASIA_AU_RE.match(stem)
        if match:
            tag = f"{match.group(1).lower()}_{match.group(2)}"
            return "none", [tag], True
        return "none", [stem.lower()], False

    match = _CASIA_TP_RE.match(stem)
    if match:
        kind = match.group(1).upper()
        edit_type = "splice" if kind == "D" else "copy_move"
        tag1 = f"{match.group(2).lower()}_{match.group(3)}"
        tag2 = f"{match.group(4).lower()}_{match.group(5)}"
        tags = [tag1] if tag1 == tag2 else [tag1, tag2]
        return edit_type, tags, True

    stem_upper = stem.upper()
    edit_type = "copy_move" if stem_upper.startswith("TP_S_") else "splice"
    return edit_type, [stem.lower()], False


def scan_casia_v2(
    casia_dir: Path,
    *,
    base_dir: Path | None = None,
    verified_only: bool = False,
) -> tuple[ScanResult, dict[str, Any]]:
    """Scan a CASIA v2.0 directory (Au/ and Tp/) with JPEG checks and Union-Find grouping."""
    resolved_base = base_dir if base_dir is not None else Path.cwd()
    au_dir = _find_subdir_case_insensitive(casia_dir, "Au")
    tp_dir = _find_subdir_case_insensitive(casia_dir, "Tp")
    if au_dir is None or tp_dir is None:
        raise ValueError(
            f"CASIA v2.0 klasörü içinde 'Au' ve 'Tp' alt klasörleri bulunamadı: {casia_dir}"
        )

    accepted_au: list[ScannedImage] = []
    au_tags_list: list[list[str]] = []
    known_au_tags: set[str] = set()
    rejected: list[RejectedFile] = []
    seen_hashes: dict[str, tuple[str, int]] = {}

    au_files = sorted(
        (p for p in au_dir.rglob("*") if p.is_file() and not p.name.startswith(".")),
        key=lambda p: _relative_posix(p, resolved_base),
    )
    for file_path in au_files:
        rel_path = _relative_posix(file_path, resolved_base)
        try:
            info = inspect_jpeg(file_path)
        except ValueError as exc:
            rejected.append(RejectedFile(path=rel_path, reason=str(exc)))
            continue

        dup_reason = _check_duplicate(info.sha256, rel_path, 0, seen_hashes)
        if dup_reason is not None:
            rejected.append(RejectedFile(path=rel_path, reason=dup_reason))
            continue

        edit_type, tags, _ = _parse_casia_filename(file_path, is_authentic=True)
        known_au_tags.update(tags)
        accepted_au.append(
            ScannedImage(
                image_id="pending",
                path=rel_path,
                label=0,
                source_group=tags[0],
                edit_type=edit_type,
                width=info.width,
                height=info.height,
                file_size_bytes=info.file_size_bytes,
                sha256=info.sha256,
                jpeg_luma_q_mean=info.jpeg_luma_q_mean,
                jpeg_dqt_sig=info.jpeg_dqt_sig,
                bytes_per_pixel=info.bytes_per_pixel,
            )
        )
        au_tags_list.append(tags)

    accepted_tp: list[ScannedImage] = []
    tp_tags_list: list[list[str]] = []
    verified_tampered = 0
    unverified_tampered = 0

    tp_files = sorted(
        (p for p in tp_dir.rglob("*") if p.is_file() and not p.name.startswith(".")),
        key=lambda p: _relative_posix(p, resolved_base),
    )
    for file_path in tp_files:
        rel_path = _relative_posix(file_path, resolved_base)
        try:
            info = inspect_jpeg(file_path)
        except ValueError as exc:
            rejected.append(RejectedFile(path=rel_path, reason=str(exc)))
            continue

        dup_reason = _check_duplicate(info.sha256, rel_path, 1, seen_hashes)
        if dup_reason is not None:
            rejected.append(RejectedFile(path=rel_path, reason=dup_reason))
            continue

        edit_type, tags, parsed_ok = _parse_casia_filename(file_path, is_authentic=False)
        is_verified = parsed_ok and any(tag in known_au_tags for tag in tags)
        if is_verified:
            verified_tampered += 1
        else:
            unverified_tampered += 1
            if verified_only:
                rejected.append(
                    RejectedFile(path=rel_path, reason="unverified_casia_source_link")
                )
                continue

        accepted_tp.append(
            ScannedImage(
                image_id="pending",
                path=rel_path,
                label=1,
                source_group=tags[0],
                edit_type=edit_type,
                width=info.width,
                height=info.height,
                file_size_bytes=info.file_size_bytes,
                sha256=info.sha256,
                jpeg_luma_q_mean=info.jpeg_luma_q_mean,
                jpeg_dqt_sig=info.jpeg_dqt_sig,
                bytes_per_pixel=info.bytes_per_pixel,
            )
        )
        tp_tags_list.append(tags)

    all_images = accepted_au + accepted_tp
    all_tags = au_tags_list + tp_tags_list
    merged = _reindex_images(_merge_linked_groups(all_images, all_tags))

    casia_meta: dict[str, Any] = {
        "source_mode": "casia_v2",
        "verified_only": verified_only,
        "authentic_accepted": len(accepted_au),
        "verified_tampered_count": verified_tampered,
        "unverified_tampered_count": unverified_tampered,
        "tampered_accepted": len(accepted_tp),
    }
    return ScanResult(accepted=merged, rejected=rejected), casia_meta


def assign_splits(
    accepted: list[ScannedImage],
    *,
    n_splits: int = DEFAULT_N_SPLITS,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> tuple[list[ManifestRow], dict[str, Any]]:
    """Assign leak-free train/test splits via StratifiedGroupKFold; prefer edit_type coverage."""
    if n_splits < 2:
        raise ValueError("n_splits en az 2 olmalıdır.")

    primary = [img for img in accepted if img.edit_type != "resaved_clean"]
    unique_groups = sorted({img.source_group for img in primary})
    if len(unique_groups) < 2:
        raise ValueError(
            "Train/test bölmesi için ana veride en az 2 farklı source_group gereklidir "
            f"(bulunan: {len(unique_groups)})."
        )

    effective_splits = min(n_splits, len(unique_groups))
    x_dummy = np.zeros(len(primary), dtype=np.int8)
    y = np.array([img.label for img in primary], dtype=np.int64)
    groups = np.array([img.source_group for img in primary], dtype=object)
    edit_types = [img.edit_type for img in primary]
    all_primary_edit_types = set(edit_types)

    splitter = StratifiedGroupKFold(
        n_splits=effective_splits,
        shuffle=True,
        random_state=random_state,
    )
    folds = list(splitter.split(x_dummy, y, groups))

    split_warnings: list[str] = []
    if effective_splits < n_splits:
        split_warnings.append(
            f"Grup sayısı ({len(unique_groups)}) istenen kat sayısından ({n_splits}) az olduğu için "
            f"n_splits={effective_splits} olarak ayarlandı."
        )

    valid_candidates: list[tuple[tuple[int, int, int], int, np.ndarray, np.ndarray]] = []
    for fold_idx, (tr_idx, te_idx) in enumerate(folds):
        tr_classes = set(y[tr_idx].tolist())
        te_classes = set(y[te_idx].tolist())
        if {0, 1}.issubset(tr_classes) and {0, 1}.issubset(te_classes):
            tr_edits = {edit_types[int(i)] for i in tr_idx}
            te_edits = {edit_types[int(i)] for i in te_idx}
            test_full = 1 if te_edits == all_primary_edit_types else 0
            score = (test_full, len(tr_edits) + len(te_edits), -fold_idx)
            valid_candidates.append((score, fold_idx, tr_idx, te_idx))

    if valid_candidates:
        valid_candidates.sort(key=lambda item: item[0], reverse=True)
        _, selected_fold, train_idx, test_idx = valid_candidates[0]
    else:
        selected_fold = 0
        train_idx, test_idx = folds[0]
        split_warnings.append(
            "Hiçbir katta train ve test içinde iki sınıf birlikte temsil edilemedi; "
            "ilk kat (fold 0) seçildi. Daha fazla grup eklemeniz önerilir."
        )

    selected_tr_edits = {edit_types[int(i)] for i in train_idx}
    selected_te_edits = {edit_types[int(i)] for i in test_idx}
    missing_tr = sorted(all_primary_edit_types - selected_tr_edits)
    missing_te = sorted(all_primary_edit_types - selected_te_edits)
    if missing_tr or missing_te:
        split_warnings.append(
            f"edit_type kapsama uyarısı: train eksik={missing_tr}, test eksik={missing_te}."
        )

    split_by_id: dict[str, str] = {}
    for idx in train_idx:
        split_by_id[primary[int(idx)].image_id] = "train"
    for idx in test_idx:
        split_by_id[primary[int(idx)].image_id] = "test"

    rows: list[ManifestRow] = []
    for img in accepted:
        if img.edit_type == "resaved_clean":
            split_name = "stress_test"
        else:
            split_name = split_by_id[img.image_id]
        rows.append(
            ManifestRow(
                image_id=img.image_id,
                path=img.path,
                label=img.label,
                source_group=img.source_group,
                edit_type=img.edit_type,
                width=img.width,
                height=img.height,
                split=split_name,
            )
        )

    # Hard leakage guards before returning a locked split.
    train_groups = {img.source_group for img in primary if split_by_id[img.image_id] == "train"}
    test_groups = {img.source_group for img in primary if split_by_id[img.image_id] == "test"}
    group_overlap = train_groups & test_groups
    if group_overlap:
        raise RuntimeError(f"Grup sızıntısı tespit edildi (train ∩ test): {sorted(group_overlap)}")

    train_hashes = {img.sha256 for img in primary if split_by_id[img.image_id] == "train"}
    test_hashes = {img.sha256 for img in primary if split_by_id[img.image_id] == "test"}
    hash_overlap = train_hashes & test_hashes
    if hash_overlap:
        raise RuntimeError(f"Hash sızıntısı tespit edildi (train ∩ test): {len(hash_overlap)}")

    counts_by_split: dict[str, Any] = {}
    for split_name in ("train", "test", "stress_test"):
        split_rows = [r for r in rows if r.split == split_name]
        if not split_rows:
            continue
        counts_by_split[split_name] = {
            "total": len(split_rows),
            "label_counts": {
                str(lbl): cnt
                for lbl, cnt in sorted(Counter(r.label for r in split_rows).items())
            },
            "edit_type_counts": dict(sorted(Counter(r.edit_type for r in split_rows).items())),
            "unique_source_groups": len({r.source_group for r in split_rows}),
        }

    split_summary: dict[str, Any] = {
        "n_splits_requested": n_splits,
        "n_splits_used": effective_splits,
        "selected_fold": selected_fold,
        "random_state": random_state,
        "group_overlap_count": len(group_overlap),
        "hash_overlap_count": len(hash_overlap),
        "counts_by_split": counts_by_split,
        "split_warnings": split_warnings,
    }
    return rows, split_summary


def write_manifest(
    rows: list[ManifestRow],
    output_path: Path = DEFAULT_MANIFEST_PATH,
    *,
    force: bool = False,
) -> Path:
    """Write manifest.csv while protecting existing locked splits unless force=True."""
    if output_path.exists() and not force:
        raise FileExistsError(
            f"Manifest zaten kilitli: {output_path}. "
            "Mevcut bölmeyi bilerek yenilemek için --force parametresini kullanın."
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))
    return output_path


def _numeric_summary(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    arr = np.asarray(values, dtype=np.float64)
    return {
        "min": round(float(np.min(arr)), 4),
        "median": round(float(np.median(arr)), 4),
        "max": round(float(np.max(arr)), 4),
    }


def _top_counts(items: list[str], limit: int = 5) -> dict[str, int]:
    return dict(Counter(items).most_common(limit))


def build_data_audit(
    result: ScanResult,
    *,
    split_summary: dict[str, Any] | None = None,
    source_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute class-level distribution stats, shortcut warnings, and split/source metadata."""
    group_labels: dict[str, set[int]] = defaultdict(set)
    for img in result.accepted:
        group_labels[img.source_group].add(img.label)
    unpaired_groups = sum(1 for labels in group_labels.values() if len(labels) < 2)

    label_counts = {
        str(label): count
        for label, count in sorted(Counter(img.label for img in result.accepted).items())
    }
    edit_type_counts = dict(sorted(Counter(img.edit_type for img in result.accepted).items()))

    by_label: dict[str, Any] = {}
    for label in sorted({img.label for img in result.accepted}):
        items = [img for img in result.accepted if img.label == label]
        megapixels = [(img.width * img.height) / 1_000_000.0 for img in items]
        bpp_values = [img.bytes_per_pixel for img in items]
        dqt_means = [img.jpeg_luma_q_mean for img in items if img.jpeg_luma_q_mean is not None]
        resolutions = [f"{img.width}x{img.height}" for img in items]
        dqt_sigs = [img.jpeg_dqt_sig for img in items]

        by_label[str(label)] = {
            "count": len(items),
            "megapixels": _numeric_summary(megapixels),
            "top_resolutions": _top_counts(resolutions),
            "bytes_per_pixel": _numeric_summary(bpp_values),
            "jpeg_luma_q_mean": _numeric_summary(dqt_means),
            "top_dqt_signatures": _top_counts(dqt_sigs),
        }

    shortcut_warnings: list[str] = []
    if "0" in by_label and "1" in by_label:
        mp0 = by_label["0"]["megapixels"]["median"]
        mp1 = by_label["1"]["megapixels"]["median"]
        min_mp = min(mp0, mp1)
        if min_mp > 0 and (max(mp0, mp1) / min_mp) >= 1.5:
            ratio = max(mp0, mp1) / min_mp
            shortcut_warnings.append(
                f"Çözünürlük yanlılığı riski: Sınıf 0 medyan {mp0:.4f} MP, "
                f"Sınıf 1 medyan {mp1:.4f} MP (oran: {ratio:.2f}x >= 1.5x). "
                "Model manipülasyon yerine çözünürlüğü ezberleyebilir."
            )

        q0_summary = by_label["0"]["jpeg_luma_q_mean"]
        q1_summary = by_label["1"]["jpeg_luma_q_mean"]
        if q0_summary is not None and q1_summary is not None:
            q0 = q0_summary["median"]
            q1 = q1_summary["median"]
            abs_diff = abs(q0 - q1)
            rel_diff = abs_diff / max(min(q0, q1), 1e-6)
            if (rel_diff >= 0.25 and abs_diff >= 2.0) or abs_diff >= 3.0:
                shortcut_warnings.append(
                    f"JPEG sıkıştırma kalitesi yanlılığı riski: Sınıf 0 medyan DQT={q0:.3f}, "
                    f"Sınıf 1 medyan DQT={q1:.3f} (fark={abs_diff:.3f}). "
                    "Düşük DQT yüksek kalite, yüksek DQT ağır sıkıştırma demektir."
                )

        sigs0 = {
            img.jpeg_dqt_sig
            for img in result.accepted
            if img.label == 0 and img.jpeg_dqt_sig != "unknown"
        }
        sigs1 = {
            img.jpeg_dqt_sig
            for img in result.accepted
            if img.label == 1 and img.jpeg_dqt_sig != "unknown"
        }
        if sigs0 and sigs1 and not (sigs0 & sigs1):
            shortcut_warnings.append(
                "Ortak DQT imzası yok: Sınıf 0 ve Sınıf 1 görüntülerinin JPEG nicemleme "
                "tabloları hiç örtüşmüyor. Model manipülasyon yerine kayıt profilini öğrenebilir."
            )

    rejected_summary = dict(
        sorted(Counter(item.reason.split(":")[0] for item in result.rejected).items())
    )

    return {
        "summary": {
            "accepted_count": len(result.accepted),
            "rejected_count": len(result.rejected),
            "unique_source_groups": len(group_labels),
            "unpaired_source_groups_count": unpaired_groups,
            "label_counts": label_counts,
            "edit_type_counts": edit_type_counts,
        },
        "source_info": source_info,
        "by_label": by_label,
        "shortcut_warnings": shortcut_warnings,
        "split_summary": split_summary,
        "rejected_summary": rejected_summary,
        "rejected_files": [
            {"path": item.path, "reason": item.reason} for item in result.rejected
        ],
    }


def write_data_audit(
    audit: dict[str, Any],
    output_path: Path = DEFAULT_AUDIT_PATH,
) -> Path:
    """Write the dataset audit JSON report using UTF-8 encoding."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return output_path


def _print_summary(
    result: ScanResult,
    audit: dict[str, Any],
    source_label: str,
    audit_path: Path,
    manifest_path: Path | None,
) -> None:
    summary = audit["summary"]
    print(f"Veri kaynağı: {source_label}")
    print(f"Kabul edilen görüntü sayısı: {summary['accepted_count']}")
    if result.accepted:
        print(f"  Etiket dağılımı: {summary['label_counts']}")
        print(f"  Düzenleme türleri: {summary['edit_type_counts']}")
        print(
            f"  Benzersiz source_group: {summary['unique_source_groups']} "
            f"(eşleşmemiş/tek sınıflı grup: {summary['unpaired_source_groups_count']})"
        )
        print("Sınıf bazlı dağılım özeti:")
        for label_key, stats in audit["by_label"].items():
            mp = stats["megapixels"]
            bpp = stats["bytes_per_pixel"]
            q = stats["jpeg_luma_q_mean"]
            q_text = f"{q['median']:.3f}" if q is not None else "bilinmiyor"
            print(
                f"  Sınıf {label_key} (n={stats['count']}): "
                f"medyan MP={mp['median']:.4f}, bpp={bpp['median']:.4f}, "
                f"DQT={q_text}, imzalar={stats['top_dqt_signatures']}"
            )

    source_info = audit.get("source_info")
    if source_info is not None:
        print(f"Kaynak ayrıntısı: {source_info}")

    if audit["shortcut_warnings"]:
        print(f"Kestirme öğrenme (shortcut learning) uyarıları ({len(audit['shortcut_warnings'])}):")
        for warning in audit["shortcut_warnings"]:
            print(f"  [UYARI] {warning}")
    elif result.accepted:
        print("Kestirme öğrenme (shortcut learning) uyarısı: Yok.")

    split_summary = audit.get("split_summary")
    if split_summary is not None:
        print(
            f"Bölme özeti (StratifiedGroupKFold, n_splits={split_summary['n_splits_used']}, "
            f"fold={split_summary['selected_fold']}, seed={split_summary['random_state']}):"
        )
        for split_name, info in split_summary["counts_by_split"].items():
            print(
                f"  {split_name}: n={info['total']}, gruplar={info['unique_source_groups']}, "
                f"etiketler={info['label_counts']}, türler={info['edit_type_counts']}"
            )
        print(
            f"  Kesişim kontrolü: grup={split_summary['group_overlap_count']}, "
            f"hash={split_summary['hash_overlap_count']}"
        )
        for warning in split_summary["split_warnings"]:
            print(f"  [UYARI] {warning}")

    print(f"Reddedilen dosya sayısı: {summary['rejected_count']}")
    for item in result.rejected:
        print(f"  - {item.path} -> {item.reason}")
    print(f"Denetim raporu yazıldı: {audit_path}")
    if manifest_path is not None:
        print(f"Manifest yazıldı ve kilitlendi: {manifest_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="ImageTrace veri tarama, hijyen, denetim ve sızıntısız bölme (Faz 1)."
    )
    source_group = parser.add_mutually_exclusive_group()
    source_group.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help="Ham veri seti kök klasörü (varsayılan: data/raw).",
    )
    source_group.add_argument(
        "--metadata-csv",
        type=Path,
        help="Açık kaynak ilişkili metadata CSV dosyası.",
    )
    source_group.add_argument(
        "--casia-dir",
        type=Path,
        help="Au/ ve Tp/ alt klasörlerini içeren CASIA v2.0 dizini.",
    )
    parser.add_argument(
        "--verified-only",
        action="store_true",
        help="CASIA v2.0 modunda yalnızca Au/ kaynağı doğrulanabilen Tp/ görüntülerini kabul eder.",
    )
    parser.add_argument(
        "--audit-out",
        type=Path,
        default=DEFAULT_AUDIT_PATH,
        help="JSON denetim raporu çıkış yolu (varsayılan: reports/data_audit.json).",
    )
    parser.add_argument(
        "--manifest-out",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help="Manifest CSV çıkış yolu (varsayılan: data/manifest.csv).",
    )
    parser.add_argument(
        "--n-splits",
        type=int,
        default=DEFAULT_N_SPLITS,
        help="StratifiedGroupKFold kat sayısı (varsayılan: 5).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=DEFAULT_RANDOM_STATE,
        help="Rastgelelik tohumu (varsayılan: 42).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Mevcut kilitli manifest dosyasının üzerine yazmaya izin verir.",
    )
    parser.add_argument(
        "--scan-only",
        action="store_true",
        help="Bölme ve manifest yazma adımını atlar; yalnızca tarama ve denetim raporu üretir.",
    )
    args = parser.parse_args()

    source_info: dict[str, Any] | None = None
    if args.metadata_csv is not None:
        result = scan_metadata_csv(args.metadata_csv)
        source_label = f"metadata_csv:{args.metadata_csv}"
        source_info = {"source_mode": "metadata_csv", "csv_path": str(args.metadata_csv)}
    elif args.casia_dir is not None:
        result, source_info = scan_casia_v2(
            args.casia_dir,
            verified_only=args.verified_only,
        )
        source_label = f"casia_v2:{args.casia_dir}"
    else:
        result = scan_raw_dataset(args.raw_dir)
        source_label = str(args.raw_dir)

    split_summary: dict[str, Any] | None = None
    written_manifest: Path | None = None

    if not args.scan_only and result.accepted:
        rows, split_summary = assign_splits(
            result.accepted,
            n_splits=args.n_splits,
            random_state=args.random_state,
        )
        written_manifest = write_manifest(rows, args.manifest_out, force=args.force)
    elif not args.scan_only and not result.accepted:
        print("Henüz kabul edilen görüntü yok; manifest.csv oluşturulmadı.")

    audit = build_data_audit(result, split_summary=split_summary, source_info=source_info)
    write_data_audit(audit, args.audit_out)
    _print_summary(result, audit, source_label, args.audit_out, written_manifest)


if __name__ == "__main__":
    main()
