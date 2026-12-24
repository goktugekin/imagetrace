"""Build the paired clean <-> locally-edited human portrait & body dataset.

Outputs:
  data/paired_human_v4/images/<pair_id>.jpg
  data/paired_human_v4/masks/<pair_id>.png   (64x64 uint8 binary PNG: 0 or 255)
  data/paired_human_v4/paired_manifest.csv

Reuses MediaPipe FaceLandmarker, PoseLandmarker, and SelfieSegmenter helpers
from `src/forensic_explainer.py`. Inherits exact `source_group` and `split` from
`data/dataset_10k_v4/manifest.csv` wherever present and strictly excludes
`casia2_stress_resaved` stems and `external_eval_v1`/`external_eval_v2` SHA-256
hashes so there is zero train/test or benchmark leakage.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
import io
import os
from pathlib import Path
import random
import re
import shutil
import sys
import time
from collections import Counter

import cv2
import numpy as np
from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import forensic_explainer as fe  # noqa: E402

V4_ROOT = REPO_ROOT / "data" / "dataset_10k_v4"
V4_MANIFEST = V4_ROOT / "manifest.csv"
OLD_MANIFEST = REPO_ROOT / "data" / "manifest.csv"
CASIA_AU_DIR = REPO_ROOT / "data" / "casia2" / "CASIA2.0_revised" / "Au"
STRESS_DIR = REPO_ROOT / "data" / "casia2_stress_resaved"
EXT_DIRS = (
    REPO_ROOT / "data" / "external_eval_v1",
    REPO_ROOT / "data" / "external_eval_v2",
)
OUT_DIR = REPO_ROOT / "data" / "paired_human_v4"
OUT_IMAGES = OUT_DIR / "images"
OUT_MASKS = OUT_DIR / "masks"
OUT_MANIFEST = OUT_DIR / "paired_manifest.csv"

EDIT_TYPES = ("eyes", "nose", "lips", "skin", "waist", "background")
CLEAN_RESAVE_QUALITIES = (82, 88, 92, 95)
EDIT_QUALITIES = (78, 84, 90, 95)

MIN_FACE_AREA_RATIO = 0.025
MIN_PERSON_AREA_BG = 0.12
MAX_PERSON_AREA_BG = 0.75
MIN_SIDE_PX = 160
MAX_SIDE_PX = 4096
MASK_SIZE = 64

MANIFEST_FIELDS = (
    "pair_id",
    "img_path",
    "mask_path",
    "is_edited",
    "edit_type",
    "source_group",
    "split",
    "jpeg_quality",
    "width",
    "height",
)

# Ordered outer lip contour from MediaPipe FaceMesh (for crisp non-convex mask)
_OUTER_LIP_IDX = (
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375,
    291, 409, 270, 269, 267, 0, 37, 39, 40, 185,
)
_NOSE_CORE_IDX = (168, 196, 3, 236, 198, 209, 49, 48, 115, 220, 45, 4, 275, 440, 344, 278, 279, 429, 420, 456, 248, 419)


@dataclass
class Candidate:
    path: Path
    pool: str
    source_group: str
    split: str
    sha256: str
    source_origin: str
    file_bytes: int


@dataclass
class AnalyzedSource:
    cand: Candidate
    width: int
    height: int
    has_face: bool
    face_area: float
    has_waist: bool
    has_bg: bool
    person_area: float
    applicable: list[str]
    # Compact detection data needed only for chosen sources; None until generated or kept lightweight
    face_lm: list[tuple[float, float]] | None
    pose_info: fe._PoseInfo | None
    person_mask: np.ndarray | None
    face_masks: fe._FaceMasks | None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _deterministic_split(source_group: str, test_percent: int = 15) -> str:
    digest = hashlib.sha256(source_group.encode("utf-8")).hexdigest()
    return "test" if (int(digest[:8], 16) % 100) < test_percent else "train"


def _load_stress_stems() -> set[str]:
    stems: set[str] = set()
    if not STRESS_DIR.is_dir():
        return stems
    for p in STRESS_DIR.rglob("*"):
        if p.is_file():
            m = re.search(r"(Au_[a-z]+_\d+)", p.stem)
            if m:
                stems.add(m.group(1))
    return stems


def _load_external_shas() -> set[str]:
    shas: set[str] = set()
    for d in EXT_DIRS:
        if not d.is_dir():
            continue
        for p in d.rglob("*"):
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
                shas.add(_sha256_file(p))
    return shas


def _validate_v4_manifest() -> list[dict[str, str]]:
    if not V4_MANIFEST.is_file():
        raise FileNotFoundError(f"Missing v4 manifest: {V4_MANIFEST}")
    with V4_MANIFEST.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 10000:
        raise RuntimeError(f"Expected 10000 rows in v4 manifest, got {len(rows)}")
    bad = [r for r in rows if "hentai" in str(r).lower() or "anime" in str(r).lower()]
    if bad:
        raise RuntimeError(f"Found {len(bad)} anime/hentai rows in v4 manifest!")
    return rows


def _collect_candidates(
    v4_rows: list[dict[str, str]],
    stress_stems: set[str],
    ext_shas: set[str],
    rng: random.Random,
) -> list[Candidate]:
    v4_sg_split: dict[str, str] = {}
    for r in v4_rows:
        sg, sp = r["source_group"], r["split"]
        if sg in v4_sg_split and v4_sg_split[sg] != sp:
            raise RuntimeError(f"Inconsistent split for source_group {sg} in v4 manifest")
        v4_sg_split[sg] = sp

    # Lookup map from data/manifest.csv for unused CASIA2 Au_cha files
    old_cha_sg: dict[str, str] = {}
    if OLD_MANIFEST.is_file():
        with OLD_MANIFEST.open("r", encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                name = Path(r["path"]).name
                if name.startswith("Au_cha_"):
                    old_cha_sg[name] = r["source_group"]

    seen_shas: set[str] = set()
    used_v4_origins: set[str] = set()
    v4_shas_all: set[str] = {r["sha256"] for r in v4_rows if r.get("sha256")}
    candidates: list[Candidate] = []

    def _maybe_add(path: Path, pool: str, sg: str, sp: str, sha: str, origin: str, fbytes: int) -> bool:
        if not path.is_file():
            return False
        if sha in ext_shas or sha in seen_shas:
            return False
        stem_match = re.search(r"(Au_[a-z]+_\d+)", origin) or re.search(r"(Au_[a-z]+_\d+)", path.stem)
        if stem_match and stem_match.group(1) in stress_stems:
            return False
        # Enforce strict single split per source_group
        if sg in v4_sg_split and v4_sg_split[sg] != sp:
            sp = v4_sg_split[sg]
        else:
            v4_sg_split.setdefault(sg, sp)
            sp = v4_sg_split[sg]
        seen_shas.add(sha)
        candidates.append(
            Candidate(
                path=path,
                pool=pool,
                source_group=sg,
                split=sp,
                sha256=sha,
                source_origin=origin,
                file_bytes=fbytes,
            )
        )
        return True

    # 1. yuksek_kalite_cc0: deduplicate by source_group keeping highest-resolution / largest file
    cc0_by_sg: dict[str, list[dict[str, str]]] = {}
    for r in v4_rows:
        if r.get("subcategory") == "yuksek_kalite_cc0":
            cc0_by_sg.setdefault(r["source_group"], []).append(r)
    for sg in sorted(cc0_by_sg):
        best = max(
            cc0_by_sg[sg],
            key=lambda r: (
                int(r["width"]) * int(r["height"]),
                int(r.get("file_bytes", "0") or "0"),
            ),
        )
        p = V4_ROOT / best["rel_path"]
        _maybe_add(
            p,
            "yuksek_kalite_cc0",
            best["source_group"],
            best["split"],
            best["sha256"],
            best["source_origin"],
            int(best.get("file_bytes", "0") or "0"),
        )

    # 2. casia_orijinal Au_cha_* first (guaranteed human focus)
    casia_orig_rows = [r for r in v4_rows if r.get("subcategory") == "casia_orijinal"]
    casia_cha_rows = [r for r in casia_orig_rows if r.get("source_origin", "").startswith("Au_cha_")]
    casia_other_rows = [r for r in casia_orig_rows if not r.get("source_origin", "").startswith("Au_cha_")]
    for r in casia_cha_rows:
        p = V4_ROOT / r["rel_path"]
        origin = r["source_origin"]
        used_v4_origins.add(origin)
        _maybe_add(
            p,
            "casia_orijinal_cha",
            r["source_group"],
            r["split"],
            r["sha256"],
            origin,
            int(r.get("file_bytes", "0") or "0"),
        )

    # Note: do NOT skip native CASIA2 Au_cha_* just because a re-saved twin exists
    # in casia_yeniden_kayit; they inherit the exact same source_group and split from
    # v4_sg_split (zero leakage) and provide higher-quality native originals.
    # Exact SHA-256 duplicates are still skipped below.

    # 3. Additional unused CASIA2 Au_cha_*.jpg (strictly excluding stress_stems, ext_shas, v4 duplicates)
    if CASIA_AU_DIR.is_dir():
        unused_paths = sorted(CASIA_AU_DIR.glob("Au_cha_*.jpg"))
        rng.shuffle(unused_paths)
        for p in unused_paths:
            if p.name in used_v4_origins or p.stem in stress_stems:
                continue
            sha = _sha256_file(p)
            if sha in ext_shas or sha in v4_shas_all or sha in seen_shas:
                continue
            sg_stem = f"casia:{p.stem[3:]}"
            sg_cm = f"casia:{old_cha_sg[p.name]}" if p.name in old_cha_sg else None
            if sg_stem in v4_sg_split:
                sg = sg_stem
                sp = v4_sg_split[sg_stem]
            elif sg_cm and sg_cm in v4_sg_split:
                sg = sg_cm
                sp = v4_sg_split[sg_cm]
            else:
                sg = sg_cm or sg_stem
                sp = _deterministic_split(sg)
            _maybe_add(p, "casia_unused_cha", sg, sp, sha, p.name, p.stat().st_size)

    # 4. coco_kamera (1300 diverse camera images, shuffled deterministically)
    coco_rows = [r for r in v4_rows if r.get("subcategory") == "coco_kamera"]
    rng.shuffle(coco_rows)
    for r in coco_rows:
        p = V4_ROOT / r["rel_path"]
        _maybe_add(
            p,
            "coco_kamera",
            r["source_group"],
            r["split"],
            r["sha256"],
            r["source_origin"],
            int(r.get("file_bytes", "0") or "0"),
        )

    # 5. Remaining casia_orijinal (non-cha; occasionally contain people/portraits)
    rng.shuffle(casia_other_rows)
    for r in casia_other_rows:
        p = V4_ROOT / r["rel_path"]
        _maybe_add(
            p,
            "casia_orijinal_other",
            r["source_group"],
            r["split"],
            r["sha256"],
            r["source_origin"],
            int(r.get("file_bytes", "0") or "0"),
        )

    return candidates


def _read_image_bgr_pil(path: Path) -> np.ndarray | None:
    """Read image respecting EXIF orientation into BGR uint8."""
    try:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im)
            if im.mode != "RGB":
                im = im.convert("RGB")
            rgb = np.asarray(im, dtype=np.uint8)
    except Exception:
        return None
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        return None
    h, w = rgb.shape[:2]
    if min(h, w) < MIN_SIDE_PX or max(h, w) > MAX_SIDE_PX:
        return None
    if float(rgb.mean()) < 12.0:
        return None
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _detect_face_with_landmarks(
    image_rgb: np.ndarray,
    orig_shape: tuple[int, int],
) -> tuple[fe._FaceMasks | None, list[tuple[float, float]] | None]:
    """Reuse MediaPipe FaceLandmarker from `src.forensic_explainer` returning masks + landmarks."""
    landmarker = fe._get_face_landmarker()
    if landmarker is None:
        return None, None
    try:
        import mediapipe as mp

        small = fe._resize_for_landmarks(image_rgb)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=small)
        with fe._DETECTOR_LOCK:
            result = landmarker.detect(mp_image)
    except Exception:
        return None, None
    if not result or not result.face_landmarks:
        return None, None
    lm = result.face_landmarks[0]
    if len(lm) < 468:
        return None, None

    face_oval = fe._poly_mask(orig_shape, lm, fe._FACE_OVAL_IDX, convex=True)
    h, w = orig_shape
    total = float(h * w)
    face_area = float(cv2.countNonZero(face_oval)) / total
    if face_area < MIN_FACE_AREA_RATIO:
        return None, None

    left_eye = fe._poly_mask(orig_shape, lm, fe._LEFT_EYE_IDX, convex=True)
    right_eye = fe._poly_mask(orig_shape, lm, fe._RIGHT_EYE_IDX, convex=True)
    eyes = cv2.bitwise_or(left_eye, right_eye)
    eyes_dilated = fe._dilate_proportional(eyes, 0.015)

    nose = fe._poly_mask(orig_shape, lm, _NOSE_CORE_IDX, convex=True)
    lips = fe._poly_mask(orig_shape, lm, _OUTER_LIP_IDX, convex=False)

    left_cheek = fe._poly_mask(orig_shape, lm, fe._LEFT_CHEEK_IDX, convex=True)
    right_cheek = fe._poly_mask(orig_shape, lm, fe._RIGHT_CHEEK_IDX, convex=True)
    forehead = fe._poly_mask(orig_shape, lm, fe._FOREHEAD_IDX, convex=True)
    skin = cv2.bitwise_or(cv2.bitwise_or(left_cheek, right_cheek), forehead)
    exclude = cv2.bitwise_or(
        cv2.bitwise_or(eyes_dilated, fe._dilate_proportional(lips, 0.012)),
        fe._dilate_proportional(nose, 0.010),
    )
    skin = cv2.bitwise_and(cv2.bitwise_and(skin, face_oval), cv2.bitwise_not(exclude))

    ys_oval, xs_oval = np.nonzero(face_oval)
    face_cx = float(np.mean(xs_oval)) if xs_oval.size else w * 0.5
    face_h = float(ys_oval.max() - ys_oval.min() + 1) if ys_oval.size else h * 0.3

    fm = fe._FaceMasks(
        face_oval=face_oval,
        eyes=eyes,
        eye_ref=eyes_dilated,
        nose=nose,
        lips=lips,
        skin=skin,
        source="mediapipe",
        left_eye=left_eye,
        right_eye=right_eye,
        face_center_x=face_cx,
        face_height=face_h,
    )
    pts = [(float(np.clip(p.x, 0.0, 1.0) * (w - 1)), float(np.clip(p.y, 0.0, 1.0) * (h - 1))) for p in lm]
    return fm, pts


def _bbox_from_mask(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def _mask_to_64_binary(mask_float: np.ndarray, *, min_pixels: int = 4) -> np.ndarray:
    """Convert HxW float mask in [0, 1] to 64x64 uint8 binary (0/255), preserving small organs."""
    m = np.clip(np.asarray(mask_float, dtype=np.float32), 0.0, 1.0)
    if float(m.max()) <= 1e-6:
        return np.zeros((MASK_SIZE, MASK_SIZE), dtype=np.uint8)

    area_small = cv2.resize(m, (MASK_SIZE, MASK_SIZE), interpolation=cv2.INTER_AREA)
    binary = (area_small >= 0.25).astype(np.uint8) * 255
    if int(np.count_nonzero(binary)) >= min_pixels:
        return binary

    # Max-pooling fallback so tiny eye/nose/lip masks never vanish at 64x64
    h, w = m.shape[:2]
    max_small = np.zeros((MASK_SIZE, MASK_SIZE), dtype=np.float32)
    ys, xs = np.nonzero(m >= 0.20)
    if xs.size > 0:
        gy = np.clip((ys * MASK_SIZE) // h, 0, MASK_SIZE - 1)
        gx = np.clip((xs * MASK_SIZE) // w, 0, MASK_SIZE - 1)
        np.maximum.at(max_small, (gy, gx), m[ys, xs])
    binary = (max_small >= 0.20).astype(np.uint8) * 255
    if int(np.count_nonzero(binary)) < min_pixels and float(max_small.max()) > 0.0:
        # Dilate by 1 pixel on 64x64 grid around active organ pixels
        kernel = np.ones((3, 3), dtype=np.uint8)
        binary = cv2.dilate(binary, kernel, iterations=1)
    return binary


def _applicable_edits(
    face_masks: fe._FaceMasks | None,
    face_lm: list[tuple[float, float]] | None,
    pose_info: fe._PoseInfo | None,
    person_mask: np.ndarray | None,
    orig_shape: tuple[int, int],
) -> tuple[list[str], float, float]:
    h, w = orig_shape
    total = float(h * w)
    applicable: list[str] = []
    face_area = 0.0
    person_area = 0.0

    if face_masks is not None and face_lm is not None:
        face_area = float(cv2.countNonZero(face_masks.face_oval)) / total
        if face_masks.left_eye is not None and face_masks.right_eye is not None:
            le_bb = _bbox_from_mask(face_masks.left_eye)
            re_bb = _bbox_from_mask(face_masks.right_eye)
            if (
                le_bb is not None
                and re_bb is not None
                and (le_bb[2] - le_bb[0] + 1) >= 8
                and (re_bb[2] - re_bb[0] + 1) >= 8
                and cv2.countNonZero(face_masks.left_eye) >= 25
                and cv2.countNonZero(face_masks.right_eye) >= 25
            ):
                applicable.append("eyes")

        nose_bb = _bbox_from_mask(face_masks.nose)
        if nose_bb is not None and (nose_bb[2] - nose_bb[0] + 1) >= 10 and cv2.countNonZero(face_masks.nose) >= 60:
            applicable.append("nose")

        lip_bb = _bbox_from_mask(face_masks.lips)
        if lip_bb is not None and (lip_bb[2] - lip_bb[0] + 1) >= 12 and cv2.countNonZero(face_masks.lips) >= 50:
            applicable.append("lips")

        if cv2.countNonZero(face_masks.skin) >= 150:
            applicable.append("skin")

    if pose_info is not None:
        ls_x, ls_y = pose_info.left_shoulder
        rs_x, rs_y = pose_info.right_shoulder
        lh_x, lh_y = pose_info.left_hip
        rh_x, rh_y = pose_info.right_hip
        torso_h = (0.5 * (lh_y + rh_y) - 0.5 * (ls_y + rs_y)) * h
        torso_w = max(abs(ls_x - rs_x), abs(lh_x - rh_x)) * w
        waist_area = float(cv2.countNonZero(pose_info.waist_mask)) / total
        if torso_h >= 30.0 and torso_w >= 20.0 and 0.015 <= waist_area <= 0.35:
            applicable.append("waist")

    if person_mask is not None:
        person_area = float(cv2.countNonZero(person_mask)) / total
        if MIN_PERSON_AREA_BG <= person_area <= MAX_PERSON_AREA_BG:
            applicable.append("background")

    return applicable, face_area, person_area


def _feather_mask(mask_u8: np.ndarray, sigma: float) -> np.ndarray:
    m = (mask_u8.astype(np.float32) / 255.0)
    sigma = max(0.8, float(sigma))
    k = max(3, int(round(sigma * 6.0)) | 1)
    return cv2.GaussianBlur(m, (k, k), sigmaX=sigma, sigmaY=sigma)


def _edit_eyes(
    img_bgr: np.ndarray,
    fm: fe._FaceMasks,
    lm: list[tuple[float, float]],
    rng: random.Random,
) -> tuple[np.ndarray, np.ndarray]:
    h, w = img_bgr.shape[:2]
    assert fm.left_eye is not None and fm.right_eye is not None

    le_pts = np.asarray([lm[i] for i in fe._LEFT_EYE_IDX], dtype=np.float32)
    re_pts = np.asarray([lm[i] for i in fe._RIGHT_EYE_IDX], dtype=np.float32)
    out = img_bgr.copy()
    mask_f = np.zeros((h, w), dtype=np.float32)

    if rng.random() < 0.50:
        # Mode A: Iris / eye hue-saturation & crispness enhancement
        eye_mask_u8 = np.zeros((h, w), dtype=np.uint8)
        iris_mask_u8 = np.zeros((h, w), dtype=np.uint8)
        for eye_poly, eye_pts, iris_idx in (
            (fm.left_eye, le_pts, fe._LEFT_IRIS_IDX),
            (fm.right_eye, re_pts, fe._RIGHT_IRIS_IDX),
        ):
            eye_mask_u8 = cv2.bitwise_or(eye_mask_u8, eye_poly)
            if len(lm) >= 478:
                ipts = np.asarray([lm[i] for i in iris_idx], dtype=np.float32)
                cx, cy = float(ipts[:, 0].mean()), float(ipts[:, 1].mean())
                rad = max(2.5, float(np.linalg.norm(ipts[1:] - ipts[0], axis=1).mean()) * 1.15)
            else:
                cx, cy = float(eye_pts[:, 0].mean()), float(eye_pts[:, 1].mean())
                eye_h = float(eye_pts[:, 1].max() - eye_pts[:, 1].min())
                rad = max(2.5, eye_h * 0.45)
            cv2.circle(iris_mask_u8, (int(round(cx)), int(round(cy))), max(2, int(round(rad))), 255, -1)

        iris_mask_u8 = cv2.bitwise_and(iris_mask_u8, eye_mask_u8)
        eye_span = max(8.0, float(le_pts[:, 0].max() - le_pts[:, 0].min()))
        iris_alpha = _feather_mask(iris_mask_u8, max(1.0, eye_span * 0.12))
        eye_alpha = _feather_mask(eye_mask_u8, max(1.0, eye_span * 0.10))

        hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
        target_hue = rng.choice([12.0, 22.0, 58.0, 96.0, 108.0, 128.0])  # amber, hazel, green, aqua, blue, violet
        hue_mix = rng.uniform(0.45, 0.78)
        # Blend shortest circular angle on [0, 180)
        dh = ((target_hue - hsv[:, :, 0] + 90.0) % 180.0) - 90.0
        hsv[:, :, 0] = (hsv[:, :, 0] + dh * hue_mix * iris_alpha) % 180.0
        sat_boost = rng.uniform(35.0, 75.0)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] + sat_boost * iris_alpha, 0.0, 255.0)
        val_boost = rng.uniform(14.0, 32.0)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] + val_boost * iris_alpha + 8.0 * eye_alpha, 0.0, 255.0)
        modified = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

        # Mild brightening / sharpening across eye opening
        blur = cv2.GaussianBlur(modified, (0, 0), sigmaX=1.2)
        sharp = np.clip(modified.astype(np.float32) + 0.35 * (modified.astype(np.float32) - blur.astype(np.float32)), 0, 255)
        alpha = np.clip(np.maximum(eye_alpha * 0.85, iris_alpha), 0.0, 1.0)[..., None]
        out = np.clip(out.astype(np.float32) * (1.0 - alpha) + sharp * alpha, 0, 255).astype(np.uint8)
        mask_f = np.maximum(eye_alpha, _feather_mask(eye_mask_u8, max(1.2, eye_span * 0.14)))
    else:
        # Mode B: Subtle radial eye enlargement (cv2.remap with C1-smooth falloff)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        map_x = xx.copy()
        map_y = yy.copy()
        strength = rng.uniform(0.18, 0.34)
        rad_mult = rng.uniform(0.85, 1.15)
        for eye_pts in (le_pts, re_pts):
            cx = float(eye_pts[:, 0].mean())
            cy = float(eye_pts[:, 1].mean())
            ew = max(8.0, float(eye_pts[:, 0].max() - eye_pts[:, 0].min()))
            rad = ew * rad_mult
            dx = xx - cx
            dy = yy - cy
            r = np.sqrt(dx * dx + dy * dy)
            inside = r < rad
            u = np.clip(r[inside] / rad, 0.0, 1.0)
            falloff = (1.0 - u * u) ** 2
            scale = 1.0 - strength * falloff
            map_x[inside] = cx + dx[inside] * scale
            map_y[inside] = cy + dy[inside] * scale
            mask_f = np.maximum(mask_f, np.clip((1.0 - (r / (rad * 0.85))) * 1.4, 0.0, 1.0))

        out = cv2.remap(out, map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)

    return out, (mask_f >= 0.25).astype(np.float32)


def _edit_nose(
    img_bgr: np.ndarray,
    fm: fe._FaceMasks,
    lm: list[tuple[float, float]],
    rng: random.Random,
) -> tuple[np.ndarray, np.ndarray]:
    h, w = img_bgr.shape[:2]
    npts = np.asarray([lm[i] for i in _NOSE_CORE_IDX], dtype=np.float32)
    x_min, y_min = npts.min(axis=0)
    x_max, y_max = npts.max(axis=0)
    nw = max(10.0, float(x_max - x_min))
    nh = max(12.0, float(y_max - y_min))
    cx = float(lm[4][0]) if len(lm) > 4 else float(npts[:, 0].mean())
    cy = float(y_min + 0.62 * nh)

    rx = nw * rng.uniform(0.85, 1.15)
    ry = nh * rng.uniform(0.55, 0.80)
    strength = rng.uniform(0.22, 0.40)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx = xx - cx
    dy = yy - cy
    dist2 = (dx / rx) ** 2 + (dy / ry) ** 2
    inside = dist2 < 1.0
    falloff = np.zeros((h, w), dtype=np.float32)
    u = np.clip(np.sqrt(np.maximum(dist2[inside], 0.0)), 0.0, 1.0)
    falloff[inside] = (0.5 * (1.0 + np.cos(np.pi * u))) ** 1.3

    # Inverse-map horizontal pinch: destination pulls from further outward -> narrower nose
    map_x = xx + dx * strength * falloff
    map_y = yy
    out = cv2.remap(img_bgr, map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
    mask_f = np.maximum((falloff >= 0.20).astype(np.float32), (fm.nose > 0).astype(np.float32))
    return out, mask_f


def _edit_lips(
    img_bgr: np.ndarray,
    fm: fe._FaceMasks,
    lm: list[tuple[float, float]],
    rng: random.Random,
) -> tuple[np.ndarray, np.ndarray]:
    h, w = img_bgr.shape[:2]
    lpts = np.asarray([lm[i] for i in _OUTER_LIP_IDX], dtype=np.float32)
    lw = max(12.0, float(lpts[:, 0].max() - lpts[:, 0].min()))
    lh = max(6.0, float(lpts[:, 1].max() - lpts[:, 1].min()))

    if rng.random() < 0.60:
        # Mode A: Lip tint / saturation enhancement in LAB space
        lip_mask_u8 = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(lip_mask_u8, [np.round(lpts).astype(np.int32)], 255)
        alpha = _feather_mask(lip_mask_u8, max(1.0, lw * 0.045))[..., None]
        lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        tint_mode = rng.choice(["rose", "berry", "coral", "crimson"])
        if tint_mode == "rose":
            da, db, dl = rng.uniform(14, 24), rng.uniform(0, 6), rng.uniform(-10, -2)
        elif tint_mode == "berry":
            da, db, dl = rng.uniform(18, 28), rng.uniform(-10, -2), rng.uniform(-18, -8)
        elif tint_mode == "coral":
            da, db, dl = rng.uniform(14, 24), rng.uniform(8, 16), rng.uniform(-8, 2)
        else:
            da, db, dl = rng.uniform(22, 34), rng.uniform(2, 10), rng.uniform(-22, -10)
        lab[:, :, 0] = np.clip(lab[:, :, 0] + dl * alpha[:, :, 0], 0.0, 255.0)
        lab[:, :, 1] = np.clip(lab[:, :, 1] + da * alpha[:, :, 0], 0.0, 255.0)
        lab[:, :, 2] = np.clip(lab[:, :, 2] + db * alpha[:, :, 0], 0.0, 255.0)
        out = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)
        mask_f = (lip_mask_u8 > 0).astype(np.float32)
    else:
        # Mode B: Gentle vertical lip fullness warp (cv2.remap)
        cx = float(lpts[:, 0].mean())
        cy = float(lpts[:, 1].mean())
        rx = lw * rng.uniform(0.68, 0.85)
        ry = max(8.0, lh * rng.uniform(1.05, 1.35))
        strength = rng.uniform(0.18, 0.30)

        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        dx = xx - cx
        dy = yy - cy
        dist2 = (dx / rx) ** 2 + (dy / ry) ** 2
        inside = dist2 < 1.0
        falloff = np.zeros((h, w), dtype=np.float32)
        u = np.clip(np.sqrt(np.maximum(dist2[inside], 0.0)), 0.0, 1.0)
        falloff[inside] = (0.5 * (1.0 + np.cos(np.pi * u))) ** 1.2

        # Inverse-map expansion: pull color from closer to lip midline -> fuller lips
        map_x = xx
        map_y = yy - dy * strength * falloff
        out = cv2.remap(img_bgr, map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
        mask_f = np.maximum((falloff >= 0.25).astype(np.float32), (fm.lips > 0).astype(np.float32))

    return out, mask_f


def _edit_skin(
    img_bgr: np.ndarray,
    fm: fe._FaceMasks,
    rng: random.Random,
) -> tuple[np.ndarray, np.ndarray]:
    h, w = img_bgr.shape[:2]
    skin_u8 = fm.skin.copy()
    face_h = max(40.0, float(fm.face_height))
    # Slight erosion keeps eyes/lips/nose edges razor-sharp
    erode_k = max(3, int(round(face_h * 0.015)) | 1)
    if erode_k >= 3:
        cand = cv2.erode(skin_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_k, erode_k)))
        if cv2.countNonZero(cand) >= 100:
            skin_u8 = cand

    alpha = _feather_mask(skin_u8, max(1.8, face_h * 0.028))[..., None]
    # Edge-preserving bilateral + frequency-separation smoothing
    d = int(rng.choice([9, 11, 13]))
    sigma_c = rng.uniform(38.0, 68.0)
    sigma_s = rng.uniform(28.0, 48.0)
    low = cv2.bilateralFilter(img_bgr, d=d, sigmaColor=sigma_c, sigmaSpace=sigma_s)
    low = cv2.bilateralFilter(low, d=d, sigmaColor=sigma_c * 0.8, sigmaSpace=sigma_s * 0.8)

    img_f = img_bgr.astype(np.float32)
    low_f = low.astype(np.float32)
    hf_keep = rng.uniform(0.12, 0.35)
    smoothed = np.clip(low_f + hf_keep * (img_f - low_f) + rng.uniform(2.0, 7.0), 0.0, 255.0)
    out = np.clip(img_f * (1.0 - alpha) + smoothed * alpha, 0.0, 255.0).astype(np.uint8)
    mask_f = (alpha[:, :, 0] >= 0.25).astype(np.float32)
    return out, mask_f


def _edit_waist(
    img_bgr: np.ndarray,
    pose: fe._PoseInfo,
    rng: random.Random,
) -> tuple[np.ndarray, np.ndarray]:
    h, w = img_bgr.shape[:2]
    ls_x, ls_y = pose.left_shoulder[0] * (w - 1), pose.left_shoulder[1] * (h - 1)
    rs_x, rs_y = pose.right_shoulder[0] * (w - 1), pose.right_shoulder[1] * (h - 1)
    lh_x, lh_y = pose.left_hip[0] * (w - 1), pose.left_hip[1] * (h - 1)
    rh_x, rh_y = pose.right_hip[0] * (w - 1), pose.right_hip[1] * (h - 1)

    shoulder_y = 0.5 * (ls_y + rs_y)
    hip_y = 0.5 * (lh_y + rh_y)
    torso_h = max(30.0, hip_y - shoulder_y)
    half_w = max(12.0, 0.5 * max(abs(ls_x - rs_x), abs(lh_x - rh_x)))

    cx = 0.25 * (ls_x + rs_x + lh_x + rh_x)
    cy = shoulder_y + rng.uniform(0.56, 0.72) * torso_h

    rx = half_w * rng.uniform(1.45, 1.85)
    ry = torso_h * rng.uniform(0.42, 0.56)
    strength = rng.uniform(0.14, 0.26)  # max horizontal pull relative to half_w (fold-free)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx = xx - cx
    dy = yy - cy
    ux = np.clip(np.abs(dx) / rx, 0.0, 1.0)
    uy = np.clip(np.abs(dy) / ry, 0.0, 1.0)

    # Zero at spine (ux=0), peak on left/right waist flanks (ux=0.5), zero outside rx
    px = np.sin(np.pi * ux) ** 2
    py = (0.5 * (1.0 + np.cos(np.pi * uy))) ** 1.4
    weight = px * py
    shift = np.sign(dx) * (strength * half_w) * weight

    map_x = xx + shift
    map_y = yy
    out = cv2.remap(img_bgr, map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
    mask_f = (weight >= 0.20).astype(np.float32)
    return out, mask_f


def _make_studio_backdrop(h: int, w: int, rng: random.Random) -> np.ndarray:
    palettes = [
        ((232, 224, 214), (186, 178, 170)),  # warm studio beige (BGR)
        ((210, 198, 184), (120, 108, 98)),   # soft gray studio
        ((228, 206, 172), (168, 132, 92)),   # cool sky-blue gradient
        ((150, 168, 206), (78, 96, 148)),    # warm dusk backdrop
        ((182, 200, 186), (112, 138, 120)),  # soft sage backdrop
    ]
    c1, c2 = rng.choice(palettes)
    c1 = np.asarray(c1, dtype=np.float32)
    c2 = np.asarray(c2, dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    t = np.clip(0.65 * (yy / max(1, h - 1)) + 0.35 * (xx / max(1, w - 1)), 0.0, 1.0)[..., None]
    bg = c1 * (1.0 - t) + c2 * t
    # Subtle soft radial vignette & gentle film grain so it reads like a natural backdrop
    rad = np.sqrt(((xx - w * 0.5) / max(1.0, w * 0.65)) ** 2 + ((yy - h * 0.45) / max(1.0, h * 0.65)) ** 2)
    bg *= np.clip(1.08 - 0.26 * (rad ** 1.5), 0.72, 1.08)[..., None]
    np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
    bg += np_rng.normal(0.0, rng.uniform(1.0, 3.0), size=bg.shape).astype(np.float32)
    return np.clip(bg, 0.0, 255.0).astype(np.uint8)


def _edit_background(
    img_bgr: np.ndarray,
    person_mask: np.ndarray,
    rng: random.Random,
) -> tuple[np.ndarray, np.ndarray]:
    h, w = img_bgr.shape[:2]
    fg_sigma = max(1.0, min(h, w) * 0.004)
    fg_alpha = _feather_mask(person_mask, fg_sigma)[..., None]
    bg_alpha = 1.0 - fg_alpha

    r = rng.random()
    if r < 0.45:
        # Mode A: Strong bokeh blur + mild exposure shift
        sigma = max(4.0, min(h, w) * rng.uniform(0.016, 0.032))
        bg = cv2.GaussianBlur(img_bgr, (0, 0), sigmaX=sigma, sigmaY=sigma).astype(np.float32)
        gain = rng.uniform(0.80, 1.18)
        bg = np.clip(bg * gain, 0.0, 255.0)
    elif r < 0.75:
        # Mode B: Background relight / color-grade + mild blur
        bg_u8 = cv2.GaussianBlur(img_bgr, (0, 0), sigmaX=rng.uniform(1.5, 3.8))
        hsv = cv2.cvtColor(bg_u8, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 0] = (hsv[:, :, 0] + rng.uniform(-22.0, 22.0)) % 180.0
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * rng.uniform(0.35, 1.35), 0.0, 255.0)
        v_gain = rng.choice([rng.uniform(0.58, 0.80), rng.uniform(1.14, 1.32)])
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] * v_gain, 0.0, 255.0)
        bg = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
    else:
        # Mode C: Soft studio backdrop replacement
        bg = _make_studio_backdrop(h, w, rng).astype(np.float32)

    out = np.clip(img_bgr.astype(np.float32) * fg_alpha + bg * bg_alpha, 0.0, 255.0).astype(np.uint8)
    mask_f = (person_mask == 0).astype(np.float32)
    return out, mask_f


def _save_jpeg_rgb(img_bgr: np.ndarray, dest: Path, quality: int) -> None:
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    Image.fromarray(rgb, mode="RGB").save(
        dest,
        format="JPEG",
        quality=int(quality),
        subsampling=2,
        optimize=False,
    )


def _save_clean_orig(src_path: Path, img_bgr: np.ndarray, dest: Path) -> str:
    if src_path.suffix.lower() in {".jpg", ".jpeg"}:
        try:
            with Image.open(src_path) as im:
                if im.format == "JPEG" and im.mode == "RGB":
                    shutil.copyfile(src_path, dest)
                    return "native"
        except Exception:
            pass
    _save_jpeg_rgb(img_bgr, dest, 95)
    return "95"


def _save_mask_png(mask64: np.ndarray, dest: Path) -> None:
    Image.fromarray(mask64.astype(np.uint8), mode="L").save(dest, format="PNG")


def _select_sources(analyzed: list[AnalyzedSource], max_sources: int, rng: random.Random) -> list[AnalyzedSource]:
    """Select up to `max_sources` unique human photos prioritizing high-res CC0 & rare waist/bg poses."""
    if len(analyzed) <= max_sources:
        return analyzed

    chosen: list[AnalyzedSource] = []
    chosen_shas: set[str] = set()

    def _add_bucket(items: list[AnalyzedSource], limit: int | None = None) -> None:
        pool_items = [x for x in items if x.cand.sha256 not in chosen_shas]
        rng.shuffle(pool_items)
        for x in pool_items:
            if len(chosen) >= max_sources:
                break
            if limit is not None and limit <= 0:
                break
            chosen.append(x)
            chosen_shas.add(x.cand.sha256)
            if limit is not None:
                limit -= 1

    # 1. Always keep ALL waist-capable photos (rarest and most valuable edit class)
    _add_bucket([x for x in analyzed if x.has_waist])
    # 2. Keep ALL valid high-resolution CC0 human photos
    _add_bucket([x for x in analyzed if x.cand.pool == "yuksek_kalite_cc0"])
    # 3. Keep balanced mix of coco_kamera, casia_orijinal_cha, and casia_unused_cha
    remaining = max_sources - len(chosen)
    if remaining > 0:
        target_coco = min(sum(1 for x in analyzed if x.cand.pool == "coco_kamera" and x.cand.sha256 not in chosen_shas), remaining // 2)
        _add_bucket([x for x in analyzed if x.cand.pool == "coco_kamera"], limit=target_coco)
    remaining = max_sources - len(chosen)
    if remaining > 0:
        _add_bucket([x for x in analyzed if x.cand.pool in {"casia_orijinal_cha", "casia_unused_cha"}])
    # 4. Fill any shortfall with remaining coco or casia_orijinal_other
    if len(chosen) < max_sources:
        _add_bucket(analyzed)

    return chosen


def main() -> int:
    parser = argparse.ArgumentParser(description="Build paired clean <-> locally-edited human portrait dataset.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-sources", type=int, default=1200)
    parser.add_argument("--target-rows", type=int, default=4550)
    args = parser.parse_args()

    t0 = time.time()
    rng = random.Random(args.seed)

    print("[1/5] Validating dataset_10k_v4 manifest and exclusion lists...", flush=True)
    v4_rows = _validate_v4_manifest()
    stress_stems = _load_stress_stems()
    ext_shas = _load_external_shas()
    print(f"  v4_rows={len(v4_rows)} stress_stems={len(stress_stems)} ext_shas={len(ext_shas)}", flush=True)

    # Confirm MediaPipe models load cleanly from forensic_explainer
    if fe._get_face_landmarker() is None:
        raise RuntimeError("MediaPipe FaceLandmarker failed to initialize via src.forensic_explainer")
    if fe._get_pose_landmarker() is None:
        raise RuntimeError("MediaPipe PoseLandmarker failed to initialize via src.forensic_explainer")
    if fe._get_selfie_segmenter() is None:
        raise RuntimeError("MediaPipe SelfieSegmenter failed to initialize via src.forensic_explainer")

    print("[2/5] Collecting candidate real human pools...", flush=True)
    candidates = _collect_candidates(v4_rows, stress_stems, ext_shas, rng)
    pool_counts = Counter(c.pool for c in candidates)
    print(f"  total_candidates={len(candidates)} pools={dict(pool_counts)}", flush=True)

    print("[3/5] Scanning candidates with MediaPipe (Face + Pose + SelfieSegmenter)...", flush=True)
    analyzed: list[AnalyzedSource] = []
    # Do not store heavy masks in RAM for thousands of images; re-run or only keep metadata during scan
    for idx, cand in enumerate(candidates, 1):
        img_bgr = _read_image_bgr_pil(cand.path)
        if img_bgr is None:
            continue
        h, w = img_bgr.shape[:2]
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        fm, lm = _detect_face_with_landmarks(img_rgb, (h, w))
        pose = fe._detect_pose_mediapipe(img_rgb, (h, w))
        # Early skip before running segmenter if neither face nor pose exists
        if fm is None and pose is None:
            continue
        person_mask = fe._detect_person_mask(img_rgb, (h, w))
        applicable, face_area, person_area = _applicable_edits(fm, lm, pose, person_mask, (h, w))
        # Need at least 2 applicable edits to satisfy 2-3 edits per valid photo
        if len(applicable) < 2:
            continue
        analyzed.append(
            AnalyzedSource(
                cand=cand,
                width=w,
                height=h,
                has_face=(fm is not None),
                face_area=face_area,
                has_waist=("waist" in applicable),
                has_bg=("background" in applicable),
                person_area=person_area,
                applicable=applicable,
                face_lm=None,
                pose_info=None,
                person_mask=None,
                face_masks=None,
            )
        )
        if idx % 250 == 0 or idx == len(candidates):
            elapsed = time.time() - t0
            print(
                f"  scanned {idx}/{len(candidates)} | valid={len(analyzed)} "
                f"(waist={sum(1 for a in analyzed if a.has_waist)}, bg={sum(1 for a in analyzed if a.has_bg)}) "
                f"| {elapsed:.1f}s",
                flush=True,
            )

    print(
        f"  scan complete: valid={len(analyzed)} pools={dict(Counter(a.cand.pool for a in analyzed))} "
        f"splits={dict(Counter(a.cand.split for a in analyzed))}",
        flush=True,
    )

    selected = _select_sources(analyzed, args.max_sources, rng)
    n_src = len(selected)
    if n_src == 0:
        raise RuntimeError("No valid human source photos found!")

    # Target ~2 to 3 edits per photo so total rows land squarely around target_rows (3,800-4,800)
    desired_total_edits = max(2 * n_src, min(3 * n_src, args.target_rows - 2 * n_src))
    extra_three_edit_count = max(0, desired_total_edits - 2 * n_src)
    print(
        f"[4/5] Generating paired images & 64x64 masks for {n_src} sources "
        f"(target_edits={desired_total_edits}, extra_3edit_photos={extra_three_edit_count})...",
        flush=True,
    )

    # Clear previous output cleanly
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_IMAGES.mkdir(parents=True, exist_ok=True)
    OUT_MASKS.mkdir(parents=True, exist_ok=True)

    # Order photos so rare-mask photos (waist/bg) get priority for selecting 3 edits and filling rare counts
    rng.shuffle(selected)
    selected.sort(key=lambda s: (0 if s.has_waist else 1, 0 if s.has_bg else 1, -len(s.applicable)))

    # Decide exact edit count (2 or 3) per photo
    edit_quota: dict[str, int] = {}
    assigned_extra = 0
    for s in selected:
        if len(s.applicable) >= 3 and assigned_extra < extra_three_edit_count:
            edit_quota[s.cand.sha256] = 3
            assigned_extra += 1
        else:
            edit_quota[s.cand.sha256] = 2

    # Shuffle generation order to prevent ordering artifacts in edit-type balancing
    rng.shuffle(selected)
    zero_mask64 = np.zeros((MASK_SIZE, MASK_SIZE), dtype=np.uint8)
    edit_counts: Counter[str] = Counter()
    manifest_rows: list[dict[str, object]] = []
    skipped_gen = 0

    for i, src in enumerate(selected, 1):
        img_bgr = _read_image_bgr_pil(src.cand.path)
        if img_bgr is None:
            skipped_gen += 1
            continue
        h, w = img_bgr.shape[:2]
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        fm, lm = _detect_face_with_landmarks(img_rgb, (h, w))
        pose = fe._detect_pose_mediapipe(img_rgb, (h, w))
        person_mask = fe._detect_person_mask(img_rgb, (h, w))
        applicable, _, _ = _applicable_edits(fm, lm, pose, person_mask, (h, w))
        if len(applicable) < 2:
            skipped_gen += 1
            continue

        k = min(len(applicable), edit_quota[src.cand.sha256])
        # Balance edit types globally by picking lowest-count applicable types (with tiny random jitter)
        ranked = sorted(applicable, key=lambda et: (edit_counts[et] + rng.uniform(0.0, 1.8)))
        chosen_edits = ranked[:k]

        pid_base = f"p{i:04d}"
        # Render local edits first so we only write clean variants if >= 2 edits succeed cleanly
        produced_edits: list[tuple[str, np.ndarray, np.ndarray]] = []
        for et in chosen_edits:
            if et == "eyes" and fm is not None and lm is not None:
                ed_img, ed_mask = _edit_eyes(img_bgr, fm, lm, rng)
            elif et == "nose" and fm is not None and lm is not None:
                ed_img, ed_mask = _edit_nose(img_bgr, fm, lm, rng)
            elif et == "lips" and fm is not None and lm is not None:
                ed_img, ed_mask = _edit_lips(img_bgr, fm, lm, rng)
            elif et == "skin" and fm is not None:
                ed_img, ed_mask = _edit_skin(img_bgr, fm, rng)
            elif et == "waist" and pose is not None:
                ed_img, ed_mask = _edit_waist(img_bgr, pose, rng)
            elif et == "background" and person_mask is not None:
                ed_img, ed_mask = _edit_background(img_bgr, person_mask, rng)
            else:
                continue

            mask64 = _mask_to_64_binary(ed_mask, min_pixels=4)
            nz = int(np.count_nonzero(mask64))
            if nz < 4:
                continue
            produced_edits.append((et, ed_img, mask64))

        # Backfill if any chosen edit failed mask check
        if len(produced_edits) < min(2, len(applicable)):
            used_et = {et for et, _, _ in produced_edits}
            for et in applicable:
                if et in used_et or len(produced_edits) >= 2:
                    continue
                if et == "eyes" and fm is not None and lm is not None:
                    ed_img, ed_mask = _edit_eyes(img_bgr, fm, lm, rng)
                elif et == "nose" and fm is not None and lm is not None:
                    ed_img, ed_mask = _edit_nose(img_bgr, fm, lm, rng)
                elif et == "lips" and fm is not None and lm is not None:
                    ed_img, ed_mask = _edit_lips(img_bgr, fm, lm, rng)
                elif et == "skin" and fm is not None:
                    ed_img, ed_mask = _edit_skin(img_bgr, fm, rng)
                elif et == "waist" and pose is not None:
                    ed_img, ed_mask = _edit_waist(img_bgr, pose, rng)
                elif et == "background" and person_mask is not None:
                    ed_img, ed_mask = _edit_background(img_bgr, person_mask, rng)
                else:
                    continue
                mask64 = _mask_to_64_binary(ed_mask, min_pixels=4)
                if int(np.count_nonzero(mask64)) >= 4:
                    produced_edits.append((et, ed_img, mask64))
                    used_et.add(et)

        if len(produced_edits) < 1:
            skipped_gen += 1
            continue

        # Clean variant 1: original copy
        cid1 = f"{pid_base}_clean_orig"
        img1 = OUT_IMAGES / f"{cid1}.jpg"
        msk1 = OUT_MASKS / f"{cid1}.png"
        q1 = _save_clean_orig(src.cand.path, img_bgr, img1)
        _save_mask_png(zero_mask64, msk1)
        manifest_rows.append(
            {
                "pair_id": cid1,
                "img_path": f"data/paired_human_v4/images/{cid1}.jpg",
                "mask_path": f"data/paired_human_v4/masks/{cid1}.png",
                "is_edited": 0,
                "edit_type": "",
                "source_group": src.cand.source_group,
                "split": src.cand.split,
                "jpeg_quality": q1,
                "width": w,
                "height": h,
            }
        )

        # Clean variant 2: clean JPEG re-save (subsampling=2)
        cid2 = f"{pid_base}_clean_resave"
        img2 = OUT_IMAGES / f"{cid2}.jpg"
        msk2 = OUT_MASKS / f"{cid2}.png"
        q2 = rng.choice(CLEAN_RESAVE_QUALITIES)
        _save_jpeg_rgb(img_bgr, img2, q2)
        _save_mask_png(zero_mask64, msk2)
        manifest_rows.append(
            {
                "pair_id": cid2,
                "img_path": f"data/paired_human_v4/images/{cid2}.jpg",
                "mask_path": f"data/paired_human_v4/masks/{cid2}.png",
                "is_edited": 0,
                "edit_type": "",
                "source_group": src.cand.source_group,
                "split": src.cand.split,
                "jpeg_quality": str(q2),
                "width": w,
                "height": h,
            }
        )

        # Edited variants
        for et, ed_img, mask64 in produced_edits:
            eid = f"{pid_base}_edit_{et}"
            eimg = OUT_IMAGES / f"{eid}.jpg"
            emsk = OUT_MASKS / f"{eid}.png"
            qe = rng.choice(EDIT_QUALITIES)
            _save_jpeg_rgb(ed_img, eimg, qe)
            _save_mask_png(mask64, emsk)
            edit_counts[et] += 1
            manifest_rows.append(
                {
                    "pair_id": eid,
                    "img_path": f"data/paired_human_v4/images/{eid}.jpg",
                    "mask_path": f"data/paired_human_v4/masks/{eid}.png",
                    "is_edited": 1,
                    "edit_type": et,
                    "source_group": src.cand.source_group,
                    "split": src.cand.split,
                    "jpeg_quality": str(qe),
                    "width": w,
                    "height": h,
                }
            )

        if i % 200 == 0 or i == n_src:
            print(
                f"  generated {i}/{n_src} sources | rows={len(manifest_rows)} "
                f"| edits={dict(sorted(edit_counts.items()))} | {time.time() - t0:.1f}s",
                flush=True,
            )

    with OUT_MANIFEST.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(manifest_rows)

    print("[5/5] Verifying integrity (leakage, external SHA, PIL+cv2 decode, 64x64 masks)...", flush=True)
    train_sgs = {str(r["source_group"]) for r in manifest_rows if r["split"] == "train"}
    test_sgs = {str(r["source_group"]) for r in manifest_rows if r["split"] == "test"}
    sg_overlap = train_sgs & test_sgs
    if sg_overlap:
        raise RuntimeError(f"CRITICAL: source_group leakage between train/test: {list(sg_overlap)[:5]}")

    v4_sg_split = {r["source_group"]: r["split"] for r in v4_rows}
    v4_split_mismatches = 0
    ext_hits = 0
    bad_imgs = 0
    bad_masks = 0
    for r in manifest_rows:
        sg = str(r["source_group"])
        sp = str(r["split"])
        if sg in v4_sg_split and v4_sg_split[sg] != sp:
            v4_split_mismatches += 1
        img_p = REPO_ROOT / str(r["img_path"])
        msk_p = REPO_ROOT / str(r["mask_path"])
        raw_bytes = img_p.read_bytes()
        if hashlib.sha256(raw_bytes).hexdigest() in ext_shas:
            ext_hits += 1
        # Verify PIL + cv2 decoding from the single read buffer
        try:
            with Image.open(io.BytesIO(raw_bytes)) as im:
                im.load()
                if im.size != (int(r["width"]), int(r["height"])):
                    bad_imgs += 1
        except Exception:
            bad_imgs += 1
        arr = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if arr is None or arr.shape[:2] != (int(r["height"]), int(r["width"])):
            bad_imgs += 1
        # Verify 64x64 binary PNG mask
        try:
            with Image.open(msk_p) as mm:
                m_arr = np.asarray(mm)
                uniq = set(np.unique(m_arr).tolist())
                if m_arr.shape != (MASK_SIZE, MASK_SIZE) or not uniq.issubset({0, 255}):
                    bad_masks += 1
                elif int(r["is_edited"]) == 0 and uniq != {0}:
                    bad_masks += 1
                elif int(r["is_edited"]) == 1 and (255 not in uniq or int(np.count_nonzero(m_arr)) < 4):
                    bad_masks += 1
        except Exception:
            bad_masks += 1

    if v4_split_mismatches or ext_hits or bad_imgs or bad_masks:
        raise RuntimeError(
            f"Verification failed: v4_split_mismatches={v4_split_mismatches} "
            f"ext_hits={ext_hits} bad_imgs={bad_imgs} bad_masks={bad_masks}"
        )

    split_counts = Counter(str(r["split"]) for r in manifest_rows)
    edit_by_split = Counter((str(r["split"]), str(r["edit_type"]) or "clean") for r in manifest_rows)
    print("\n=== PAIRED_HUMAN_V4 SUMMARY ===", flush=True)
    print(f"Elapsed: {time.time() - t0:.1f}s | Sources used: {n_src - skipped_gen} (skipped={skipped_gen})", flush=True)
    print(f"Total rows: {len(manifest_rows)} | train={split_counts['train']} | test={split_counts['test']}", flush=True)
    print(f"Unique source_groups: train={len(train_sgs)} test={len(test_sgs)} overlap={len(sg_overlap)}", flush=True)
    print(f"Verification: v4_split_mismatches=0 ext_sha_hits=0 bad_imgs=0 bad_masks=0", flush=True)
    print("Pool breakdown of selected sources:", dict(sorted(Counter(s.cand.pool for s in selected).items())), flush=True)
    print("Counts by (split, edit_type):", flush=True)
    for et in ["clean", *EDIT_TYPES]:
        print(f"  {et:12s}: train={edit_by_split[('train', et)]:4d} | test={edit_by_split[('test', et)]:4d} | total={edit_by_split[('train', et)] + edit_by_split[('test', et)]:4d}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
