"""ImageTrace V4 Adli, Yapay Zekâ ve Sahne Analiz Motoru.

Görüntüden ``src.ip_pipeline.analyze_raw`` (ve varsa ``analyze_v3_maps``) ile
şüphe haritasını üretir; MediaPipe Tasks (yüz 468/478 nokta, vücut 33 nokta
ve selfie ön plan segmentasyonu) veya zarif OpenCV geri dönüşü ile sahneyi
sınıflandırır. V4 ile birlikte Uzman 2 (yapay zekâ üretim tespiti), Uzman 3
(öğrenilmiş yerel bölge maskesi ve temiz selfie koruması) ve JPEG Plus
kopyalama uyarısını birleştirerek her teşhis türüne özgü, tekrar etmeyen,
sıfır teknik jargonlu doğal Türkçe rapor döndürür.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import threading
from typing import Any, Mapping

import cv2
import numpy as np

if __package__:
    from . import ip_pipeline as ip
    from . import keypoint_features as kp
else:
    import ip_pipeline as ip
    import keypoint_features as kp


ELA_WEIGHT = 0.65
NOISE_WEIGHT = 0.35

_MODELS_DIR = Path(__file__).resolve().parent.parent / "models" / "mediapipe"
_FACE_MODEL_PATH = _MODELS_DIR / "face_landmarker.task"
_POSE_MODEL_PATH = _MODELS_DIR / "pose_landmarker_lite.task"
_SELFIE_MODEL_PATH = _MODELS_DIR / "selfie_segmenter.tflite"

_MAX_LANDMARK_SIDE = 960
_MIN_REGION_AREA_RATIO = 0.004
_MAX_REGION_AREA_RATIO = 0.22
_MAX_GLOBAL_HIGH_RATIO = 0.28
_MAX_REGIONS = 2

# Doğal etken ve çift kilit eşikleri
_MIN_FACE_AREA_FOR_CHECKS = 0.025
_MIN_FACE_LUMINANCE = 45.0
_BG_PERSON_OVERLAP_MAX = 0.25
_LOCK_OVERLAP_MIN = 0.40

# Öğrenilmiş bölge uzmanı eşikleri
_REGION_CLEAN_GUARD = 0.40
_REGION_DETECT_MIN = 0.48
_REGION_HIGH_MIN = 0.62
_REGION_MASK_PEAK_MIN = 0.45

_SCENE_LABELS: dict[str, str] = {
    "portrait": "Portre / Yüz Fotoğrafı",
    "full_body": "Boydan Kişi Fotoğrafı",
    "nature": "Doğa / Açık Hava",
    "general": "Genel Fotoğraf",
}

_EDIT_KEY_TO_LABEL: dict[str, str] = {
    "eyes": "Göz çevresi",
    "nose": "Burun bölgesi",
    "lips": "Dudak bölgesi",
    "skin": "Cilt dokusu",
    "waist": "Bel çevresi",
    "background": "Arka plan",
}

_EDIT_KEY_TO_DIAGNOSIS: dict[str, str] = {
    "eyes": "eyes_retouch",
    "nose": "nose_reshape",
    "lips": "lips_edit",
    "skin": "skin_filter",
    "waist": "waist_reshape",
    "background": "background_splice",
}

_LABEL_TO_DIAGNOSIS: dict[str, str] = {
    "Göz çevresi": "eyes_retouch",
    "Burun bölgesi": "nose_reshape",
    "Dudak bölgesi": "lips_edit",
    "Cilt dokusu": "skin_filter",
    "Bel çevresi": "waist_reshape",
    "Arka plan": "background_splice",
}

# MediaPipe FaceMesh / FaceLandmarker indeks kümeleri (468 ve 478 nokta uyumlu)
_LEFT_EYE_IDX = (33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246)
_RIGHT_EYE_IDX = (362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398)
_LEFT_IRIS_IDX = (468, 469, 470, 471, 472)
_RIGHT_IRIS_IDX = (473, 474, 475, 476, 477)
_LIPS_IDX = (61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185)
_NOSE_IDX = (168, 196, 3, 236, 198, 209, 49, 48, 115, 220, 45, 4, 275, 440, 344, 278, 279, 429, 420, 456, 248, 419)
_FACE_OVAL_IDX = (
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
)
_LEFT_CHEEK_IDX = (50, 101, 118, 119, 120, 121, 47, 205, 207, 187, 123, 116)
_RIGHT_CHEEK_IDX = (280, 330, 347, 348, 349, 350, 277, 425, 427, 411, 352, 345)
_FOREHEAD_IDX = (10, 109, 67, 103, 54, 21, 68, 104, 69, 108, 151, 337, 299, 333, 298, 251, 284, 332, 297, 338)


@dataclass(frozen=True)
class SuspiciousRegion:
    cx: float                # [0, 1] normalize merkez x
    cy: float                # [0, 1] normalize merkez y
    rx: float                # [0, 1] normalize x-yarıçap
    ry: float                # [0, 1] normalize y-yarıçap
    intensity: float         # [0, 1] tepe şüphe yoğunluğu
    label: str               # Kısa sade Türkçe etiket (ör. "Göz çevresi", "Bel çevresi", "Arka plan", "Şüpheli alan")
    severity: str = "high"   # "medium" | "high" (geriye dönük uyumlu varsayılan)


@dataclass(frozen=True)
class ReportItem:
    title: str         # Sade başlık (ör. "Göz ve Yüz Bölgesi", "Sentetik Üretim İzleri")
    status: str        # "clean" | "warning" | "info"
    summary: str       # Günlük Türkçe 1 net cümle (sıfır teknik jargon)


@dataclass(frozen=True)
class UserAnalysisReport:
    verdict_level: str          # "low" | "medium" | "high" | "ai"
    verdict_title: str          # Dinamik sade Türkçe başlık
    verdict_summary: str        # 1 sade Türkçe özet cümle
    risk_percent: int           # 0..100
    scene_type: str             # "portrait" | "full_body" | "nature" | "general"
    scene_label: str            # "Portre / Yüz Fotoğrafı" | "Boydan Kişi Fotoğrafı" | "Doğa / Açık Hava" | "Genel Fotoğraf"
    is_localized: bool          # True -> halka çiz; False -> global/temiz/ai, halka çizme
    regions: tuple[SuspiciousRegion, ...]
    findings: tuple[ReportItem, ...]
    diagnosis_kind: str = "clean"


@dataclass
class _FaceMasks:
    face_oval: np.ndarray
    eyes: np.ndarray
    eye_ref: np.ndarray
    nose: np.ndarray
    lips: np.ndarray
    skin: np.ndarray
    source: str  # "mediapipe" | "opencv"
    left_eye: np.ndarray | None = None
    right_eye: np.ndarray | None = None
    face_center_x: float = 0.0
    face_height: float = 0.0


@dataclass
class _PoseInfo:
    left_shoulder: tuple[float, float]
    right_shoulder: tuple[float, float]
    left_hip: tuple[float, float]
    right_hip: tuple[float, float]
    waist_mask: np.ndarray
    torso_left_strip: np.ndarray
    torso_right_strip: np.ndarray


@dataclass
class _RawRegion:
    cx: float
    cy: float
    rx: float
    ry: float
    intensity: float
    area_ratio: float
    score: float
    mask: np.ndarray
    is_copy_pair: bool = False


@dataclass(frozen=True)
class _ParsedRegionExpert:
    available: bool
    edit_prob: float
    edit_types: dict[str, float]
    top_edits: tuple[tuple[str, float], ...]
    mask_map: np.ndarray | None


@dataclass(frozen=True)
class _ParsedAiExpert:
    available: bool
    p_ai: float
    p_real: float
    p_classic: float
    ai_threshold: float
    pred_class: str


# Thread-safe tembel yüklenen algılayıcılar
_DETECTOR_LOCK = threading.Lock()
_FACE_LANDMARKER = None
_FACE_INIT_FAILED = False
_POSE_LANDMARKER = None
_POSE_INIT_FAILED = False
_SELFIE_SEGMENTER = None
_SELFIE_INIT_FAILED = False


def _is_finite_num(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _clamp01(value: object, default: float = 0.0) -> float:
    if not _is_finite_num(value):
        return default
    return float(max(0.0, min(1.0, float(value))))


def _parse_ai_result(ai_result: Mapping[str, Any] | None) -> _ParsedAiExpert:
    if not isinstance(ai_result, Mapping) or not bool(ai_result.get("available")):
        return _ParsedAiExpert(False, 0.0, 0.0, 0.0, 0.60, "")
    return _ParsedAiExpert(
        available=True,
        p_ai=_clamp01(ai_result.get("p_ai"), 0.0),
        p_real=_clamp01(ai_result.get("p_real"), 0.0),
        p_classic=_clamp01(ai_result.get("p_classic"), 0.0),
        ai_threshold=_clamp01(ai_result.get("ai_threshold"), 0.60),
        pred_class=str(ai_result.get("pred_class", "") or ""),
    )


def _parse_region_result(region_result: Mapping[str, Any] | None) -> _ParsedRegionExpert:
    if not isinstance(region_result, Mapping) or not bool(region_result.get("available")):
        return _ParsedRegionExpert(False, 0.0, {}, (), None)

    raw_types = region_result.get("edit_types") or {}
    clean_types: dict[str, float] = {}
    if isinstance(raw_types, Mapping):
        for k, v in raw_types.items():
            key = str(k).strip().lower()
            if key in _EDIT_KEY_TO_LABEL:
                clean_types[key] = _clamp01(v, 0.0)

    raw_top = region_result.get("top_edits") or ()
    parsed_top: list[tuple[str, float]] = []
    for item in raw_top:
        if isinstance(item, (tuple, list)) and len(item) >= 2:
            key = str(item[0]).strip().lower()
            if key in _EDIT_KEY_TO_LABEL:
                parsed_top.append((key, _clamp01(item[1], 0.0)))
    if not parsed_top and clean_types:
        parsed_top = sorted(clean_types.items(), key=lambda kv: kv[1], reverse=True)
    else:
        parsed_top.sort(key=lambda kv: kv[1], reverse=True)

    mask_obj = region_result.get("mask_map")
    mask_map: np.ndarray | None = None
    if mask_obj is not None:
        try:
            arr = np.asarray(mask_obj, dtype=np.float32)
            if arr.ndim == 2 and arr.size > 0:
                arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)
                mask_map = np.clip(arr, 0.0, 1.0)
        except Exception:
            mask_map = None

    return _ParsedRegionExpert(
        available=True,
        edit_prob=_clamp01(region_result.get("edit_prob"), 0.0),
        edit_types=clean_types,
        top_edits=tuple(parsed_top),
        mask_map=mask_map,
    )


def _normalize(values: np.ndarray) -> np.ndarray:
    """Görüntü içi göreli değerleri [0, 1] aralığına float32 olarak getir."""
    arr = np.asarray(values, dtype=np.float32)
    if arr.size == 0:
        return np.zeros(arr.shape, dtype=np.float32)
    vmin = float(arr.min())
    vmax = float(arr.max())
    if not math.isfinite(vmin) or not math.isfinite(vmax) or vmax <= vmin:
        return np.zeros(arr.shape, dtype=np.float32)
    scaled = cv2.normalize(arr, None, 0.0, 1.0, cv2.NORM_MINMAX, dtype=cv2.CV_32F)
    return np.clip(scaled, 0.0, 1.0, out=scaled)


def _compute_suspicion_map(raw: ip.RawAnalysis, v3_maps=None) -> np.ndarray:
    """0.65 * norm(ELA) + 0.35 * norm(noise), opsiyonel V3 BAG/kromatik harmanlama."""
    height, width = raw.image_bgr.shape[:2]
    ela = _normalize(np.mean(raw.ela_diff, axis=2, dtype=np.float32))
    noise_grid = _normalize(raw.noise_variances)
    noise = noise_grid.repeat(ip.BLOCK_SIZE, axis=0).repeat(ip.BLOCK_SIZE, axis=1)[:height, :width]
    combined = cv2.addWeighted(ela, ELA_WEIGHT, noise, NOISE_WEIGHT, 0.0)

    if v3_maps is not None:
        try:
            chroma_ela = getattr(v3_maps, "chroma_ela_map", None)
            bag_map = getattr(v3_maps, "bag_map", None)
            extra = np.zeros((height, width), dtype=np.float32)
            extra_w = 0.0
            if chroma_ela is not None and chroma_ela.shape == (height, width):
                extra += 0.55 * _normalize(chroma_ela)
                extra_w += 0.55
            if bag_map is not None and bag_map.shape == (height, width):
                extra += 0.45 * _normalize(bag_map)
                extra_w += 0.45
            if extra_w > 0.0:
                extra /= extra_w
                combined = cv2.addWeighted(combined, 0.80, extra, 0.20, 0.0)
        except Exception:
            pass

    smooth = cv2.GaussianBlur(combined, (5, 5), sigmaX=1.0)
    if float(smooth.max() - smooth.min()) < 0.12:
        return np.zeros((height, width), dtype=np.float32)
    return _normalize(smooth)


def _load_model_bytes(path: Path) -> bytes | None:
    try:
        if path.is_file() and path.stat().st_size > 1024:
            return path.read_bytes()
    except OSError:
        return None
    return None


def _get_face_landmarker():
    """MediaPipe FaceLandmarker örneğini güvenli şekilde tek kez oluştur."""
    global _FACE_LANDMARKER, _FACE_INIT_FAILED
    if _FACE_LANDMARKER is not None or _FACE_INIT_FAILED:
        return _FACE_LANDMARKER
    with _DETECTOR_LOCK:
        if _FACE_LANDMARKER is not None or _FACE_INIT_FAILED:
            return _FACE_LANDMARKER
        model_bytes = _load_model_bytes(_FACE_MODEL_PATH)
        if model_bytes is None:
            _FACE_INIT_FAILED = True
            return None
        try:
            from mediapipe.tasks.python import vision
            from mediapipe.tasks.python.core.base_options import BaseOptions

            options = vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_buffer=model_bytes),
                running_mode=vision.RunningMode.IMAGE,
                num_faces=1,
                min_face_detection_confidence=0.45,
                min_face_presence_confidence=0.45,
            )
            _FACE_LANDMARKER = vision.FaceLandmarker.create_from_options(options)
        except Exception:
            _FACE_INIT_FAILED = True
            _FACE_LANDMARKER = None
    return _FACE_LANDMARKER


def _get_pose_landmarker():
    """MediaPipe PoseLandmarker örneğini güvenli şekilde tek kez oluştur."""
    global _POSE_LANDMARKER, _POSE_INIT_FAILED
    if _POSE_LANDMARKER is not None or _POSE_INIT_FAILED:
        return _POSE_LANDMARKER
    with _DETECTOR_LOCK:
        if _POSE_LANDMARKER is not None or _POSE_INIT_FAILED:
            return _POSE_LANDMARKER
        model_bytes = _load_model_bytes(_POSE_MODEL_PATH)
        if model_bytes is None:
            _POSE_INIT_FAILED = True
            return None
        try:
            from mediapipe.tasks.python import vision
            from mediapipe.tasks.python.core.base_options import BaseOptions

            options = vision.PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_buffer=model_bytes),
                running_mode=vision.RunningMode.IMAGE,
                num_poses=1,
                min_pose_detection_confidence=0.45,
                min_pose_presence_confidence=0.45,
            )
            _POSE_LANDMARKER = vision.PoseLandmarker.create_from_options(options)
        except Exception:
            _POSE_INIT_FAILED = True
            _POSE_LANDMARKER = None
    return _POSE_LANDMARKER


def _get_selfie_segmenter():
    """MediaPipe ImageSegmenter (Selfie Segmenter) örneğini güvenli şekilde tek kez oluştur."""
    global _SELFIE_SEGMENTER, _SELFIE_INIT_FAILED
    if _SELFIE_SEGMENTER is not None or _SELFIE_INIT_FAILED:
        return _SELFIE_SEGMENTER
    with _DETECTOR_LOCK:
        if _SELFIE_SEGMENTER is not None or _SELFIE_INIT_FAILED:
            return _SELFIE_SEGMENTER
        model_bytes = _load_model_bytes(_SELFIE_MODEL_PATH)
        if model_bytes is None:
            _SELFIE_INIT_FAILED = True
            return None
        try:
            from mediapipe.tasks.python import vision
            from mediapipe.tasks.python.core.base_options import BaseOptions

            options = vision.ImageSegmenterOptions(
                base_options=BaseOptions(model_asset_buffer=model_bytes),
                running_mode=vision.RunningMode.IMAGE,
                output_category_mask=False,
                output_confidence_masks=True,
            )
            _SELFIE_SEGMENTER = vision.ImageSegmenter.create_from_options(options)
        except Exception:
            _SELFIE_INIT_FAILED = True
            _SELFIE_SEGMENTER = None
    return _SELFIE_SEGMENTER


def _resize_for_landmarks(image_rgb: np.ndarray) -> np.ndarray:
    """Çok büyük görselleri yalnızca işaret noktası/segmentasyon için orantılı küçült."""
    height, width = image_rgb.shape[:2]
    longest = max(height, width)
    if longest <= _MAX_LANDMARK_SIDE:
        return np.ascontiguousarray(image_rgb)
    scale = _MAX_LANDMARK_SIDE / float(longest)
    new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return np.ascontiguousarray(cv2.resize(image_rgb, new_size, interpolation=cv2.INTER_AREA))


def _detect_person_mask(image_rgb: np.ndarray, orig_shape: tuple[int, int]) -> np.ndarray | None:
    """Selfie Segmenter ile ön plan kişi maskesini (uint8 0/255) çıkar."""
    segmenter = _get_selfie_segmenter()
    if segmenter is None:
        return None
    try:
        import mediapipe as mp

        small = _resize_for_landmarks(image_rgb)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=small)
        with _DETECTOR_LOCK:
            result = segmenter.segment(mp_image)
    except Exception:
        return None
    if not result or not getattr(result, "confidence_masks", None):
        return None

    conf = np.squeeze(result.confidence_masks[0].numpy_view()).astype(np.float32)
    height, width = orig_shape
    if conf.shape[:2] != (height, width):
        conf = cv2.resize(conf, (width, height), interpolation=cv2.INTER_LINEAR)
    mask = (conf >= 0.50).astype(np.uint8) * 255
    if cv2.countNonZero(mask) < int(0.01 * height * width):
        return None
    return mask


def _poly_mask(shape: tuple[int, int], landmarks, indices: tuple[int, ...], *, convex: bool = False) -> np.ndarray:
    height, width = shape
    mask = np.zeros((height, width), dtype=np.uint8)
    pts: list[list[int]] = []
    n_lm = len(landmarks)
    for idx in indices:
        if idx < n_lm:
            lm = landmarks[idx]
            x = int(round(np.clip(lm.x, 0.0, 1.0) * (width - 1)))
            y = int(round(np.clip(lm.y, 0.0, 1.0) * (height - 1)))
            pts.append([x, y])
    if len(pts) < 3:
        return mask
    arr = np.asarray(pts, dtype=np.int32)
    if convex:
        arr = cv2.convexHull(arr)
    cv2.fillPoly(mask, [arr], 255)
    return mask


def _dilate_proportional(mask: np.ndarray, frac: float = 0.015) -> np.ndarray:
    if not np.any(mask):
        return mask
    k = max(3, int(round(min(mask.shape[:2]) * frac)))
    if k % 2 == 0:
        k += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.dilate(mask, kernel, iterations=1)


def _detect_face_mediapipe(image_rgb: np.ndarray, orig_shape: tuple[int, int]) -> _FaceMasks | None:
    landmarker = _get_face_landmarker()
    if landmarker is None:
        return None
    try:
        import mediapipe as mp

        small = _resize_for_landmarks(image_rgb)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=small)
        with _DETECTOR_LOCK:
            result = landmarker.detect(mp_image)
    except Exception:
        return None
    if not result or not result.face_landmarks:
        return None

    lm = result.face_landmarks[0]
    if len(lm) < 468:
        return None

    face_oval = _poly_mask(orig_shape, lm, _FACE_OVAL_IDX, convex=True)
    left_eye = _poly_mask(orig_shape, lm, _LEFT_EYE_IDX, convex=True)
    right_eye = _poly_mask(orig_shape, lm, _RIGHT_EYE_IDX, convex=True)
    if len(lm) >= 478:
        left_eye = cv2.bitwise_or(left_eye, _poly_mask(orig_shape, lm, _LEFT_IRIS_IDX, convex=True))
        right_eye = cv2.bitwise_or(right_eye, _poly_mask(orig_shape, lm, _RIGHT_IRIS_IDX, convex=True))
    eyes = cv2.bitwise_or(left_eye, right_eye)
    eyes_dilated = _dilate_proportional(eyes, 0.018)
    eye_ref = cv2.bitwise_and(_dilate_proportional(eyes, 0.032), face_oval)

    nose = _poly_mask(orig_shape, lm, _NOSE_IDX, convex=True)
    lips = _poly_mask(orig_shape, lm, _LIPS_IDX, convex=True)

    left_cheek = _poly_mask(orig_shape, lm, _LEFT_CHEEK_IDX, convex=True)
    right_cheek = _poly_mask(orig_shape, lm, _RIGHT_CHEEK_IDX, convex=True)
    forehead = _poly_mask(orig_shape, lm, _FOREHEAD_IDX, convex=True)
    skin = cv2.bitwise_or(cv2.bitwise_or(left_cheek, right_cheek), forehead)
    exclude = cv2.bitwise_or(cv2.bitwise_or(eyes_dilated, _dilate_proportional(lips, 0.01)), nose)
    skin = cv2.bitwise_and(cv2.bitwise_and(skin, face_oval), cv2.bitwise_not(exclude))

    total = float(orig_shape[0] * orig_shape[1])
    if cv2.countNonZero(face_oval) < 0.01 * total:
        return None

    ys_oval, xs_oval = np.nonzero(face_oval)
    face_center_x = float(np.mean(xs_oval)) if xs_oval.size else float(orig_shape[1] * 0.5)
    face_height = float(ys_oval.max() - ys_oval.min() + 1) if ys_oval.size else float(orig_shape[0] * 0.3)

    return _FaceMasks(
        face_oval=face_oval,
        eyes=eyes_dilated,
        eye_ref=eye_ref if cv2.countNonZero(eye_ref) >= 30 else eyes_dilated,
        nose=_dilate_proportional(nose, 0.012),
        lips=_dilate_proportional(lips, 0.012),
        skin=skin,
        source="mediapipe",
        left_eye=_dilate_proportional(left_eye, 0.025),
        right_eye=_dilate_proportional(right_eye, 0.025),
        face_center_x=face_center_x,
        face_height=face_height,
    )


def _detect_face_opencv(image_bgr: np.ndarray) -> _FaceMasks | None:
    """MediaPipe çalışamazsa OpenCV Haar yüz algılayıcı ile güvenli geri dönüş."""
    try:
        cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        if not cascade_path.is_file():
            return None
        classifier = cv2.CascadeClassifier(str(cascade_path))
        if classifier.empty():
            return None
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        height, width = gray.shape[:2]
        min_side = max(36, int(min(height, width) * 0.12))
        faces = classifier.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(min_side, min_side))
    except Exception:
        return None
    if len(faces) == 0:
        return None

    x, y, w, h = max(faces, key=lambda box: int(box[2]) * int(box[3]))
    face_oval = np.zeros((height, width), dtype=np.uint8)
    cv2.ellipse(
        face_oval,
        (int(x + w * 0.5), int(y + h * 0.5)),
        (max(1, int(w * 0.48)), max(1, int(h * 0.54))),
        0, 0, 360, 255, -1,
    )

    eyes = np.zeros((height, width), dtype=np.uint8)
    cv2.rectangle(eyes, (int(x + w * 0.12), int(y + h * 0.24)), (int(x + w * 0.88), int(y + h * 0.48)), 255, -1)
    eyes = cv2.bitwise_and(eyes, face_oval)

    left_eye_fb = np.zeros((height, width), dtype=np.uint8)
    cv2.rectangle(left_eye_fb, (int(x + w * 0.10), int(y + h * 0.22)), (int(x + w * 0.48), int(y + h * 0.50)), 255, -1)
    right_eye_fb = np.zeros((height, width), dtype=np.uint8)
    cv2.rectangle(right_eye_fb, (int(x + w * 0.52), int(y + h * 0.22)), (int(x + w * 0.90), int(y + h * 0.50)), 255, -1)

    nose = np.zeros((height, width), dtype=np.uint8)
    cv2.rectangle(nose, (int(x + w * 0.36), int(y + h * 0.42)), (int(x + w * 0.64), int(y + h * 0.68)), 255, -1)
    nose = cv2.bitwise_and(nose, face_oval)

    lips = np.zeros((height, width), dtype=np.uint8)
    cv2.rectangle(lips, (int(x + w * 0.28), int(y + h * 0.70)), (int(x + w * 0.72), int(y + h * 0.88)), 255, -1)
    lips = cv2.bitwise_and(lips, face_oval)

    skin = np.zeros((height, width), dtype=np.uint8)
    cv2.rectangle(skin, (int(x + w * 0.22), int(y + h * 0.08)), (int(x + w * 0.78), int(y + h * 0.24)), 255, -1)
    cv2.rectangle(skin, (int(x + w * 0.12), int(y + h * 0.50)), (int(x + w * 0.35), int(y + h * 0.70)), 255, -1)
    cv2.rectangle(skin, (int(x + w * 0.65), int(y + h * 0.50)), (int(x + w * 0.88), int(y + h * 0.70)), 255, -1)
    skin = cv2.bitwise_and(skin, face_oval)

    return _FaceMasks(
        face_oval=face_oval,
        eyes=eyes,
        eye_ref=eyes,
        nose=nose,
        lips=lips,
        skin=skin,
        source="opencv",
        left_eye=left_eye_fb,
        right_eye=right_eye_fb,
        face_center_x=float(x + w * 0.5),
        face_height=float(h),
    )


def _landmark_visible(lm, min_vis: float = 0.45) -> bool:
    vis = getattr(lm, "visibility", None)
    pres = getattr(lm, "presence", None)
    if vis is not None and float(vis) < min_vis:
        return False
    if pres is not None and float(pres) < min_vis:
        return False
    return -0.05 <= float(lm.x) <= 1.05 and -0.05 <= float(lm.y) <= 1.05


def _detect_pose_mediapipe(image_rgb: np.ndarray, orig_shape: tuple[int, int]) -> _PoseInfo | None:
    landmarker = _get_pose_landmarker()
    if landmarker is None:
        return None
    try:
        import mediapipe as mp

        small = _resize_for_landmarks(image_rgb)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=small)
        with _DETECTOR_LOCK:
            result = landmarker.detect(mp_image)
    except Exception:
        return None
    if not result or not result.pose_landmarks:
        return None

    lm = result.pose_landmarks[0]
    if len(lm) < 25:
        return None
    ls, rs, lh, rh = lm[11], lm[12], lm[23], lm[24]
    if not all(_landmark_visible(p) for p in (ls, rs, lh, rh)):
        return None

    shoulder_y = 0.5 * (float(ls.y) + float(rs.y))
    hip_y = 0.5 * (float(lh.y) + float(rh.y))
    torso_h = hip_y - shoulder_y
    shoulder_w = abs(float(ls.x) - float(rs.x))
    hip_w = abs(float(lh.x) - float(rh.x))
    if torso_h < 0.08 or max(shoulder_w, hip_w) < 0.04:
        return None

    height, width = orig_shape
    y_top = int(round(np.clip(shoulder_y + 0.36 * torso_h, 0.0, 1.0) * (height - 1)))
    y_bot = int(round(np.clip(hip_y + 0.02 * torso_h, 0.0, 1.0) * (height - 1)))
    x_min_n = min(float(ls.x), float(rs.x), float(lh.x), float(rh.x))
    x_max_n = max(float(ls.x), float(rs.x), float(lh.x), float(rh.x))
    pad_x = max(0.02, 0.08 * (x_max_n - x_min_n))
    x_left = int(round(np.clip(x_min_n - pad_x, 0.0, 1.0) * (width - 1)))
    x_right = int(round(np.clip(x_max_n + pad_x, 0.0, 1.0) * (width - 1)))
    if y_bot <= y_top + 4 or x_right <= x_left + 4:
        return None

    waist_mask = np.zeros((height, width), dtype=np.uint8)
    cv2.rectangle(waist_mask, (x_left, y_top), (x_right, y_bot), 255, -1)

    strip_w = max(6, int(round((x_right - x_left) * 0.28)))
    left_strip = np.zeros((height, width), dtype=np.uint8)
    right_strip = np.zeros((height, width), dtype=np.uint8)
    cv2.rectangle(left_strip, (x_left, y_top), (min(x_right, x_left + strip_w), y_bot), 255, -1)
    cv2.rectangle(right_strip, (max(x_left, x_right - strip_w), y_top), (x_right, y_bot), 255, -1)

    return _PoseInfo(
        left_shoulder=(float(ls.x), float(ls.y)),
        right_shoulder=(float(rs.x), float(rs.y)),
        left_hip=(float(lh.x), float(lh.y)),
        right_hip=(float(rh.x), float(rh.y)),
        waist_mask=waist_mask,
        torso_left_strip=left_strip,
        torso_right_strip=right_strip,
    )


def _is_nature_scene(image_hsv: np.ndarray) -> bool:
    """İnsan tespit edilmediğinde HSV yeşil/mavi doğa baskınlığını ölç."""
    h, s, v = cv2.split(image_hsv)
    green = (h >= 28) & (h <= 90) & (s >= 38) & (v >= 35)
    blue = (h >= 91) & (h <= 138) & (s >= 32) & (v >= 45)
    earth = (h >= 12) & (h <= 27) & (s >= 45) & (v >= 35) & (v <= 200)
    nature_ratio = float(np.mean(green | blue))
    green_blue_earth = float(np.mean(green | blue | earth))
    return nature_ratio >= 0.30 or (float(np.mean(green)) >= 0.18 and green_blue_earth >= 0.42)


def _resolve_verdict(
    model_score: float | None,
    model_label: int | None,
    decision_threshold: float,
    features: Mapping[str, float],
) -> tuple[str, str, int, float]:
    """Trafik ışığı kararını, başlığı, risk yüzdesini ve kullanılan skoru hesapla."""
    t = float(decision_threshold) if _is_finite_num(decision_threshold) else 0.40
    t = float(np.clip(t, 0.0, 1.0))

    if model_score is not None and _is_finite_num(model_score):
        score = float(np.clip(float(model_score), 0.0, 1.0))
    elif model_label is not None:
        if int(model_label) == 1:
            score = float(np.clip(max(t + 0.18, 0.72), 0.0, 0.99))
        else:
            score = float(np.clip(min(t - 0.15, 0.18), 0.05, 1.0))
    else:
        orb_inliers = int(round(float(features.get("orb_inlier_count", 0.0) or 0.0)))
        sift_inliers = int(round(float(features.get("sift_inlier_count", 0.0) or 0.0)))
        if orb_inliers >= 4 or sift_inliers >= 4:
            score = float(np.clip(max(t + 0.18, 0.68), 0.0, 1.0))
        else:
            ela_spread = float(features.get("ela_max_minus_median", 0.0) or 0.0)
            score = float(np.clip(ela_spread / 20.0, 0.05, 0.55))

    low_cut = max(0.25, t - 0.12)
    high_cut = min(0.75, t + 0.15)
    if high_cut <= low_cut:
        high_cut = min(1.0, low_cut + 0.05)

    if score < low_cut:
        level, title = "low", "Oynama İzi Görülmedi"
    elif score < high_cut:
        level, title = "medium", "İncelenmesi Önerilir"
    else:
        level, title = "high", "Düzenleme İzleri Tespit Edildi"

    risk_percent = int(round(np.clip(score, 0.0, 1.0) * 100.0))
    return level, title, risk_percent, score


def _safe_v3_maps(image_bgr: np.ndarray):
    """Varsa ``src.ip_pipeline.analyze_v3_maps`` çıktısını güvenle al."""
    fn = getattr(ip, "analyze_v3_maps", None)
    if fn is None:
        return None
    try:
        return fn(image_bgr)
    except Exception:
        return None


def _safe_detailed_keypoints(image_bgr: np.ndarray):
    """Varsa ``src.keypoint_features.measure_detailed`` çıktısını güvenle al."""
    fn = getattr(kp, "measure_detailed", None)
    if fn is None:
        return None
    try:
        return fn(image_bgr)
    except Exception:
        return None


def _filter_bilateral_face_pairs(
    clustered_pairs,
    face: _FaceMasks | None,
    orig_shape: tuple[int, int],
) -> list:
    """Doğal yüz simetrisinden kaynaklanan sol<->sağ göz/yüz eşleşmelerini ele."""
    if not clustered_pairs:
        return []
    if face is None:
        return list(clustered_pairs)

    height, width = orig_shape
    oval_dil = _dilate_proportional(face.face_oval, 0.025)
    cx = float(face.face_center_x)
    fh = max(1.0, float(face.face_height))
    left_eye = face.left_eye
    right_eye = face.right_eye

    kept: list = []
    for pair in clustered_pairs:
        (x1, y1), (x2, y2) = pair
        ix1 = int(np.clip(round(x1), 0, width - 1))
        iy1 = int(np.clip(round(y1), 0, height - 1))
        ix2 = int(np.clip(round(x2), 0, width - 1))
        iy2 = int(np.clip(round(y2), 0, height - 1))

        # Kural A: Bir nokta sol gözde, diğeri sağ gözde (doğal göz<->göz simetrisi)
        if left_eye is not None and right_eye is not None:
            l1 = left_eye[iy1, ix1] > 0
            r1 = right_eye[iy1, ix1] > 0
            l2 = left_eye[iy2, ix2] > 0
            r2 = right_eye[iy2, ix2] > 0
            if (l1 and r2) or (r1 and l2):
                continue

        # Kural B: Her iki nokta yüz içinde, yüz orta hattının karşı taraflarında ve dikey hizalı
        in_face_1 = oval_dil[iy1, ix1] > 0
        in_face_2 = oval_dil[iy2, ix2] > 0
        if in_face_1 and in_face_2:
            opposite_sides = (x1 - cx) * (x2 - cx) < 0.0
            dy_ok = abs(float(y1) - float(y2)) <= 0.22 * fh
            if opposite_sides and dy_ok:
                continue

        kept.append(pair)
    return kept


def _regions_from_copy_clusters(
    clustered_pairs,
    cluster_compactness: float,
    orig_shape: tuple[int, int],
    susp_map: np.ndarray,
) -> list[_RawRegion]:
    """Kümeli kopyala-yapıştır çiftlerinden gerçek (x, y) koordinatlı odaklar üret."""
    if not clustered_pairs or len(clustered_pairs) < 4:
        return []
    height, width = orig_shape
    if height <= 0 or width <= 0:
        return []

    src_pts = np.asarray([p[0] for p in clustered_pairs], dtype=np.float32)
    dst_pts = np.asarray([p[1] for p in clustered_pairs], dtype=np.float32)

    def _build_cloud(pts: np.ndarray) -> _RawRegion | None:
        if len(pts) < 3:
            return None
        cx_px = float(np.median(pts[:, 0]))
        cy_px = float(np.median(pts[:, 1]))
        sx = float(np.percentile(np.abs(pts[:, 0] - cx_px), 85))
        sy = float(np.percentile(np.abs(pts[:, 1] - cy_px), 85))
        rx_px = max(min(width, height) * 0.045, sx * 1.25)
        ry_px = max(min(width, height) * 0.045, sy * 1.25)
        rx = float(np.clip(rx_px / width, 0.04, 0.24))
        ry = float(np.clip(ry_px / height, 0.04, 0.24))
        cx = float(np.clip(cx_px / max(1, width - 1), 0.0, 1.0))
        cy = float(np.clip(cy_px / max(1, height - 1), 0.0, 1.0))

        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.ellipse(
            mask,
            (int(round(cx_px)), int(round(cy_px))),
            (max(2, int(round(rx * width))), max(2, int(round(ry * height)))),
            0, 0, 360, 255, -1,
        )
        local_vals = susp_map[mask > 0]
        local_peak = float(local_vals.max()) if local_vals.size else 0.70
        intensity = float(np.clip(max(0.72, local_peak, cluster_compactness), 0.0, 1.0))
        area_ratio = float(cv2.countNonZero(mask)) / float(height * width)
        return _RawRegion(
            cx=cx,
            cy=cy,
            rx=rx,
            ry=ry,
            intensity=intensity,
            area_ratio=area_ratio,
            score=1.5 + float(cluster_compactness),
            mask=mask,
            is_copy_pair=True,
        )

    reg_a = _build_cloud(src_pts)
    reg_b = _build_cloud(dst_pts)
    out: list[_RawRegion] = []
    if reg_a is not None:
        out.append(reg_a)
    if reg_b is not None:
        if not out or math.hypot(reg_b.cx - out[0].cx, reg_b.cy - out[0].cy) >= 0.10:
            out.append(reg_b)
    return out[:_MAX_REGIONS]


def _extract_regions_from_learned_mask(
    mask_map: np.ndarray,
    orig_shape: tuple[int, int],
    edit_key: str,
    severity: str,
) -> list[SuspiciousRegion]:
    """Uzman 3 olasılık haritasından nokta atışı SuspiciousRegion halkaları çıkar."""
    height, width = orig_shape
    if height <= 0 or width <= 0:
        return []
    resized = (
        cv2.resize(mask_map, (width, height), interpolation=cv2.INTER_LINEAR)
        if mask_map.shape[:2] != (height, width)
        else mask_map
    )
    peak = float(np.max(resized))
    if not math.isfinite(peak) or peak < _REGION_MASK_PEAK_MIN:
        return []

    label = _EDIT_KEY_TO_LABEL.get(edit_key, "Şüpheli alan")
    thr = max(0.36, peak * 0.58)
    binary = (resized >= thr).astype(np.uint8)
    k = max(3, int(round(min(height, width) * 0.01)))
    if k % 2 == 0:
        k += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)
    if not np.any(cleaned):
        cleaned = binary

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    total = float(height * width)
    candidates: list[tuple[float, SuspiciousRegion]] = []

    for label_id in range(1, num_labels):
        x, y, w, h, area = stats[label_id]
        area_ratio = float(area) / max(1.0, total)
        if area_ratio < 0.0005:
            continue
        comp_mask = labels == label_id
        vals = resized[comp_mask]
        comp_peak = float(vals.max())
        if comp_peak < _REGION_MASK_PEAK_MIN * 0.88:
            continue

        ys, xs = np.nonzero(comp_mask)
        weights = np.clip(vals - thr + 0.05, 0.01, None)
        cx_px = float(np.average(xs, weights=weights))
        cy_px = float(np.average(ys, weights=weights))
        rx = float(np.clip((w * 0.58) / max(1.0, float(width)), 0.045, 0.34))
        ry = float(np.clip((h * 0.58) / max(1.0, float(height)), 0.045, 0.34))
        cx = float(np.clip(cx_px / max(1, width - 1), 0.0, 1.0))
        cy = float(np.clip(cy_px / max(1, height - 1), 0.0, 1.0))
        rank_score = comp_peak * float(np.mean(vals)) * min(math.sqrt(area_ratio / 0.01), 1.8)
        candidates.append(
            (
                rank_score,
                SuspiciousRegion(
                    cx=cx,
                    cy=cy,
                    rx=rx,
                    ry=ry,
                    intensity=float(np.clip(comp_peak, 0.0, 1.0)),
                    label=label,
                    severity=severity,
                ),
            )
        )

    if not candidates:
        py, px = np.unravel_index(int(np.argmax(resized)), resized.shape)
        return [
            SuspiciousRegion(
                cx=float(np.clip(px / max(1, width - 1), 0.0, 1.0)),
                cy=float(np.clip(py / max(1, height - 1), 0.0, 1.0)),
                rx=0.09,
                ry=0.09,
                intensity=float(np.clip(peak, 0.0, 1.0)),
                label=label,
                severity=severity,
            )
        ]

    candidates.sort(key=lambda item: item[0], reverse=True)
    selected: list[SuspiciousRegion] = []
    for _score, cand in candidates:
        if len(selected) >= _MAX_REGIONS:
            break
        if any(
            math.hypot(cand.cx - prev.cx, cand.cy - prev.cy) < 0.70 * max(prev.rx, prev.ry, cand.rx, cand.ry)
            for prev in selected
        ):
            continue
        selected.append(cand)
    return selected


def _extract_localized_regions(susp_map: np.ndarray, verdict_level: str) -> tuple[bool, list[_RawRegion]]:
    """Yüksek şüphe piksellerinden dar ve belirgin yerel odakları çıkar."""
    if verdict_level == "low":
        return False, []

    height, width = susp_map.shape[:2]
    total = float(height * width)
    if total <= 0:
        return False, []

    p92 = float(np.percentile(susp_map, 92))
    bg_median = float(np.median(susp_map))
    thr = max(0.55, p92)

    if float(susp_map.max()) < 0.55:
        return False, []

    binary = (susp_map >= thr).astype(np.uint8)
    total_high_ratio = float(np.count_nonzero(binary)) / total
    if total_high_ratio > _MAX_GLOBAL_HIGH_RATIO:
        return False, []

    k_small = max(3, int(round(min(height, width) * 0.008)))
    if k_small % 2 == 0:
        k_small += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_small, k_small))
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    if num_labels <= 1:
        return False, []

    candidates: list[_RawRegion] = []
    qualifying_area_sum = 0.0
    scattered_count = 0

    for label_id in range(1, num_labels):
        x, y, w, h, area = stats[label_id]
        area_ratio = float(area) / total
        if area_ratio >= _MIN_REGION_AREA_RATIO:
            scattered_count += 1
        if not (_MIN_REGION_AREA_RATIO <= area_ratio <= _MAX_REGION_AREA_RATIO):
            continue

        comp_mask = labels == label_id
        values = susp_map[comp_mask]
        peak = float(values.max())
        mean_val = float(values.mean())
        contrast = mean_val - bg_median
        if contrast < 0.16 or peak < 0.55:
            continue

        qualifying_area_sum += area_ratio

        ys, xs = np.nonzero(comp_mask)
        weights = np.clip(values - thr + 0.05, 0.01, None)
        cx_px = float(np.average(xs, weights=weights))
        cy_px = float(np.average(ys, weights=weights))

        rx = float(np.clip((w * 0.58) / width, 0.035, 0.30))
        ry = float(np.clip((h * 0.58) / height, 0.035, 0.30))
        cx = float(np.clip(cx_px / max(1, width - 1), 0.0, 1.0))
        cy = float(np.clip(cy_px / max(1, height - 1), 0.0, 1.0))

        score = peak * contrast * min(math.sqrt(area_ratio / 0.025), 1.45)

        mask_u8 = comp_mask.astype(np.uint8) * 255
        candidates.append(
            _RawRegion(
                cx=cx,
                cy=cy,
                rx=rx,
                ry=ry,
                intensity=float(np.clip(peak, 0.0, 1.0)),
                area_ratio=area_ratio,
                score=score,
                mask=mask_u8,
            )
        )

    if not candidates or qualifying_area_sum > 0.25 or scattered_count >= 5:
        return False, []

    candidates.sort(key=lambda item: item.score, reverse=True)
    selected: list[_RawRegion] = []
    for cand in candidates:
        if len(selected) >= _MAX_REGIONS:
            break
        overlaps_existing = False
        for prev in selected:
            dist = math.hypot(cand.cx - prev.cx, cand.cy - prev.cy)
            if dist < 0.75 * max(prev.rx, prev.ry, cand.rx, cand.ry):
                overlaps_existing = True
                break
        if not overlaps_existing:
            selected.append(cand)

    return bool(selected), selected


def _region_overlap_fraction(region_mask: np.ndarray, target_mask: np.ndarray) -> float:
    reg_area = float(cv2.countNonZero(region_mask))
    if reg_area <= 0.0 or not np.any(target_mask):
        return 0.0
    inter = float(cv2.countNonZero(cv2.bitwise_and(region_mask, target_mask)))
    return inter / reg_area


def _min_overlap_fraction(region_mask: np.ndarray, target_mask: np.ndarray) -> float:
    reg_area = float(cv2.countNonZero(region_mask))
    tgt_area = float(cv2.countNonZero(target_mask))
    if reg_area <= 0.0 or tgt_area <= 0.0:
        return 0.0
    inter = float(cv2.countNonZero(cv2.bitwise_and(region_mask, target_mask)))
    return inter / min(reg_area, tgt_area)


def _label_region(
    reg: _RawRegion,
    face: _FaceMasks | None,
    pose: _PoseInfo | None,
    person_mask: np.ndarray | None,
) -> str:
    """Çift kilitli ve arka plan güvenli bölge etiketlemesi."""
    person_overlap: float | None = None
    if person_mask is not None:
        person_overlap = _region_overlap_fraction(reg.mask, person_mask)
        if person_overlap < _BG_PERSON_OVERLAP_MAX:
            return "Arka plan"

    in_person = (person_overlap is None) or (person_overlap >= _LOCK_OVERLAP_MIN)
    if not in_person:
        return "Şüpheli alan"

    if face is not None:
        if (
            _min_overlap_fraction(reg.mask, face.eyes) >= _LOCK_OVERLAP_MIN
            and _region_overlap_fraction(reg.mask, face.face_oval) >= _LOCK_OVERLAP_MIN
        ):
            return "Göz çevresi"
        if (
            _min_overlap_fraction(reg.mask, face.lips) >= _LOCK_OVERLAP_MIN
            and _region_overlap_fraction(reg.mask, face.face_oval) >= _LOCK_OVERLAP_MIN
        ):
            return "Dudak bölgesi"
        if (
            _min_overlap_fraction(reg.mask, face.nose) >= _LOCK_OVERLAP_MIN
            and _region_overlap_fraction(reg.mask, face.face_oval) >= _LOCK_OVERLAP_MIN
        ):
            return "Burun bölgesi"
        if _region_overlap_fraction(reg.mask, face.face_oval) >= _LOCK_OVERLAP_MIN:
            return "Yüz hattı"
    if pose is not None and reg.area_ratio <= 0.12 and _region_overlap_fraction(reg.mask, pose.waist_mask) >= 0.58:
        return "Bel çevresi"
    return "Şüpheli alan"


def _hf_texture_energy(gray: np.ndarray, mask: np.ndarray) -> tuple[float, int]:
    count = int(cv2.countNonZero(mask))
    if count < 25:
        return 0.0, count
    bool_mask = mask > 0
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
    med = cv2.medianBlur(gray, 3)
    res = np.abs(gray.astype(np.float32) - med.astype(np.float32))
    lap_energy = float(np.mean(lap[bool_mask]))
    res_energy = float(np.mean(res[bool_mask]))
    return 0.55 * lap_energy + 0.45 * res_energy, count


def _measure_face_signals(
    image_bgr: np.ndarray,
    image_hsv: np.ndarray,
    susp_map: np.ndarray,
    face: _FaceMasks,
    labeled_regions: list[SuspiciousRegion],
    verdict_level: str,
    v3_maps=None,
) -> set[str]:
    """Yüz alt bölgelerindeki klasik kanıt anahtarlarını (eyes/nose/lips/skin) döndür."""
    hits: set[str] = set()
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    total_pixels = float(image_bgr.shape[0] * image_bgr.shape[1])
    face_area_ratio = float(cv2.countNonZero(face.face_oval)) / max(1.0, total_pixels)
    face_vals_gray = gray[face.face_oval > 0]
    face_mean_lum = float(np.mean(face_vals_gray)) if face_vals_gray.size else 0.0
    natural_guard = (face_area_ratio < _MIN_FACE_AREA_FOR_CHECKS) or (face_mean_lum < _MIN_FACE_LUMINANCE)

    bg_median = float(np.median(susp_map))
    p92 = float(np.percentile(susp_map, 92))
    sat_channel = image_hsv[:, :, 1].astype(np.float32) / 255.0
    region_labels = {r.label for r in labeled_regions}

    chroma_norm = None
    if v3_maps is not None:
        cm = getattr(v3_maps, "chroma_ela_map", None)
        if cm is not None and cm.shape == susp_map.shape:
            chroma_norm = _normalize(cm)

    face_skin_sat = (
        float(np.median(sat_channel[face.skin > 0]))
        if cv2.countNonZero(face.skin) >= 30
        else float(np.median(sat_channel))
    )

    for key, mask, rlabel in (
        ("eyes", face.eyes, "Göz çevresi"),
        ("nose", face.nose, "Burun bölgesi"),
        ("lips", face.lips, "Dudak bölgesi"),
    ):
        if cv2.countNonZero(mask) < 25:
            continue
        vals = susp_map[mask > 0]
        reg_mean = float(np.mean(vals))
        reg_p95 = float(np.percentile(vals, 95))
        reg_sat = float(np.percentile(sat_channel[mask > 0], 90))

        susp_hit = verdict_level != "low" and (
            rlabel in region_labels or (reg_mean >= bg_median + 0.18 and reg_p95 >= max(0.60, p92))
        )
        chroma_hit = False
        if chroma_norm is not None and not natural_guard and verdict_level == "high" and key in ("eyes", "lips"):
            c_med = float(np.median(chroma_norm))
            c_reg = float(np.percentile(chroma_norm[mask > 0], 95))
            chroma_hit = (c_reg - c_med) >= 0.45 and float(np.mean(chroma_norm[mask > 0])) >= c_med + 0.22

        color_hit = False
        if not natural_guard and verdict_level != "low":
            if key == "eyes":
                color_hit = reg_sat > max(0.76, face_skin_sat + 0.46)
            elif key == "lips":
                color_hit = reg_sat > max(0.88, face_skin_sat + 0.54)

        if susp_hit or color_hit or chroma_hit:
            hits.add(key)

    if not natural_guard:
        skin_hf, skin_count = _hf_texture_energy(gray, face.skin)
        eye_hf, eye_count = _hf_texture_energy(gray, face.eye_ref)
        if skin_count >= 80 and eye_count >= 45 and eye_hf >= 4.2:
            ratio = skin_hf / (eye_hf + 1e-6)
            if ratio < 0.19 and skin_hf < 2.0:
                hits.add("skin")
            elif ratio < 0.27 and skin_hf < 2.6:
                hits.add("skin_mild")

    return hits


def _measure_waist_signal(
    image_bgr: np.ndarray,
    susp_map: np.ndarray,
    pose: _PoseInfo,
    labeled_regions: list[SuspiciousRegion],
    verdict_level: str,
) -> bool:
    if verdict_level == "low":
        return False
    if any(r.label == "Bel çevresi" for r in labeled_regions):
        return True
    waist_vals = susp_map[pose.waist_mask > 0]
    if waist_vals.size == 0:
        return False
    bg_median = float(np.median(susp_map))
    waist_mean = float(np.mean(waist_vals))
    waist_p90 = float(np.percentile(waist_vals, 90))
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 1.0), 60, 160)
    left_edge = float(np.mean(edges[pose.torso_left_strip > 0] > 0)) if cv2.countNonZero(pose.torso_left_strip) else 0.0
    right_edge = float(np.mean(edges[pose.torso_right_strip > 0] > 0)) if cv2.countNonZero(pose.torso_right_strip) else 0.0
    edge_asym = abs(left_edge - right_edge)
    susp_elevated = (waist_p90 - bg_median) >= 0.42 and waist_mean >= bg_median + 0.24
    return verdict_level == "high" and susp_elevated and edge_asym >= 0.045


def _measure_global_color(
    image_bgr: np.ndarray,
    image_hsv: np.ndarray,
    scene_type: str,
) -> str:
    """Genel renk ve kontrast durumunu döndür: 'strong' | 'mild' | 'natural'."""
    sat = image_hsv[:, :, 1].astype(np.float32) / 255.0
    val = image_hsv[:, :, 2].astype(np.float32) / 255.0

    sat_mean = float(np.mean(sat))
    sat_p90 = float(np.percentile(sat, 90))
    high_sat_ratio = float(np.mean(sat >= 0.82))

    max_ch = np.max(image_bgr, axis=2)
    sat_clip_ratio = float(np.mean((max_ch >= 253) & (sat >= 0.47)))
    clip_total = float(np.mean(np.all(image_bgr >= 252, axis=2)) + np.mean(np.all(image_bgr <= 3, axis=2)))
    lum_std = float(np.std(val))

    if scene_type == "nature":
        strong_color = (
            (sat_mean > 0.50 and sat_p90 > 0.84)
            or high_sat_ratio > 0.24
            or sat_clip_ratio > 0.10
            or (lum_std > 0.32 and clip_total > 0.24)
        )
    else:
        strong_color = (
            (sat_mean > 0.46 and sat_p90 > 0.78)
            or high_sat_ratio > 0.18
            or sat_clip_ratio > 0.08
            or (lum_std > 0.31 and clip_total > 0.22)
        )

    if strong_color:
        return "strong"
    if (sat_mean > 0.44 and sat_p90 > 0.76) or lum_std > 0.30:
        return "mild"
    return "natural"


def _has_grid_shift(v3_maps, verdict_level: str) -> bool:
    if v3_maps is None or verdict_level == "low":
        return False
    bag_map = getattr(v3_maps, "bag_map", None)
    if bag_map is None or bag_map.size == 0:
        return False
    try:
        arr = np.asarray(bag_map, dtype=np.float32)
        p95 = float(np.percentile(arr, 95))
        med = float(np.median(arr))
        std = float(np.std(arr))
        return std > 0.0 and (p95 - med) >= max(0.35, 2.5 * std)
    except Exception:
        return False


def _pick(seed: int, options: tuple[str, ...]) -> str:
    return options[abs(seed) % len(options)]


def _image_variant_seed(image_bgr: np.ndarray, risk_percent: int) -> int:
    """Deterministik, görüntü içeriğine göre değişen sade cümle varyasyon seçicisi."""
    h, w = image_bgr.shape[:2]
    mean_luma = int(round(float(np.mean(image_bgr[:: max(1, h // 16), :: max(1, w // 16)]))))
    return h * 7 + w * 13 + mean_luma * 3 + risk_percent


def _build_ai_report(
    ai: _ParsedAiExpert,
    scene_type: str,
    jpeg_plus_alert: bool,
    seed: int,
) -> tuple[str, str, tuple[ReportItem, ...]]:
    pct = int(round(ai.p_ai * 100.0))
    title = "Yapay Zekâ Üretimi Görünüyor"
    if ai.p_ai >= 0.85:
        summary = _pick(
            seed,
            (
                f"Görselin tamamında çok güçlü sentetik üretim örüntüleri tespit edildi (%{pct}); gerçek kamera çekimi gibi görünmüyor.",
                f"Bu görsel büyük olasılıkla yapay zekâ tarafından sıfırdan üretilmiş (%{pct}). Doğal fotoğraf izleri yerine sentetik doku baskın.",
            ),
        )
        synth_card = ReportItem(
            title="Sentetik Üretim İzleri",
            status="warning",
            summary=f"Genel doku ve geçişler güçlü biçimde yapay zekâ üretimini işaret ediyor (güven: %{pct}).",
        )
    else:
        summary = _pick(
            seed,
            (
                f"Görselde belirgin yapay zekâ üretim izleri bulundu (%{pct}). Gerçek bir fotoğraf yerine üretilmiş bir sahne olabilir.",
                f"Analiz bu görselin sentetik olarak üretilmiş olabileceğini gösteriyor (%{pct}); ışık ve doku yapısı kameradan farklı.",
            ),
        )
        synth_card = ReportItem(
            title="Sentetik Üretim İzleri",
            status="warning",
            summary=f"Görselin genelinde üretilmiş içeriklere özgü pürüzsüzlük ve ışık kalıpları hissedildi (%{pct}).",
        )

    cam_summaries = {
        "portrait": "Yüz dokusunda gözenek, saç kenarı ve göz yansıması gibi doğal kamera detayları alışılmıştan farklı davranıyor.",
        "full_body": "Duruş, kıyafet kıvrımları ve eller çevresinde gerçek kamera çekimlerinden ayrılan sentetik geçişler dikkat çekiyor.",
        "nature": "Bitki örtüsü, uzak detaylar ve gökyüzü geçişleri doğal objektif yapısından farklı bir düzen gösteriyor.",
        "general": "Görüntü genelinde doğal lens greninden ve optik ışık dağılımından ayrışan üretilmiş doku özellikleri var.",
    }
    camera_card = ReportItem(
        title="Kamera Doğallığı",
        status="warning",
        summary=cam_summaries.get(scene_type, cam_summaries["general"]),
    )

    if jpeg_plus_alert:
        integrity_summary = (
            "Görsel bütünsel olarak sentetik göründüğü için yüz veya vücut üzerinde rötuş halkası çizilmedi; "
            "tekrarlanan dokular da üretim kaynaklı olabilir."
        )
    else:
        integrity_summary = (
            "Bu görsel yerel bir rötuştan çok baştan sona üretilmiş göründüğü için "
            "göz, burun veya bel gibi alanlarda tekil halka gösterilmedi."
        )
    integrity_card = ReportItem(
        title="Sahne Bütünlüğü",
        status="info",
        summary=integrity_summary,
    )

    return title, summary, (synth_card, camera_card, integrity_card)


def _format_edit_turkish(keys: list[str]) -> str:
    names = [_EDIT_KEY_TO_LABEL[k].lower() for k in keys if k in _EDIT_KEY_TO_LABEL]
    if not names:
        return ""
    if len(names) == 1:
        return names[0]
    if len(names) == 2:
        return f"{names[0]} ve {names[1]}"
    return ", ".join(names[:-1]) + f" ve {names[-1]}"


def _build_dynamic_human_report(
    *,
    diagnosis_kind: str,
    verdict_level: str,
    scene_type: str,
    risk_percent: int,
    is_localized: bool,
    regions: list[SuspiciousRegion],
    color_state: str,
    grid_shift: bool,
    has_copy_move: bool,
    jpeg_plus_alert: bool,
    face_hits: set[str],
    waist_hit: bool,
    ai: _ParsedAiExpert,
    reg: _ParsedRegionExpert,
    seed: int,
) -> tuple[str, str, tuple[ReportItem, ...]]:
    """Her teşhis türü için özgün, tekrar etmeyen ve sıfır jargonlu Türkçe rapor üret."""
    is_high = verdict_level == "high"
    findings: list[ReportItem] = []

    secondary_edits = [
        k for k, p in reg.top_edits
        if p >= _REGION_DETECT_MIN and _EDIT_KEY_TO_DIAGNOSIS.get(k) != diagnosis_kind
    ]

    if diagnosis_kind == "copy_move":
        title = "Kopyalama İzi Tespit Edildi" if is_high else "Tekrarlanan Alan Şüphesi"
        if jpeg_plus_alert:
            summary = _pick(
                seed,
                (
                    "Fotoğraf içinde bir bölümden alınıp başka bir yere yapıştırılmış gibi eşleşen alanlar tespit edildi.",
                    "Aynı görselin farklı noktalarında birebir benzerlik taşıyan kopyalanmış bölge eşleşmesi yakalandı.",
                ),
            )
        else:
            summary = "Görselin farklı bölgelerinde birbirini tekrar eden ve yapıştırma şüphesi taşıyan noktalar bulundu."
        findings.append(
            ReportItem(
                title="Kopyalanan Alan Eşleşmesi",
                status="warning",
                summary="Fotoğrafın bir kesitinden çoğaltılmış izlenimi veren benzer doku kümeleri belirlendi; ısı haritası sekmesinden karşılaştırabilirsiniz.",
            )
        )
        findings.append(
            ReportItem(
                title="Yerleşim ve Kenar Uyumu",
                status="warning" if is_high else "info",
                summary="Eşleşen alanların çevresiyle ışık ve kenar geçişlerini yakından incelemeniz faydalı olacaktır.",
            )
        )
        if secondary_edits:
            findings.append(
                ReportItem(
                    title="Ek Bölgesel Gözlem",
                    status="info",
                    summary=f"Kopyalama eşleşmesine ek olarak {_format_edit_turkish(secondary_edits[:2])} kısmında da farklılık hissedildi.",
                )
            )

    elif diagnosis_kind == "eyes_retouch":
        title = "Göz Bölgesinde Düzenleme İzi" if is_high else "Göz Çevresi İncelenmeli"
        summary = _pick(
            seed,
            (
                "Göz ve iris çevresinde çevredeki doğal cilt dokusuyla uyuşmayan yerel bir müdahale fark edildi.",
                "Diğer yüz hatlarına kıyasla göz çevresinde belirgin bir renk, keskinlik veya şekil farkı öne çıkıyor.",
            ),
        )
        findings.append(
            ReportItem(
                title="Göz Çevresi Bulgusu",
                status="warning",
                summary="Göz bebeği, renk tonu veya göz kenarı dokusunda doğal çekimden ayrışan yerel izler tespit edildi.",
            )
        )
        findings.append(
            ReportItem(
                title="Çevre Cilt Uyumu",
                status="info" if not is_high else "warning",
                summary="Göz altı ve şakaklarla göz çevresindeki netlik geçişi arasında küçük bir doku farkı okunuyor.",
            )
        )
        findings.append(
            ReportItem(
                title="Diğer Yüz Özellikleri",
                status="clean" if not (face_hits & {"nose", "lips"}) else "info",
                summary=(
                    "Burun ve dudak hattında göz çevresindeki kadar belirgin bir müdahale izi görülmedi."
                    if not (face_hits & {"nose", "lips"})
                    else "Göz çevresine ek olarak yüzün alt kısmında da hafif bir ton veya doku farkı olabilir."
                ),
            )
        )

    elif diagnosis_kind == "nose_reshape":
        title = "Burun Hattında Oynama İzi" if is_high else "Burun Bölgesi İncelenmeli"
        summary = _pick(
            seed,
            (
                "Burun çevresinde şekillendirme veya yerel inceltme izini düşündüren bir doku ve çizgi farkı bulundu.",
                "Yüzün orta ekseninde burun kanatları ve köprüsü boyunca olağandışı bir ışık-geometri geçişi hissedildi.",
            ),
        )
        findings.append(
            ReportItem(
                title="Burun Hattı ve Oran",
                status="warning",
                summary="Burun kenarlarında hafif eğilme veya yanak dokusuyla çelişen yerel müdahale izleri öne çıkıyor.",
            )
        )
        findings.append(
            ReportItem(
                title="Işık ve Gölge Geçişi",
                status="warning" if is_high else "info",
                summary="Burun çevresindeki gölgeler yüzün geri kalanındaki ışık yönüyle tam örtüşmüyor olabilir.",
            )
        )
        findings.append(
            ReportItem(
                title="Yüz Bütünlüğü",
                status="clean" if "eyes" not in face_hits and "lips" not in face_hits else "info",
                summary=(
                    "Bulgular özellikle burun çevresinde toplanıyor; göz ve dudaklarda ek bir sorun öne çıkmadı."
                    if "eyes" not in face_hits and "lips" not in face_hits
                    else "Burun dışındaki yüz bölgelerini de büyütme aracıyla birlikte kontrol etmek yararlı olur."
                ),
            )
        )

    elif diagnosis_kind == "lips_edit":
        title = "Dudak Bölgesinde Düzenleme İzi" if is_high else "Dudak Bölgesi İncelenmeli"
        summary = _pick(
            seed,
            (
                "Dudak konturu veya renk yoğunluğunda çevresindeki ciltle uyuşmayan yerel bir düzenleme belirtisi var.",
                "Ağız ve dudak çevresinde dolgunlaştırma ya da yerel renklendirme izlenimi veren farklar öne çıkıyor.",
            ),
        )
        findings.append(
            ReportItem(
                title="Dudak Rengi ve Sınır",
                status="warning",
                summary="Dudak kenarlarında alışılmıştan keskin bir sınır veya belirgin bir ton yoğunluğu fark edildi.",
            )
        )
        findings.append(
            ReportItem(
                title="Yüzle Ton Uyumu",
                status="warning" if is_high else "info",
                summary="Dudak dokusunun canlılığı çene ve yanak bölgesindeki doğal ışık dağılımından kısmen ayrışıyor.",
            )
        )
        findings.append(
            ReportItem(
                title="Genel Yüz Görünümü",
                status="clean" if not (face_hits & {"eyes", "nose"}) else "info",
                summary=(
                    "İşaretli fark ağırlıklı olarak dudak çevresiyle sınırlı görünüyor."
                    if not (face_hits & {"eyes", "nose"})
                    else "Dudak dışındaki yakın yüz detaylarında da ufak bir uyum farkı hissedilebilir."
                ),
            )
        )

    elif diagnosis_kind == "skin_filter":
        title = "Cilt Filtresi veya Yumuşatma İzi" if is_high else "Cilt Dokusu İncelenmeli"
        summary = _pick(
            seed,
            (
                "Yüz cildinde doğal gözenekleri azaltan yumuşatma veya güzelleştirme filtresi izi tespit edildi.",
                "Yanak ve alın dokusu, göz ve saç gibi keskin alanlara kıyasla belirgin biçimde daha pürüzsüz görünüyor.",
            ),
        )
        findings.append(
            ReportItem(
                title="Cilt Yumuşatma Etkisi",
                status="warning",
                summary="Cilt yüzeyinde bölgesel pürüzsüzleştirme ya da leke giderme uygulandığına işaret eden doku kaybı var.",
            )
        )
        findings.append(
            ReportItem(
                title="Doğal Gözenek Dengesi",
                status="warning" if is_high else "info",
                summary="Yüzün yumuşatılan kısımları ile keskinliğini koruyan detaylar arasındaki geçiş doğal çekimden ayrışıyor.",
            )
        )
        findings.append(
            ReportItem(
                title="Genel Işık ve Renk",
                status="info" if color_state != "natural" else "clean",
                summary=(
                    "Cilt yumuşatmasına canlı renk veya filtre ayarı da eşlik ediyor olabilir."
                    if color_state != "natural"
                    else "Işık ve renk dengesi büyük ölçüde doğal; belirgin değişim cilt dokusunda yoğunlaşıyor."
                ),
            )
        )

    elif diagnosis_kind == "waist_reshape":
        title = "Bel Hattında Şekillendirme İzi" if is_high else "Bel Çevresi İncelenmeli"
        summary = _pick(
            seed,
            (
                "Bel ve gövde yan çizgilerinde inceltme veya yerel esnetme izini düşündüren bozulmalar görüldü.",
                "Vücut konturuyla hemen arkasındaki çizgiler arasında şekillendirme kaynaklı uyumsuzluk dikkat çekiyor.",
            ),
        )
        findings.append(
            ReportItem(
                title="Bel Çevresi Şekillendirme",
                status="warning",
                summary="Omuz ve kalça arasındaki geçişte doku gerilmesi veya yerel düzeltme izi öne çıkıyor.",
            )
        )
        findings.append(
            ReportItem(
                title="Arka Plan Çizgileri",
                status="warning" if is_high else "info",
                summary="Bel hizasının hemen dışındaki duvar, mobilya veya zemin hatlarını dikkatle incelemeniz önerilir.",
            )
        )
        findings.append(
            ReportItem(
                title="Vücut Duruşu Uyumu",
                status="info",
                summary="Diğer vücut bölgeleri görece olağan görünürken farklılık gövde yan hattında toplanıyor.",
            )
        )

    elif diagnosis_kind == "background_splice":
        title = "Arka Planda Değişim İzi" if is_high else "Arka Plan İncelenmeli"
        summary = _pick(
            seed,
            (
                "Ön plandaki kişiden çok arka plan bölümünde değiştirme, bulanıklaştırma veya ekleme izi fark edildi.",
                "Kişi silueti ile çevresindeki ortam arasında ışık ve netlik açısından ayrışan bir arka plan farkı var.",
            ),
        )
        findings.append(
            ReportItem(
                title="Arka Plan Değişimi",
                status="warning",
                summary="Kişinin dışındaki alanın dokusu ve keskinliği gerçek çekim ortamıyla tam uyuşmuyor olabilir.",
            )
        )
        findings.append(
            ReportItem(
                title="Kişi ve Kenar Geçişi",
                status="warning" if is_high else "info",
                summary="Omuz, saç ve kıyafet sınırlarında doğal derinlikten farklı keskin veya yapay geçişler görülebilir.",
            )
        )
        findings.append(
            ReportItem(
                title="Ortam Işığı Uyumu",
                status="info",
                summary="Ön plan ile arka planın renk sıcaklığı ve aydınlatma yönünü karşılaştırmanız yararlı olur.",
            )
        )

    elif diagnosis_kind == "color_grading":
        title = "Belirgin Renk ve Filtre Etkisi"
        summary = _pick(
            seed,
            (
                "Tek bir bölgede kesme ya da yapıştırma yerine fotoğrafın geneline uygulanan güçlü bir renk düzenlemesi hissedildi.",
                "Görselin bütününde doğal çekimi aşan doygunluk ve kontrast müdahalesi öne çıkıyor.",
            ),
        )
        findings.append(
            ReportItem(
                title="Genel Renk ve Ton Ayarı",
                status="warning" if is_high else "info",
                summary="Fotoğrafın renk canlılığı ve ton dengesi belirgin bir filtre veya düzenleme işleminden geçmiş gibi görünüyor.",
            )
        )
        findings.append(
            ReportItem(
                title="Işık ve Kontrast Dengesi",
                status="info",
                summary="Açık ve koyu alanlar arasındaki farklar kamera varsayılanından daha sert ayarlanmış olabilir.",
            )
        )
        findings.append(
            ReportItem(
                title="Yapısal Müdahale Kontrolü",
                status="clean",
                summary="Renk etkisi dışında net bir nesne ekleme, çıkarma veya kopyalama odağına rastlanmadı.",
            )
        )

    elif diagnosis_kind == "splice_or_retouch":
        if is_localized:
            title = "Düzenleme İzleri Tespit Edildi" if is_high else "Belirli Bir Alan İncelenmeli"
            summary = _pick(
                seed,
                (
                    "İşaretlenen alanda fotoğrafın geri kalanıyla uyuşmayan belirgin bir doku veya kayıt farkı görüldü.",
                    "Görselin belirli bir bölümünde ekleme ya da yerel rötuş izini düşündüren tutarsızlık yakalandı.",
                ),
            )
            findings.append(
                ReportItem(
                    title="Yerel Düzenleme İzleri",
                    status="warning",
                    summary="Çember içine alınan bölgenin dokusu ve kayıt yapısı çevresindeki alanlardan belirgin biçimde ayrılıyor.",
                )
            )
            findings.append(
                ReportItem(
                    title="Doku ve Geçiş Kontrolü",
                    status="warning" if is_high else "info",
                    summary="Büyüteçle işaretli alanın sınırlarını gezinerek ışık ve keskinlik değişimini doğrulayabilirsiniz.",
                )
            )
        else:
            title = "Genel Kayıt Farkı Tespit Edildi" if is_high else "İncelenmesi Önerilir"
            summary = _pick(
                seed,
                (
                    "Tek bir küçük noktadan çok fotoğrafın geneline yayılan bir düzenleme veya yeniden kaydetme izi algılandı.",
                    "Görsel genelinde alışılmış kamera kaydından farklılaşan doku ve sıkıştırma örüntüleri mevcut.",
                ),
            )
            findings.append(
                ReportItem(
                    title="Genel Kayıt Farkı",
                    status="warning" if is_high else "info",
                    summary="Görselin tamamında sonradan işlenme veya farklı kaynaklarla birleştirilme belirtileri hissediliyor.",
                )
            )
            findings.append(
                ReportItem(
                    title="Doku ve Geçiş Kontrolü",
                    status="info",
                    summary="Net bir tekil odak ayrışmadığı için fotoğrafın genel ışık, kenar ve gölge tutarlılığını kontrol etmeniz önerilir.",
                )
            )
        if grid_shift:
            findings.append(
                ReportItem(
                    title="Kayıt Düzeni Uyumu",
                    status="warning" if is_high else "info",
                    summary="Görselin bazı bölümlerinde diğer kısımlarla aynı hizaya oturmayan kayıt katmanları fark edildi.",
                )
            )

    elif diagnosis_kind == "clean_portrait":
        title = _pick(seed, ("Oynama İzi Görülmedi", "Portre Doğal Görünüyor", "Belirgin Müdahale Yok"))
        summary = _pick(
            seed,
            (
                "Yüzdeki doku, gölgeler ve cilt geçişleri doğal bir fotoğraf bütünlüğü sergiliyor.",
                "Göz, burun, dudak ve cilt hattında kayda değer bir rötuş veya değiştirme izine rastlanmadı.",
            ),
        )
        findings.append(
            ReportItem(
                title="Yüz Doğallığı",
                status="clean",
                summary="Yüz hatları ve mimik çevresi doğal bir kamera çekimiyle uyumlu görünüyor.",
            )
        )
        findings.append(
            ReportItem(
                title="Cilt ve Göz Dengesi",
                status="clean",
                summary="Cilt dokusu aşırı yumuşatılmamış; göz ve dudak tonları çevresiyle dengeli.",
            )
        )
        findings.append(
            ReportItem(
                title="Ortam Uyumu",
                status="info" if color_state != "natural" else "clean",
                summary=(
                    "Renkler canlı görünüyor; bunun dışında kişi ile arka plan uyumu doğal."
                    if color_state != "natural"
                    else "Ön plandaki kişi ile arka planın ışık ve keskinlik geçişleri tutarlı."
                ),
            )
        )

    elif diagnosis_kind == "clean_full_body":
        title = _pick(seed, ("Oynama İzi Görülmedi", "Görsel Doğal Görünüyor", "Belirgin Müdahale Yok"))
        summary = _pick(
            seed,
            (
                "Vücut oranları, kıyafet hatları ve arka plan çizgileri uyumlu; belirgin bir inceltme ya da ekleme izi yok.",
                "Boydan görünümde hem kişi konturu hem çevre dokusu doğal bir çekim karakteri taşıyor.",
            ),
        )
        findings.append(
            ReportItem(
                title="Vücut Oranı ve Hatlar",
                status="clean",
                summary="Omuz, bel ve kalça çevresinde şekillendirme veya çekme kaynaklı bir bozulma görülmedi.",
            )
        )
        findings.append(
            ReportItem(
                title="Kişi ve Arka Plan Uyumu",
                status="clean",
                summary="Kişi sınırları ve arkasındaki nesneler tutarlı bir derinlik ve çizgi düzeni içinde.",
            )
        )
        findings.append(
            ReportItem(
                title="Işık Doğallığı",
                status="info" if color_state != "natural" else "clean",
                summary=(
                    "Genel renk tonu belirgin biçimde canlı; bunun dışında çekim ışığı dengeli."
                    if color_state != "natural"
                    else "Gövde ve ortam üzerindeki aydınlatma ile renk dengesi doğal sınırlar içinde."
                ),
            )
        )

    elif diagnosis_kind == "clean_nature":
        title = _pick(seed, ("Oynama İzi Görülmedi", "Doğa Sahnesi Doğal", "Belirgin Müdahale Yok"))
        summary = _pick(
            seed,
            (
                "Doğal doku, ışık geçişleri ve açık hava renkleri tutarlı; ekleme veya kopyalama izine rastlanmadı.",
                "Manzara detayları ve gökyüzü geçişleri orijinal bir açık hava çekimiyle uyumlu görünüyor.",
            ),
        )
        findings.append(
            ReportItem(
                title="Doğal Doku ve Detay",
                status="clean",
                summary="Ağaç, zemin ve uzak alan detaylarında yapay keskinlik kopuşu görülmedi.",
            )
        )
        findings.append(
            ReportItem(
                title="Gökyüzü ve Işık Geçişi",
                status="info" if color_state != "natural" else "clean",
                summary=(
                    "Açık hava renkleri oldukça canlı; hafif bir çekim veya renk ayarı yapılmış olabilir."
                    if color_state != "natural"
                    else "Güneş ışığı, gölgeler ve ufuk geçişleri doğal bir dağılım gösteriyor."
                ),
            )
        )
        findings.append(
            ReportItem(
                title="Tekrarlanan Desen Kontrolü",
                status="clean" if not has_copy_move else "info",
                summary=(
                    "Bitki örtüsü veya bulutlar arasında yapıştırılmış kopya alan bulgusu saptanmadı."
                    if not has_copy_move
                    else "Doğal tekrar eden dokulardan kaynaklı küçük benzerlikler gözlendi; müdahale kanıtı oluşmadı."
                ),
            )
        )

    else:  # clean_general
        title = _pick(seed, ("Oynama İzi Görülmedi", "Belirgin Müdahale Yok", "Görsel Tutarlı Görünüyor"))
        summary = _pick(
            seed,
            (
                "Fotoğrafın genel dokusu, kenar keskinliği ve renk dengesi tutarlı; şüpheli bir müdahale izi görülmedi.",
                "İncelenen görselde kopyalama, ekleme veya belirgin bir yerel düzenleme sinyaline rastlanmadı.",
            ),
        )
        findings.append(
            ReportItem(
                title="Genel Görsel Bütünlük",
                status="clean",
                summary="Görüntüdeki nesneler ve yüzey dokuları birbiriyle uyumlu bir kayıt yapısı gösteriyor.",
            )
        )
        findings.append(
            ReportItem(
                title="Işık ve Ton Dengesi",
                status="info" if color_state != "natural" else "clean",
                summary=(
                    "Renkler dikkat çekici derecede canlı; genel bir ton düzenlemesi yapılmış olabilir."
                    if color_state != "natural"
                    else "Parlaklık ve renk dağılımı olağan kamera çekimi aralığında."
                ),
            )
        )
        findings.append(
            ReportItem(
                title="Kopyalama Taraması",
                status="clean" if not has_copy_move else "info",
                summary=(
                    "Görsel içinde başka bir alandan çoğaltılmış parça eşleşmesi bulunmadı."
                    if not has_copy_move
                    else "Doğal tekrar eden yüzeyler nedeniyle zararsız benzer noktalar görüldü."
                ),
            )
        )

    # İkincil öğrenilmiş bölge bulgusu varsa (özellikle yüz/vücut teşhislerinde) ekle
    if (
        diagnosis_kind not in ("copy_move", "clean_portrait", "clean_full_body", "clean_nature", "clean_general")
        and secondary_edits
        and verdict_level != "low"
    ):
        findings.append(
            ReportItem(
                title="Eşlik Eden Alanlar",
                status="info",
                summary=f"Ana bulgunun yanında {_format_edit_turkish(secondary_edits[:2])} bölümünde de hafif değişiklik izi saptandı.",
            )
        )

    # Sınırda yapay zekâ sinyali varsa (tam AI eşiğinin altında ama kayda değer) kullanıcıyı bilgilendir
    ai_borderline_cut = max(0.38, ai.ai_threshold - 0.18)
    if ai.available and ai_borderline_cut <= ai.p_ai < ai.ai_threshold:
        ai_pct = int(round(ai.p_ai * 100.0))
        findings.append(
            ReportItem(
                title="Yapay Zekâ Ön Kontrolü",
                status="info",
                summary=f"Tam sentetik üretim kararı oluşmadı; ancak sınırda kalan bir yapay görünüm izi (%{ai_pct}) kaydedildi.",
            )
        )

    # İstemeden de olsa en fazla 4 sade kart kalsın
    return title, summary, tuple(findings[:4])


def _choose_diagnosis_kind(
    *,
    verdict_level: str,
    scene_type: str,
    jpeg_plus_alert: bool,
    has_clustered_copy: bool,
    region_winner: str | None,
    regions: list[SuspiciousRegion],
    face_hits: set[str],
    waist_hit: bool,
    color_state: str,
    is_localized: bool,
) -> str:
    if verdict_level == "ai":
        return "ai_generated"
    if jpeg_plus_alert or has_clustered_copy:
        return "copy_move"
    if region_winner is not None and region_winner in _EDIT_KEY_TO_DIAGNOSIS:
        return _EDIT_KEY_TO_DIAGNOSIS[region_winner]

    if verdict_level != "low":
        labels = [r.label for r in regions]
        for lbl in labels:
            if lbl in _LABEL_TO_DIAGNOSIS:
                return _LABEL_TO_DIAGNOSIS[lbl]
        if "eyes" in face_hits:
            return "eyes_retouch"
        if "nose" in face_hits:
            return "nose_reshape"
        if "lips" in face_hits:
            return "lips_edit"
        if "skin" in face_hits:
            return "skin_filter"
        if waist_hit:
            return "waist_reshape"
        if color_state == "strong" and not is_localized:
            return "color_grading"
        return "splice_or_retouch"

    return {
        "portrait": "clean_portrait",
        "full_body": "clean_full_body",
        "nature": "clean_nature",
    }.get(scene_type, "clean_general")


def analyze_image_for_user(
    image_path: str | Path,
    features: Mapping[str, float],
    model_score: float | None,
    model_label: int | None,
    decision_threshold: float = 0.40,
    *,
    ai_result: Mapping[str, Any] | None = None,
    region_result: Mapping[str, Any] | None = None,
    jpeg_plus_alert: bool = False,
    human_only_region: bool = False,
) -> UserAnalysisReport:
    """Fotoğrafı sade Türkçe rapor ve isteğe bağlı bölgesel odaklarla analiz et."""
    raw = ip.analyze_raw(str(image_path))
    image_bgr = raw.image_bgr
    orig_shape = image_bgr.shape[:2]
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image_hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)

    ai = _parse_ai_result(ai_result)
    reg = _parse_region_result(region_result)

    # Sahne tespiti (AI modunda da doğru sahne etiketi gösterilir)
    pose = _detect_pose_mediapipe(image_rgb, orig_shape)
    face = _detect_face_mediapipe(image_rgb, orig_shape)
    if face is None:
        face = _detect_face_opencv(image_bgr)
    if pose is not None:
        scene_type = "full_body"
    elif face is not None:
        scene_type = "portrait"
    elif _is_nature_scene(image_hsv):
        scene_type = "nature"
    else:
        scene_type = "general"

    # 1. TAM YAPAY ZEKÂ MODU: sıfır organ/yüz halkası, tamamen ayrı AI rapor kartları
    if ai.available and ai.p_ai >= ai.ai_threshold:
        ai_pct = int(round(np.clip(ai.p_ai, 0.0, 1.0) * 100.0))
        seed = _image_variant_seed(image_bgr, ai_pct)
        v_title, v_summary, ai_findings = _build_ai_report(
            ai=ai,
            scene_type=scene_type,
            jpeg_plus_alert=bool(jpeg_plus_alert),
            seed=seed,
        )
        return UserAnalysisReport(
            verdict_level="ai",
            verdict_title=v_title,
            verdict_summary=v_summary,
            risk_percent=ai_pct,
            scene_type=scene_type,
            scene_label=_SCENE_LABELS[scene_type],
            is_localized=False,
            regions=(),
            findings=ai_findings,
            diagnosis_kind="ai_generated",
        )

    # 2. GERÇEK / İNSAN FOTOĞRAFI MODU
    verdict_level, _legacy_title, risk_percent, used_score = _resolve_verdict(
        model_score=model_score,
        model_label=model_label,
        decision_threshold=decision_threshold,
        features=features,
    )

    if jpeg_plus_alert:
        if verdict_level == "low":
            verdict_level = "high"
        risk_percent = max(risk_percent, 78)

    v3_maps = _safe_v3_maps(image_bgr)
    susp_map = _compute_suspicion_map(raw, v3_maps=v3_maps)

    person_mask = _detect_person_mask(image_rgb, orig_shape) if (pose is not None or face is not None) else None
    if pose is not None and person_mask is not None:
        masked_waist = cv2.bitwise_and(pose.waist_mask, person_mask)
        if cv2.countNonZero(masked_waist) >= 60:
            pose.waist_mask = masked_waist
            pose.torso_left_strip = cv2.bitwise_and(pose.torso_left_strip, person_mask)
            pose.torso_right_strip = cv2.bitwise_and(pose.torso_right_strip, person_mask)

    # Kümeli kopyala-yapıştır odakları (bilateral yüz simetrisi filtresi korunuyor!)
    has_clustered_copy = False
    raw_regions: list[_RawRegion] = []
    if verdict_level != "low" or jpeg_plus_alert:
        kp_detail = _safe_detailed_keypoints(image_bgr)
        if kp_detail is not None:
            clustered = getattr(kp_detail, "clustered_pairs", ()) or ()
            compactness = float(getattr(kp_detail, "cluster_compactness", 0.0) or 0.0)
            filtered_clustered = _filter_bilateral_face_pairs(clustered, face, orig_shape)
            if len(filtered_clustered) >= 4:
                copy_regs = _regions_from_copy_clusters(filtered_clustered, compactness, orig_shape, susp_map)
                if copy_regs:
                    has_clustered_copy = True
                    raw_regions = copy_regs

    # Uzman 3 füzyonu: yalnızca insan/portre sahnelerinde öğrenilmiş maske ve temiz selfie koruması
    is_human_scene = scene_type in {"portrait", "full_body"}
    region_winner: str | None = None
    learned_regions: list[SuspiciousRegion] = []
    clean_selfie_suppressed = False
    strong_classic_cut = max(float(decision_threshold) + 0.14, 0.58)
    classic_is_low = (
        not jpeg_plus_alert
        and not has_clustered_copy
        and (used_score < strong_classic_cut)
        and (model_label != 1 or used_score < max(float(decision_threshold) + 0.08, 0.50))
    )
    borderline_classic_on_very_clean_face = (
        not jpeg_plus_alert
        and used_score < float(decision_threshold) + 0.10
        and reg.edit_prob < 0.25
    )

    if (not human_only_region or is_human_scene) and reg.available:
        if (reg.edit_prob < _REGION_CLEAN_GUARD and classic_is_low) or borderline_classic_on_very_clean_face:
            # Temiz selfie koruması: yanlış ELA/SIFT organ halkalarını bastır.
            clean_selfie_suppressed = True
            has_clustered_copy = False
            raw_regions = []
            is_localized = False
        elif reg.edit_prob >= _REGION_DETECT_MIN:
            if reg.top_edits:
                region_winner = reg.top_edits[0][0]
            reg_severity = "high" if reg.edit_prob >= _REGION_HIGH_MIN else "medium"
            if reg.edit_prob >= _REGION_HIGH_MIN:
                verdict_level = "high"
                risk_percent = max(risk_percent, int(round(reg.edit_prob * 100.0)))
            elif verdict_level == "low":
                verdict_level = "medium"
                risk_percent = max(risk_percent, int(round(reg.edit_prob * 100.0)))

            if (
                not jpeg_plus_alert
                and not has_clustered_copy
                and reg.mask_map is not None
                and region_winner is not None
            ):
                extracted = _extract_regions_from_learned_mask(
                    reg.mask_map,
                    orig_shape,
                    region_winner,
                    reg_severity,
                )
                if extracted:
                    learned_regions = extracted

    regions: list[SuspiciousRegion] = []
    if clean_selfie_suppressed:
        is_localized = False
        regions = []
    elif learned_regions:
        is_localized = True
        regions = learned_regions
    elif raw_regions:
        is_localized = True
        severity = "medium" if verdict_level == "medium" else "high"
        for rr in raw_regions:
            label = _label_region(rr, face, pose, person_mask)
            regions.append(
                SuspiciousRegion(
                    cx=rr.cx,
                    cy=rr.cy,
                    rx=rr.rx,
                    ry=rr.ry,
                    intensity=rr.intensity,
                    label=label,
                    severity=severity,
                )
            )
    else:
        is_localized, fallback_raw = _extract_localized_regions(susp_map, verdict_level)
        if is_localized:
            severity = "medium" if verdict_level == "medium" else "high"
            for rr in fallback_raw:
                label = _label_region(rr, face, pose, person_mask)
                regions.append(
                    SuspiciousRegion(
                        cx=rr.cx,
                        cy=rr.cy,
                        rx=rr.rx,
                        ry=rr.ry,
                        intensity=rr.intensity,
                        label=label,
                        severity=severity,
                    )
                )

    # Yardımcı sinyaller (rapor çeşitliliği ve klasik yedek teşhis için)
    face_hits: set[str] = set()
    if face is not None and not clean_selfie_suppressed:
        face_hits = _measure_face_signals(
            image_bgr=image_bgr,
            image_hsv=image_hsv,
            susp_map=susp_map,
            face=face,
            labeled_regions=regions,
            verdict_level=verdict_level,
            v3_maps=v3_maps,
        )
    waist_hit = (
        _measure_waist_signal(image_bgr, susp_map, pose, regions, verdict_level)
        if (pose is not None and not clean_selfie_suppressed)
        else False
    )
    color_state = _measure_global_color(image_bgr, image_hsv, scene_type)
    grid_shift = _has_grid_shift(v3_maps, verdict_level)

    orb_inliers = int(round(float(features.get("orb_inlier_count", 0.0) or 0.0)))
    sift_inliers = int(round(float(features.get("sift_inlier_count", 0.0) or 0.0)))
    has_copy_move = (
        bool(jpeg_plus_alert)
        or has_clustered_copy
        or (face is None and (orb_inliers >= 4 or sift_inliers >= 4))
    )

    diagnosis_kind = _choose_diagnosis_kind(
        verdict_level=verdict_level,
        scene_type=scene_type,
        jpeg_plus_alert=bool(jpeg_plus_alert),
        has_clustered_copy=has_clustered_copy,
        region_winner=region_winner,
        regions=regions,
        face_hits=face_hits,
        waist_hit=waist_hit,
        color_state=color_state,
        is_localized=is_localized,
    )

    seed = _image_variant_seed(image_bgr, risk_percent)
    verdict_title, verdict_summary, findings = _build_dynamic_human_report(
        diagnosis_kind=diagnosis_kind,
        verdict_level=verdict_level,
        scene_type=scene_type,
        risk_percent=risk_percent,
        is_localized=is_localized,
        regions=regions,
        color_state=color_state,
        grid_shift=grid_shift,
        has_copy_move=has_copy_move,
        jpeg_plus_alert=bool(jpeg_plus_alert),
        face_hits=face_hits,
        waist_hit=waist_hit,
        ai=ai,
        reg=reg,
        seed=seed,
    )

    return UserAnalysisReport(
        verdict_level=verdict_level,
        verdict_title=verdict_title,
        verdict_summary=verdict_summary,
        risk_percent=risk_percent,
        scene_type=scene_type,
        scene_label=_SCENE_LABELS[scene_type],
        is_localized=is_localized,
        regions=tuple(regions),
        findings=findings,
        diagnosis_kind=diagnosis_kind,
    )
