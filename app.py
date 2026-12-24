"""ImageTrace V4 sade kullanıcı arayüzü.

Arka planda 4 aşamalı JPEG güvenlik kalkanı, mtime_ns anahtarlı model önbelleği
(Uzman 1 klasik, Uzman 2 yapay zekâ üretimi, Uzman 3 yerel bölge analizi ve
JPEG Plus kopyalama taraması), şema/mod uyumluluk kontrolü ve birebir çıkarım
paritesi korunur. Son kullanıcıya sıfır teknik jargonla renk kodlu karar kartı,
büyüteçli ana inceleme sekmesi ve teşhise özgü Türkçe rapor sunulur.
"""

from __future__ import annotations

import hashlib
import html
import io
import json
import os
import subprocess
import tempfile

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import cv2
import numpy as np
from PIL import Image
import streamlit as st

from motor.imagetrace_plus import analyze_bytes
from src.joint_decision import joint_decision
from src.baseline_ip import (
    BASELINE_FEATURE,
    DEFAULT_BASELINE_REPORT_PATH,
    load_baseline_threshold,
    predict_baseline,
)
from src.forensic_explainer import (
    ReportItem,
    UserAnalysisReport,
    analyze_image_for_user,
)
from src.train_rf import (
    DEFAULT_MODEL_PATH,
    load_model_bundle,
    predict_with_bundle,
)
from src.ui_visuals import (
    draw_suspicious_regions,
    render_interactive_magnifier,
)
from src.vision_bridge import (
    FEATURE_SCHEMA_VERSION,
    extract_features,
    generate_visuals,
    get_vision_mode,
)

MAX_FILE_SIZE_MB = 10
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024
MAX_MEGAPIXELS = 20
MAX_PIXELS = MAX_MEGAPIXELS * 1_000_000
DEFAULT_DECISION_THRESHOLD = 0.40
DEFAULT_AI_THRESHOLD = 0.60
_JPEG_SOI = b"\xff\xd8\xff"
_APP_ROOT = Path(__file__).resolve().parent
MODEL_ENV_VAR = "IMAGETRACE_MODEL_PATH"
AI_MODEL_ENV_VAR = "IMAGETRACE_AI_MODEL_PATH"
REGION_MODEL_ENV_VAR = "IMAGETRACE_REGION_MODEL_PATH"
DEFAULT_AI_MODEL_PATH = Path("models") / "ai_expert.pt"
DEFAULT_REGION_MODEL_PATH = Path("models") / "region_expert.pt"
USER_FEEDBACK_PATH = _APP_ROOT / "reports" / "user_feedback.jsonl"

_DECISION_PALETTES: dict[str, tuple[str, str]] = {
    "Yapay Zekâ Üretimi": ("#6d28d9", "#f5f3ff"),
    "Şüpheli": ("#9f1239", "#fff1f2"),
    "İncelenmesi Önerilir": ("#b45309", "#fffbeb"),
    "İnceleme gerekli": ("#854d0e", "#fffbeb"),
    "Alarm yok": ("#065f46", "#ecfdf5"),
}

_ITEM_STYLES: dict[str, dict[str, str]] = {
    "clean": {
        "icon": "✅",
        "bg": "#f0fdf4",
        "border": "#dcfce7",
    },
    "warning": {
        "icon": "⚠️",
        "bg": "#fffbeb",
        "border": "#fef3c7",
    },
    "info": {
        "icon": "ℹ️",
        "bg": "#f1f5f9",
        "border": "#e2e8f0",
    },
    "ai": {
        "icon": "✨",
        "bg": "#f5f3ff",
        "border": "#ddd6fe",
    },
}

_PAGE_CSS = """<style>
#MainMenu, footer, [data-testid="stToolbar"] {visibility: hidden; height: 0;}
[data-testid="stHeader"] {background: transparent; height: 0;}
.stApp {
background: linear-gradient(180deg, #f8fafc 0%, #f1f5f9 100%);
color: #0f172a;
font-family: "Inter", "Segoe UI", -apple-system, BlinkMacSystemFont, sans-serif;
}
.block-container {
max-width: 820px !important;
padding-top: 2.2rem !important;
padding-bottom: 2.8rem !important;
padding-left: 1.25rem !important;
padding-right: 1.25rem !important;
}
.it-header {
text-align: center;
margin: 0 auto 1.65rem auto;
max-width: 640px;
}
.it-brand {
display: inline-flex;
align-items: center;
justify-content: center;
gap: 0.6rem;
margin-bottom: 0.55rem;
}
.it-logo {
width: 38px;
height: 38px;
border-radius: 12px;
background: linear-gradient(135deg, #0f172a 0%, #334155 100%);
display: inline-flex;
align-items: center;
justify-content: center;
box-shadow: 0 6px 18px rgba(15, 23, 42, 0.14);
}
.it-title {
font-size: 2.05rem;
font-weight: 800;
letter-spacing: -0.03em;
color: #0f172a;
line-height: 1.1;
}
.it-subtitle {
margin: 0;
font-size: 1.02rem;
line-height: 1.5;
color: #475569;
font-weight: 400;
}
[data-testid="stFileUploader"] {
margin-bottom: 1.1rem;
}
[data-testid="stFileUploader"] label {
display: none !important;
}
[data-testid="stFileUploaderDropzone"] {
background: #ffffff !important;
border: 2px dashed #cbd5e1 !important;
border-radius: 18px !important;
padding: 1.6rem 1.4rem !important;
box-shadow: 0 4px 20px rgba(15, 23, 42, 0.04) !important;
transition: border-color 0.2s ease, box-shadow 0.2s ease, background 0.2s ease !important;
}
[data-testid="stFileUploaderDropzone"]:hover {
border-color: #64748b !important;
background: #fcfdff !important;
box-shadow: 0 8px 26px rgba(15, 23, 42, 0.07) !important;
}
[data-testid="stFileUploaderDropzone"] button {
border-radius: 10px !important;
font-weight: 600 !important;
background: #0f172a !important;
color: #ffffff !important;
border: none !important;
padding: 0.45rem 1rem !important;
}
[data-testid="stFileUploaderDropzone"] button:hover {
background: #1e293b !important;
}
[data-testid="stFileUploaderDropzoneInstructions"] > div,
[data-testid="stFileUploaderDropzoneInstructions"] span,
[data-testid="stFileUploaderDropzoneInstructions"] small {
display: none !important;
}
[data-testid="stFileUploaderDropzoneInstructions"] {
display: flex !important;
align-items: center !important;
color: #64748b !important;
font-size: 0 !important;
}
[data-testid="stFileUploaderDropzoneInstructions"]::after {
content: "Sürükleyip bırakın · JPEG, en fazla 10 MB";
font-size: 0.9rem !important;
color: #64748b !important;
font-weight: 500 !important;
line-height: 1.4 !important;
}
[data-testid="stFileUploaderFile"] {
background: #ffffff !important;
border: 1px solid #e2e8f0 !important;
border-radius: 12px !important;
padding: 0.45rem 0.75rem !important;
}
.it-report-card {
background: #ffffff;
border: 1px solid #e2e8f0;
border-radius: 20px;
padding: 1.35rem 1.45rem 1.2rem 1.45rem;
margin: 0.85rem 0 1.4rem 0;
box-shadow: 0 10px 28px rgba(15, 23, 42, 0.05);
}
.it-report-card--ai {
border-color: #ddd6fe;
box-shadow: 0 10px 28px rgba(109, 40, 217, 0.08);
}
.it-report-header {
display: flex;
align-items: center;
justify-content: space-between;
gap: 0.75rem;
flex-wrap: wrap;
margin-bottom: 0.5rem;
}
.it-report-heading {
font-size: 1.08rem;
font-weight: 700;
color: #0f172a;
letter-spacing: -0.015em;
}
.it-report-verdict {
font-size: 0.96rem;
font-weight: 700;
color: #1e293b;
margin: 0 0 0.25rem 0;
}
.it-report-verdict--ai {
color: #6d28d9;
}
.it-report-lead {
font-size: 0.92rem;
color: #475569;
line-height: 1.45;
margin: 0 0 0.95rem 0;
}
.it-scene-badge {
display: inline-flex;
align-items: center;
gap: 0.35rem;
padding: 0.32rem 0.78rem;
border-radius: 999px;
background: #f1f5f9;
border: 1px solid #e2e8f0;
color: #334155;
font-size: 0.82rem;
font-weight: 600;
}
.it-scene-badge--ai {
background: #f5f3ff;
border-color: #ddd6fe;
color: #5b21b6;
}
.it-finding-list {
display: flex;
flex-direction: column;
gap: 0.65rem;
}
.it-finding-row {
display: flex;
align-items: flex-start;
gap: 0.75rem;
padding: 0.82rem 0.95rem;
border-radius: 14px;
border: 1px solid #e2e8f0;
}
.it-finding-icon {
font-size: 1.15rem;
line-height: 1.35;
flex-shrink: 0;
}
.it-finding-body {
min-width: 0;
flex: 1;
}
.it-finding-title {
font-size: 0.94rem;
font-weight: 700;
color: #0f172a;
margin-bottom: 0.16rem;
line-height: 1.3;
}
.it-finding-summary {
font-size: 0.9rem;
color: #334155;
line-height: 1.45;
margin: 0;
}
.it-feedback-prompt {
font-size: 0.94rem;
font-weight: 600;
color: #334155;
margin: 0;
line-height: 1.4;
}
.it-feedback-thanks {
text-align: center;
background: #f0fdf4;
border: 1px solid #bbf7d0;
color: #166534;
border-radius: 14px;
padding: 0.68rem 1rem;
margin: 0 0 1.15rem 0;
font-size: 0.92rem;
font-weight: 600;
}
[data-testid="stVerticalBlockBorderWrapper"] {
background: #ffffff !important;
border-color: #e2e8f0 !important;
border-radius: 16px !important;
padding: 0.55rem 0.95rem !important;
box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04) !important;
margin-bottom: 0.9rem !important;
}
.stButton > button {
border-radius: 10px !important;
border: 1px solid #cbd5e1 !important;
background: #f8fafc !important;
color: #0f172a !important;
font-weight: 600 !important;
font-size: 0.88rem !important;
padding: 0.38rem 0.85rem !important;
transition: all 0.16s ease !important;
box-shadow: none !important;
}
.stButton > button:hover {
background: #ffffff !important;
border-color: #64748b !important;
color: #0f172a !important;
}
.it-disclaimer {
text-align: center;
font-size: 0.82rem;
color: #64748b;
margin: 0.4rem auto 0 auto;
line-height: 1.45;
}
iframe[title="streamlit_components_v1.html"],
[data-testid="stCustomComponentV1"] iframe {
border: none !important;
border-radius: 20px !important;
display: block !important;
margin: 0 auto !important;
}
</style>"""


def resolve_model_path() -> Path:
    """Resolve active classic model path from env var override or default path."""
    override = os.environ.get(MODEL_ENV_VAR, "").strip()
    if override:
        return Path(override)
    if DEFAULT_MODEL_PATH.is_file():
        return DEFAULT_MODEL_PATH
    return _APP_ROOT / DEFAULT_MODEL_PATH


def resolve_ai_model_path() -> Path:
    """Resolve active AI detector path from env var override or default path."""
    override = os.environ.get(AI_MODEL_ENV_VAR, "").strip()
    if override:
        return Path(override)
    if DEFAULT_AI_MODEL_PATH.is_file():
        return DEFAULT_AI_MODEL_PATH
    return _APP_ROOT / DEFAULT_AI_MODEL_PATH


def resolve_region_model_path() -> Path:
    """Resolve active region localizer path from env var override or default path."""
    override = os.environ.get(REGION_MODEL_ENV_VAR, "").strip()
    if override:
        return Path(override)
    if DEFAULT_REGION_MODEL_PATH.is_file():
        return DEFAULT_REGION_MODEL_PATH
    return _APP_ROOT / DEFAULT_REGION_MODEL_PATH


def _safe_mtime_ns(path: Path) -> int:
    try:
        return path.stat().st_mtime_ns if path.is_file() else 0
    except OSError:
        return 0


def validate_uploaded_jpeg(raw_bytes: bytes) -> tuple[int, int]:
    """Validate JPEG header, byte size, and pixel count (<=20 MP) before full decode."""
    if not raw_bytes:
        raise ValueError("Yüklenen dosya boş. Lütfen geçerli bir JPEG fotoğraf seçin.")

    if len(raw_bytes) > MAX_FILE_SIZE_BYTES:
        size_mb = len(raw_bytes) / (1024 * 1024)
        raise ValueError(
            f"Dosya boyutu sınırı aşıldı ({size_mb:.2f} MB). "
            f"En fazla {MAX_FILE_SIZE_MB} MB boyutunda fotoğraf yükleyebilirsiniz."
        )

    if not raw_bytes.startswith(_JPEG_SOI):
        raise ValueError(
            "Bu dosya geçerli bir JPEG fotoğrafı değil "
            "(uzantısı .jpg olsa da içeriği farklı görünüyor)."
        )

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            width, height = img.size
    except Image.DecompressionBombError as exc:
        raise ValueError(
            f"Fotoğraf çözünürlüğü güvenlik sınırını aşıyor (en fazla {MAX_MEGAPIXELS} MP)."
        ) from exc
    except (OSError, ValueError) as exc:
        raise ValueError(
            "Fotoğraf dosyası okunamadı; dosya bozuk veya eksik olabilir."
        ) from exc

    if width <= 0 or height <= 0:
        raise ValueError("Fotoğraf boyutları geçersiz görünüyor.")

    total_pixels = int(width) * int(height)
    if total_pixels > MAX_PIXELS:
        mp = total_pixels / 1_000_000.0
        raise ValueError(
            f"Fotoğraf çözünürlüğü sınırı aşıldı ({width}×{height} = {mp:.1f} MP). "
            f"En fazla {MAX_MEGAPIXELS} MP boyutunda fotoğraf yükleyebilirsiniz."
        )

    return int(width), int(height)


def check_bundle_compatibility(bundle: Mapping[str, Any]) -> list[str]:
    """Verify loaded model bundle matches the active feature schema and vision mode."""
    warnings: list[str] = []
    bundle_schema = bundle.get("feature_schema_version")
    if bundle_schema != FEATURE_SCHEMA_VERSION:
        warnings.append(
            f"Model şema sürümü ({bundle_schema}) aktif şema sürümüyle "
            f"({FEATURE_SCHEMA_VERSION}) uyuşmuyor."
        )
    bundle_mode = bundle.get("vision_mode")
    active_mode = get_vision_mode()
    if bundle_mode != active_mode:
        warnings.append(
            f"Modelin eğitildiği görüntü işleme modu ({bundle_mode}) aktif modla "
            f"({active_mode}) uyuşmuyor."
        )
    return warnings


def resolve_baseline_threshold(bundle: Mapping[str, Any] | None) -> float | None:
    """Resolve locked baseline threshold from model bundle first, else baseline report."""
    if bundle is not None and bundle.get("baseline_threshold") is not None:
        return float(bundle["baseline_threshold"])
    if DEFAULT_BASELINE_REPORT_PATH.is_file():
        try:
            return load_baseline_threshold(DEFAULT_BASELINE_REPORT_PATH)
        except (OSError, ValueError):
            return None
    return None


@st.cache_resource(show_spinner=False)
def _load_cached_bundle(model_path_str: str, mtime_ns: int) -> dict[str, Any]:
    """Cache loaded classic model bundle in memory, auto-refreshing on mtime change."""
    _ = mtime_ns
    return load_model_bundle(model_path_str)


@st.cache_resource(show_spinner=False)
def _load_cached_ai_expert(model_path_str: str, mtime_ns: int) -> Any:
    """Lazily cache Uzman 2 (AI detector) keyed by file mtime_ns."""
    _ = mtime_ns
    from src.ai_detector import load_ai_expert

    return load_ai_expert(Path(model_path_str))


@st.cache_resource(show_spinner=False)
def _load_cached_region_expert(model_path_str: str, mtime_ns: int) -> Any:
    """Lazily cache Uzman 3 (region localizer) keyed by file mtime_ns."""
    _ = mtime_ns
    from src.region_expert import load_region_expert

    return load_region_expert(Path(model_path_str))


def get_active_model_bundle(
    model_path: Path,
) -> tuple[dict[str, Any] | None, str | None]:
    """Return ``(bundle, error_message)`` for the configured classic model bundle path."""
    if not model_path.is_file():
        return None, None
    try:
        mtime_ns = model_path.stat().st_mtime_ns
        return _load_cached_bundle(str(model_path), mtime_ns), None
    except Exception:
        return None, "Analiz hizmeti şu anda başlatılamadı. Lütfen biraz sonra tekrar deneyin."


def get_active_ai_bundle(model_path: Path) -> Any:
    """Gracefully load and cache Uzman 2 if present on disk; return None otherwise."""
    if not model_path.is_file():
        return None
    try:
        mtime_ns = model_path.stat().st_mtime_ns
        return _load_cached_ai_expert(str(model_path), mtime_ns)
    except Exception:
        return None


def get_active_region_bundle(model_path: Path) -> Any:
    """Gracefully load and cache Uzman 3 if present on disk; return None otherwise."""
    if not model_path.is_file():
        return None
    try:
        mtime_ns = model_path.stat().st_mtime_ns
        return _load_cached_region_expert(str(model_path), mtime_ns)
    except Exception:
        return None


def _run_ai_expert_safe(original_rgb: np.ndarray, ai_bundle: Any) -> dict[str, Any] | None:
    if ai_bundle is None:
        return None
    try:
        from src.ai_detector import predict_ai_expert

        res = predict_ai_expert(original_rgb, ai_bundle, is_bgr=False)
        return dict(res) if isinstance(res, Mapping) else None
    except Exception:
        return None


def _run_region_expert_safe(original_rgb: np.ndarray, region_bundle: Any) -> dict[str, Any] | None:
    if region_bundle is None:
        return None
    try:
        from src.region_expert import predict_region_expert

        original_bgr = cv2.cvtColor(original_rgb, cv2.COLOR_RGB2BGR)
        res = predict_region_expert(original_bgr, region_bundle)
        return dict(res) if isinstance(res, Mapping) else None
    except Exception:
        return None


def _extract_region_edits(region_result: Mapping[str, Any] | None) -> tuple[float | None, tuple[str, ...]]:
    if not isinstance(region_result, Mapping) or not bool(region_result.get("available")):
        return None, ()
    raw_prob = region_result.get("edit_prob")
    region_prob = float(raw_prob) if isinstance(raw_prob, (int, float)) and not isinstance(raw_prob, bool) else None
    top_edits = region_result.get("top_edits") or ()
    picked: list[str] = []
    for item in top_edits:
        if isinstance(item, (tuple, list)) and len(item) >= 2:
            name, score = str(item[0]).strip().lower(), item[1]
            if isinstance(score, (int, float)) and not isinstance(score, bool) and float(score) >= 0.45:
                picked.append(name)
    if not picked and region_prob is not None and region_prob >= 0.45:
        edit_types = region_result.get("edit_types") or {}
        if isinstance(edit_types, Mapping) and edit_types:
            best_name = max(
                edit_types.items(),
                key=lambda kv: float(kv[1]) if isinstance(kv[1], (int, float)) and not isinstance(kv[1], bool) else -1.0,
            )[0]
            picked.append(str(best_name).strip().lower())
    return region_prob, tuple(picked)


def analyze_uploaded_bytes(
    raw_bytes: bytes,
    bundle: Mapping[str, Any] | None = None,
    *,
    baseline_threshold: float | None = None,
    ai_result: Mapping[str, Any] | None = None,
    region_result: Mapping[str, Any] | None = None,
    jpeg_plus_alert: bool = False,
) -> dict[str, Any]:
    """Validate JPEG bytes, extract features/visuals, run classic model & build user report."""
    width, height = validate_uploaded_jpeg(raw_bytes)

    rf_label: int | None = None
    rf_score: float | None = None
    raw_threshold = bundle.get("decision_threshold") if bundle is not None else None
    decision_threshold = (
        float(raw_threshold)
        if raw_threshold is not None
        else DEFAULT_DECISION_THRESHOLD
    )

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir) / "uploaded.jpg"
        tmp_path.write_bytes(raw_bytes)
        features = extract_features(tmp_path)
        visuals = generate_visuals(tmp_path)

        if bundle is not None and not check_bundle_compatibility(bundle):
            rf_label, rf_score = predict_with_bundle(bundle, features)

        user_report = analyze_image_for_user(
            tmp_path,
            features,
            rf_score,
            rf_label,
            decision_threshold=decision_threshold,
            ai_result=ai_result,
            region_result=region_result,
            jpeg_plus_alert=bool(jpeg_plus_alert),
        )

    effective_threshold = (
        float(baseline_threshold)
        if baseline_threshold is not None
        else resolve_baseline_threshold(bundle)
    )
    baseline_label: int | None = None
    if effective_threshold is not None:
        baseline_label = int(
            predict_baseline([features[BASELINE_FEATURE]], effective_threshold)[0]
        )

    original_rgb = visuals["original"]
    regions_to_draw = user_report.regions if user_report.is_localized else ()
    annotated_rgb = draw_suspicious_regions(original_rgb, regions_to_draw)

    return {
        "width": width,
        "height": height,
        "megapixels": (width * height) / 1_000_000.0,
        "features": features,
        "visuals": visuals,
        "rf_label": rf_label,
        "rf_score": rf_score,
        "decision_threshold": decision_threshold,
        "baseline_threshold": effective_threshold,
        "baseline_label": baseline_label,
        "user_report": user_report,
        "annotated_rgb": annotated_rgb,
    }


def _render_header() -> None:
    logo_svg = (
        '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" '
        'stroke="#f8fafc" stroke-width="2.2" stroke-linecap="round" '
        'stroke-linejoin="round">'
        '<circle cx="11" cy="11" r="7"/>'
        '<path d="m20 20-3.8-3.8"/>'
        '<circle cx="11" cy="11" r="2.2" fill="#38bdf8" stroke="none"/>'
        "</svg>"
    )
    header_html = (
        '<div class="it-header">'
        '<div class="it-brand">'
        f'<span class="it-logo">{logo_svg}</span>'
        '<span class="it-title">ImageTrace</span>'
        "</div>"
        '<p class="it-subtitle">'
        "Yapay zekâ üretimi, yerel düzenleme izleri ve kopyalanmış alanları tek ekranda inceleyin."
        "</p>"
        "</div>"
    )
    st.markdown(header_html, unsafe_allow_html=True)


def render_decision(title: str, note: str) -> None:
    accent, bg = _DECISION_PALETTES.get(title, ("#854d0e", "#fffbeb"))
    safe_title = html.escape(str(title), quote=True)
    safe_note = html.escape(str(note), quote=True)
    st.markdown(
        f"""<div role="status" style="background:{bg};border:1px solid {accent}40;
        border-left:5px solid {accent};border-radius:14px;padding:16px 20px;margin-bottom:0.85rem">
        <div style="font-size:.77rem;letter-spacing:.09em;font-weight:700;color:{accent}">ORTAK KARAR</div>
        <div style="font-size:1.55rem;font-weight:750;color:{accent};margin:3px 0">{safe_title}</div>
        <div style="font-size:.95rem;color:#334155;line-height:1.45">{safe_note}</div></div>""",
        unsafe_allow_html=True,
    )


def _render_report_card(report: UserAnalysisReport) -> None:
    is_ai = str(getattr(report, "verdict_level", "")) == "ai"
    scene_label = html.escape(str(report.scene_label), quote=True)
    verdict_title = html.escape(str(report.verdict_title), quote=True)
    verdict_summary = html.escape(str(report.verdict_summary), quote=True)
    card_cls = "it-report-card it-report-card--ai" if is_ai else "it-report-card"
    badge_cls = "it-scene-badge it-scene-badge--ai" if is_ai else "it-scene-badge"
    verdict_cls = "it-report-verdict it-report-verdict--ai" if is_ai else "it-report-verdict"

    rows: list[str] = []
    for item in report.findings:
        if not isinstance(item, ReportItem):
            item_status = str(getattr(item, "status", "info"))
            item_title = str(getattr(item, "title", ""))
            item_summary = str(getattr(item, "summary", ""))
        else:
            item_status = item.status
            item_title = item.title
            item_summary = item.summary

        style = _ITEM_STYLES.get(item_status, _ITEM_STYLES["info"])
        rows.append(
            f'<div class="it-finding-row" style="background:{style["bg"]};'
            f'border-color:{style["border"]};">'
            f'<span class="it-finding-icon">{style["icon"]}</span>'
            '<div class="it-finding-body">'
            f'<div class="it-finding-title">{html.escape(item_title, quote=True)}</div>'
            f'<p class="it-finding-summary">{html.escape(item_summary, quote=True)}</p>'
            "</div>"
            "</div>"
        )

    findings_html = "".join(rows)
    if not findings_html:
        findings_html = (
            '<div class="it-finding-row" style="background:#f1f5f9;border-color:#e2e8f0;">'
            '<span class="it-finding-icon">ℹ️</span>'
            '<div class="it-finding-body">'
            '<div class="it-finding-title">Genel Değerlendirme</div>'
            '<p class="it-finding-summary">'
            "Fotoğraf genel olarak incelendi ve belirgin bir ek bulgu raporlanmadı."
            "</p></div></div>"
        )

    card_html = (
        f'<div class="{card_cls}">'
        '<div class="it-report-header">'
        '<span class="it-report-heading">İnceleme Özeti</span>'
        f'<span class="{badge_cls}">{scene_label}</span>'
        "</div>"
        f'<div class="{verdict_cls}">{verdict_title}</div>'
        f'<p class="it-report-lead">{verdict_summary}</p>'
        f'<div class="it-finding-list">{findings_html}</div>'
        "</div>"
    )
    st.markdown(card_html, unsafe_allow_html=True)


def _render_disclaimer() -> None:
    st.markdown(
        '<p class="it-disclaimer">'
        "Bu sonuç görsel analiz göstergesidir; kesin adli kanıt yerine geçmez."
        "</p>",
        unsafe_allow_html=True,
    )


def record_user_feedback(
    report: UserAnalysisReport,
    feedback_value: str,
    *,
    feedback_path: Path = USER_FEEDBACK_PATH,
    joint_title: str | None = None,
) -> dict[str, Any]:
    """Append privacy-safe user feedback as a single JSON line (no image/path)."""
    entry: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "scene_type": str(report.scene_type),
        "verdict_level": str(report.verdict_level),
        "risk_percent": max(0, min(100, int(report.risk_percent))),
        "feedback": str(feedback_value),
    }
    if joint_title is not None:
        entry["joint_decision"] = joint_title
    feedback_path.parent.mkdir(parents=True, exist_ok=True)
    with feedback_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry


def _handle_feedback_click(
    file_hash: str,
    report: UserAnalysisReport,
    feedback_value: str,
    joint_title: str,
) -> None:
    submitted: dict[str, str] = st.session_state.setdefault("feedback_submitted", {})
    if file_hash in submitted:
        return
    record_user_feedback(report, feedback_value, joint_title=joint_title)
    submitted[file_hash] = feedback_value


def _render_feedback_row(file_hash: str, report: UserAnalysisReport, joint_title: str) -> None:
    submitted: dict[str, str] = st.session_state.setdefault("feedback_submitted", {})
    if file_hash in submitted:
        st.markdown(
            '<div class="it-feedback-thanks">'
            "✓ Geri bildiriminiz kaydedildi, teşekkürler!"
            "</div>",
            unsafe_allow_html=True,
        )
        return

    short_key = file_hash[:12]
    with st.container(border=True):
        col_prompt, col_yes, col_no = st.columns(
            [3.2, 1.0, 1.0],
            vertical_alignment="center",
        )
        with col_prompt:
            st.markdown(
                '<p class="it-feedback-prompt">Bu tespit isabetli miydi?</p>',
                unsafe_allow_html=True,
            )
        with col_yes:
            st.button(
                "Doğru",
                key=f"fb_ok_{short_key}",
                width="stretch",
                on_click=_handle_feedback_click,
                args=(file_hash, report, "correct", joint_title),
            )
        with col_no:
            st.button(
                "Yanlış",
                key=f"fb_bad_{short_key}",
                width="stretch",
                on_click=_handle_feedback_click,
                args=(file_hash, report, "incorrect", joint_title),
            )


def analyze_combined(
    raw_bytes: bytes,
    bundle: Mapping[str, Any],
    *,
    ai_bundle: Any = None,
    region_bundle: Any = None,
) -> dict[str, Any]:
    """Run JPEG Plus + Uzman 1 + (Uzman 2 + Uzman 3 if loaded) on the exact same bytes."""
    issues = check_bundle_compatibility(bundle)
    if issues or get_vision_mode() != "real":
        raise ValueError(" ".join(issues) or "Gerçek görüntü işleme modülleri gerekli.")

    width, height = validate_uploaded_jpeg(raw_bytes)
    plus = analyze_bytes(raw_bytes)
    plus_decision = plus["decision"]
    plus_alert = bool(plus_decision.get("alert"))

    raw_threshold = bundle.get("decision_threshold")
    decision_threshold = (
        float(raw_threshold)
        if raw_threshold is not None
        else DEFAULT_DECISION_THRESHOLD
    )

    ai_result: dict[str, Any] | None = None
    region_result: dict[str, Any] | None = None

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir) / "uploaded.jpg"
        tmp_path.write_bytes(raw_bytes)
        features = extract_features(tmp_path)
        visuals = generate_visuals(tmp_path)
        original_rgb = visuals["original"]

        rf_label, rf_score = predict_with_bundle(bundle, features)
        ai_result = _run_ai_expert_safe(original_rgb, ai_bundle)
        region_result = _run_region_expert_safe(original_rgb, region_bundle)

        user_report = analyze_image_for_user(
            tmp_path,
            features,
            rf_score,
            rf_label,
            decision_threshold=decision_threshold,
            ai_result=ai_result,
            region_result=region_result,
            jpeg_plus_alert=plus_alert,
            human_only_region=True,
        )

    effective_threshold = resolve_baseline_threshold(bundle)
    baseline_label: int | None = None
    if effective_threshold is not None:
        baseline_label = int(
            predict_baseline([features[BASELINE_FEATURE]], effective_threshold)[0]
        )

    regions_to_draw = user_report.regions if user_report.is_localized else ()
    annotated_rgb = draw_suspicious_regions(original_rgb, regions_to_draw)

    ai_available = isinstance(ai_result, Mapping) and bool(ai_result.get("available"))
    ai_prob = float(ai_result["p_ai"]) if ai_available and "p_ai" in ai_result else None
    ai_threshold = (
        float(ai_result.get("ai_threshold", DEFAULT_AI_THRESHOLD))
        if ai_available
        else DEFAULT_AI_THRESHOLD
    )
    if user_report.scene_type in {"portrait", "full_body"}:
        region_prob, region_edits = _extract_region_edits(region_result)
    else:
        region_prob, region_edits = None, ()

    joint = joint_decision(
        rf_label,
        plus_decision,
        ml_prob=rf_score,
        ml_threshold=decision_threshold,
        ai_prob=ai_prob,
        ai_threshold=ai_threshold,
        region_prob=region_prob,
        region_edits=region_edits,
    )

    return {
        "width": width,
        "height": height,
        "megapixels": (width * height) / 1_000_000.0,
        "features": features,
        "visuals": visuals,
        "rf_label": rf_label,
        "rf_score": rf_score,
        "decision_threshold": decision_threshold,
        "baseline_threshold": effective_threshold,
        "baseline_label": baseline_label,
        "user_report": user_report,
        "annotated_rgb": annotated_rgb,
        "ai_result": ai_result,
        "region_result": region_result,
        "jpeg_plus": plus,
        "joint_decision": joint,
    }


def main() -> None:
    st.set_page_config(page_title="ImageTrace", page_icon="🔍", layout="centered")
    st.markdown(_PAGE_CSS, unsafe_allow_html=True)
    _render_header()

    model_path = resolve_model_path()
    bundle, load_err = get_active_model_bundle(model_path)
    if load_err or bundle is None:
        st.error(load_err or "Model dosyası bulunamadı. models/rf_model.joblib dosyasını kontrol edin.")
        return

    ai_model_path = resolve_ai_model_path()
    region_model_path = resolve_region_model_path()
    ai_bundle = get_active_ai_bundle(ai_model_path)
    region_bundle = get_active_region_bundle(region_model_path)

    choice = st.radio(
        "Görüntü kaynağı",
        ["Fotoğraf yükle", "Orijinal örnek", "Düzenlenmiş örnek"],
        horizontal=True,
        label_visibility="collapsed",
    )
    if choice == "Fotoğraf yükle":
        uploaded = st.file_uploader("Fotoğraf seçin", type=["jpg", "jpeg"], max_upload_size=MAX_FILE_SIZE_MB)
        st.caption("JPEG · En fazla 10 MB ve 20 megapiksel")
        if uploaded is None:
            st.session_state.pop("analysis", None)
            _render_disclaimer()
            return
        raw_bytes = uploaded.getvalue()
    else:
        name = "demo_original.jpg" if choice == "Orijinal örnek" else "demo_spliced.jpg"
        raw_bytes = (_APP_ROOT / "demo_samples" / name).read_bytes()

    file_hash = hashlib.sha256(raw_bytes).hexdigest()
    key = (
        file_hash,
        str(model_path),
        _safe_mtime_ns(model_path),
        str(ai_model_path),
        _safe_mtime_ns(ai_model_path),
        str(region_model_path),
        _safe_mtime_ns(region_model_path),
    )
    cached = st.session_state.get("analysis")
    if cached is None or cached[0] != key:
        st.session_state.pop("analysis", None)
        try:
            with st.spinner("Yapay zekâ, bölgesel düzenleme ve kopyalama izleri inceleniyor…"):
                result = analyze_combined(
                    raw_bytes,
                    bundle,
                    ai_bundle=ai_bundle,
                    region_bundle=region_bundle,
                )
        except (ValueError, RuntimeError, OSError, subprocess.SubprocessError, cv2.error) as exc:
            st.error(f"Analiz tamamlanamadı. {exc}")
            return
        st.session_state.analysis = (key, result)
    else:
        result = cached[1]

    title, note = result["joint_decision"]
    render_decision(title, note)

    plus = result["jpeg_plus"]
    mask = plus["heat"] > 0
    report = result["user_report"]
    has_rings = bool(report.is_localized and report.regions)

    tab_findings, tab_heat, tab_original = st.tabs(
        ["Analiz ve Bulgular", "Kopyalama Isı Haritası", "Orijinal"]
    )
    with tab_findings:
        html_str, height_px = render_interactive_magnifier(
            result["visuals"]["original"],
            result["annotated_rgb"],
            has_regions=has_rings,
        )
        st.components.v1.html(html_str, height=height_px, scrolling=False)
        if report.verdict_level == "ai":
            st.caption(
                "Görsel bütünüyle yapay zekâ üretimi olarak değerlendirildiği için yerel rötuş halkası çizilmedi."
            )
        elif has_rings:
            st.caption(
                "İşaretli halkaları düğmeden gizleyebilir ve büyüteçle kenar geçişlerini yakından inceleyebilirsiniz."
            )
        _render_report_card(report)

    with tab_heat:
        if title == "Alarm yok" and mask.any():
            st.caption("İşaretli alanlar bölge adayıdır. Son karar bu adayları alarm olarak kabul etmedi.")
        st.image(plus["heatmap_overlay"], width="stretch")
        if mask.any():
            st.caption("Renkli alanlar kaynak ve kopyayı birlikte gösterebilir. Renkler olasılık belirtmez.")
        else:
            st.caption("İşaretlenebilen bir kopyalama bölgesi bulunamadı. Orijinal görüntü gösteriliyor.")
        ok_png, png_buf = cv2.imencode(".png", mask.astype(np.uint8) * 255)
        if ok_png:
            st.download_button(
                "Bölge maskesini indir",
                png_buf.tobytes(),
                "maske.png",
                "image/png",
                on_click="ignore",
            )

    with tab_original:
        st.image(result["visuals"]["original"], width="stretch")

    with st.expander("Karar nasıl veriliyor?"):
        st.write(
            "ImageTrace tek bir göstergeden değil, aynı fotoğraf üzerinde birlikte çalışan katmanlardan karar verir: "
            "önce görselin yapay zekâ tarafından üretilip üretilmediği kontrol edilir; sentetik görünüm güçlüyse "
            "gereksiz yüz veya vücut halkası çizilmeden bu sonuç bildirilir. Ardından kopyalanıp yapıştırılmış "
            "benzer bölgeler taranır; yüz ve vücut fotoğraflarında göz, burun, dudak, cilt, bel ve arka plan gibi "
            "yerel alanlarda rötuş izi olup olmadığına bakılır ve klasik düzenleme izleriyle birlikte değerlendirilir. "
            "Analizin bir bölümü tamamlanamazsa kesin hüküm yerine inceleme istenir. Isı haritası sekmesi yalnızca "
            "kopyalama taramasının bulduğu bölge adaylarını gösterir."
        )

    _render_feedback_row(file_hash, report, title)
    _render_disclaimer()


if __name__ == "__main__":
    main()
