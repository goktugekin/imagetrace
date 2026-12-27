"""ImageTrace V4 sade kullanıcı arayüzü.

Arka planda 4 aşamalı JPEG güvenlik kalkanı, mtime_ns anahtarlı model önbelleği
(Uzman 1 klasik, Uzman 2 yapay zekâ üretimi, Uzman 3 yerel bölge analizi ve
JPEG Plus kopyalama taraması), şema/mod uyumluluk kontrolü ve birebir çıkarım
paritesi korunur. Son kullanıcıya sıfır teknik jargonla renk kodlu karar kartı,
büyüteçli ana inceleme sekmesi ve teşhise özgü Türkçe rapor sunulur.
"""

from __future__ import annotations

from yerel import arayuz, harita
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
from src import decision_pipeline as policy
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


def analyze_uploaded_bytes(
    raw_bytes: bytes,
    bundle: Mapping[str, Any] | None = None,
    *,
    baseline_threshold: float | None = None,
    ai_result: Mapping[str, Any] | None = None,
    region_result: Mapping[str, Any] | None = None,
    jpeg_plus_alert: bool = False,
) -> dict[str, Any]:
    """Eski giriş de tüm modellerle aynı karar akışını kullanır."""
    if ai_result is not None or region_result is not None or jpeg_plus_alert:
        raise ValueError("Kısmi uzman çıktıları ortak karar için kullanılamaz.")
    result = analyze_combined(raw_bytes, bundle, ai_bundle=get_active_ai_bundle(resolve_ai_model_path()),
                              region_bundle=get_active_region_bundle(resolve_region_model_path()))
    if baseline_threshold is not None and result["complete"]:
        result["baseline_threshold"] = baseline_threshold
        result["baseline_label"] = int(predict_baseline([result["features"][BASELINE_FEATURE]], baseline_threshold)[0])
    return result


def render_decision(title: str, note: str) -> None:
    tone = {"Alarm yok":"clear","Şüpheli":"alert","Yapay Zekâ Üretimi":"ai"}.get(title,"review")
    mark = {"clear":"M5 12l4 4L19 6","alert":"M12 6v7m0 4v.1","ai":"M12 5l2 5 5 2-5 2-2 5-2-5-5-2 5-2z","review":"M12 11v6m0-10v.1"}[tone]
    st.markdown(
        f'<div role="status" class="decision {tone}"><div class="kicker"><svg aria-hidden="true" viewBox="0 0 24 24" width="21" height="21" fill="none" stroke="currentColor" stroke-linecap="round" stroke-width="2"><circle cx="12" cy="12" r="10"/><path d="{mark}"/></svg>MODEL KARARI</div>'
        f'<h2>{html.escape(str(title))}</h2><p>{html.escape(str(note))}</p></div>',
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
            '<div class="it-finding-row">'
            '<div class="it-finding-body">'
            f'<div class="it-finding-title">{html.escape(item_title, quote=True)}</div>'
            f'<p class="it-finding-summary">{html.escape(item_summary, quote=True)}</p>'
            "</div>"
            "</div>"
        )

    findings_html = "".join(rows)
    if not findings_html:
        findings_html = (
            '<div class="it-finding-row">'
            ''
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
        "Analiz bu bilgisayarda yapılır. Sonuçlar tek başına adli kanıt sayılmaz."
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
        "explainer_risk_percent": max(0, min(100, int(report.risk_percent))),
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


def analyze_combined(raw_bytes, bundle, *, ai_bundle=None, region_bundle=None, progress=None):
    """Ortak giriş. Geçersiz dosyalar reddedilir, yarım analiz sınıflandırılmaz."""
    validate_uploaded_jpeg(raw_bytes)
    try:
        for name, model in (("Klasik", bundle), ("Yapay zekâ", ai_bundle), ("Yüz ve vücut", region_bundle)):
            if model is None:
                raise policy.Unavailable(name + " modeli yüklenemedi.")
        policy.require_files()
        return _analyze_complete(raw_bytes, bundle, ai_bundle=ai_bundle, region_bundle=region_bundle, progress=progress)
    except policy.Unavailable as exc:
        reason = str(exc)
    except Exception as exc:
        import logging
        logging.getLogger(__name__).exception("Analiz tamamlanamadı")
        reason = f"Analiz tamamlanamadı ({type(exc).__name__})."
    return {"joint_decision": (policy.INCOMPLETE, reason), "complete": False, "user_report": None}


def _analyze_complete(
    raw_bytes: bytes,
    bundle: Mapping[str, Any],
    *,
    ai_bundle: Any = None,
    region_bundle: Any = None,
    progress=None,
) -> dict[str, Any]:
    """Run JPEG Plus + Uzman 1 + (Uzman 2 + Uzman 3 if loaded) on the exact same bytes."""
    issues = check_bundle_compatibility(bundle)
    if issues or get_vision_mode() != "real":
        raise ValueError(" ".join(issues) or "Gerçek görüntü işleme modülleri gerekli.")

    width, height = validate_uploaded_jpeg(raw_bytes)
    try:
        if progress is not None:
            progress("copy")
        plus = analyze_bytes(raw_bytes)
        plus_decision = plus["decision"]
    except Exception as exc:
        raise policy.Unavailable("JPEG kopyalama taraması çalışmadı.") from exc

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
        if progress is not None:
            progress("features")
        features = extract_features(tmp_path)
        visuals = generate_visuals(tmp_path)
        original_rgb = visuals["original"]

        if progress is not None:
            progress("experts")
        rf_label, rf_score = predict_with_bundle(bundle, features)
        ai_result = _run_ai_expert_safe(original_rgb, ai_bundle)
        region_result = _run_region_expert_safe(original_rgb, region_bundle)

        policy.validate(rf_label, rf_score, decision_threshold, plus_decision, ai_result, region_result)
        plus_alert = plus_decision["alert"]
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

    if progress is not None:
        progress("local")
    base_joint, joint, local, user_report = policy.resolve(
        user_report, original_rgb, rf_label, rf_score, decision_threshold, plus_decision, ai_result, region_result
    )
    if progress is not None:
        progress("report")
    if local.get("layers"):
        local["display_layers"],local["heat"]=harita.render_layers(cv2.cvtColor(original_rgb,cv2.COLOR_RGB2BGR),local)
    annotated_rgb = draw_suspicious_regions(original_rgb, user_report.regions)

    return {
        "complete": True,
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
        "joint_decision": joint, "base_joint":base_joint, "local":local,
    }


def main() -> None:
    import site_ui
    st.set_page_config(page_title="ImageTrace · Fotoğraf analizi", layout="wide")
    if not st.session_state.get('source'):
        import landing
        landing.display()
        return
    site_ui.header()
    from scan_ui import Scan
    raw_bytes, set_title = site_ui.source_picker()
    scan = None
    file_hash = hashlib.sha256(raw_bytes).hexdigest()
    try:
        validate_uploaded_jpeg(raw_bytes)
        if not st.session_state.get("analysis") or st.session_state.analysis[0][0] != file_hash:
            set_title("Fotoğraf inceleniyor")
            scan = Scan(raw_bytes)
        model_path = resolve_model_path()
        bundle, load_err = get_active_model_bundle(model_path)
        if load_err or bundle is None:
            st.session_state.pop("analysis", None)
            render_decision(policy.INCOMPLETE, "Klasik model yüklenemedi.")

            return

        ai_model_path = resolve_ai_model_path()
        region_model_path = resolve_region_model_path()
        ai_bundle = get_active_ai_bundle(ai_model_path)
        region_bundle = get_active_region_bundle(region_model_path)


        key = (
            file_hash,
            tuple(_safe_mtime_ns(p) for p in policy.FILES),
            ai_bundle is not None, region_bundle is not None,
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
            if scan is None:
                set_title("Fotoğraf inceleniyor")
                scan = Scan(raw_bytes)
            result = analyze_combined(
                raw_bytes, bundle, ai_bundle=ai_bundle, region_bundle=region_bundle,
                progress=scan.update,
            )
            if not result["complete"]:
                render_decision(*result["joint_decision"])
                return
            st.session_state.analysis = (key, result)
        else:
            result = cached[1]

    except (ValueError, RuntimeError, OSError, subprocess.SubprocessError, cv2.error) as exc:
        st.error(f"Analiz tamamlanamadı. {exc}")
        return
    finally:
        if scan is not None:
            scan.clear()
        set_title("Analiz sonucu")

    title, note = result["joint_decision"]
    plus = result["jpeg_plus"]
    mask = plus["heat"] > 0
    report = result["user_report"]
    has_rings = bool(report.is_localized and report.regions)

    summary, viewer = st.columns([1,1.92],gap="medium")
    with summary, st.container(key="verdict"):
        render_decision(title, note)
        if st.session_state.source == 'upload':
            import alarm_trace
            alarm_trace.display(result, file_hash, fresh=scan is not None)
        height,width=result["visuals"]["original"].shape[:2]
        if title == policy.ALARM and not result["local"].get("layers") and not has_rings and not mask.any():
            st.caption("Model fotoğraf genelinde bir iz bildirdi. Düzenlemenin yeri belirlenemedi.")
        site_ui.file_info(width,height,len(raw_bytes),converted_from=st.session_state.get("converted_from"))
        import forensic_lab
        if st.session_state.get("converted_from"):
            st.caption(
                f":material/transform: {st.session_state.converted_from} dosyası analiz için yüksek kaliteli JPEG (Q=95) biçimine çevrildi; "
                "dosya başlığı ve DQT özgün kayda ait değildir."
            )
        else:
            forensic_lab.render_provenance_badge(raw_bytes)
        if plus["decision"].get("scaled_for_speed"):
            st.caption(":material/speed: Yüksek çözünürlüklü fotoğrafta kopyalama taraması hız için 1600 px ölçekle yürütüldü.")
        pdf_slot=st.empty()
        st.download_button("Metin özetini indir", f"ImageTrace\n{width} × {height} piksel\nSHA-256 {file_hash}\n\n{title}\n{note}\n\nSonuç tek başına adli kanıt sayılmaz.".encode("utf-8-sig"), "ImageTrace.txt", "text/plain",on_click="ignore",icon=":material/download:",width="stretch")

        with st.expander("Ayrıntılı bulgular"):
            st.caption("Aşağıdaki değerler ayrı taramalara aittir. Genel kararın doğruluk yüzdesini göstermez.")
            st.write(f"Klasik model · {result['rf_score']:.3f} / eşik {result['decision_threshold']:.3f}")
            st.write(f"Yapay zekâ · {result['ai_result']['p_ai']:.3f} / eşik {result['ai_result']['ai_threshold']:.3f}")
            st.write("Kopyalama · " + ("Alarm" if plus["decision"]["alert"] else "Alarm yok"))
            if report.scene_type in {"portrait","full_body"}:
                st.write(f"Yüz ve vücut · {result['region_result']['edit_prob']:.3f}")
            st.write("Yerel tarama · " + ("Atlandı" if result["local"].get("skipped") else str(len(result["local"]["layers"]))+" işlem türü işaretlendi"))
            _render_report_card(report)
    with viewer, st.container(key="viewer"):
        tab_findings, tab_local, tab_heat, tab_original, tab_provenance, tab_robust = st.tabs(
            ["Bulgular", "Isı haritası", "Kopyalama", "Orijinal", "Sinyal ve köken", "Dayanıklılık testi"], default="Isı haritası" if title=="Şüpheli" and result["local"].get("display_layers",result["local"].get("layers")) and not has_rings and not mask.any() else "Bulgular"
        )
        with tab_findings:
            html_str, _ = render_interactive_magnifier(
                result["visuals"]["original"],
                result["annotated_rgb"],
                has_regions=has_rings,
            )
            site_ui.magnifier(html_str)
            if report.verdict_level == "ai":
                st.caption(
                    "Görsel bütünüyle yapay zekâ üretimi olarak değerlendirildiği için yerel rötuş halkası çizilmedi."
                )
            elif has_rings:
                st.caption(
                    "İşaretli halkaları düğmeden gizleyebilir ve büyüteçle kenar geçişlerini yakından inceleyebilirsiniz."
                )

        with tab_local:
            report_view = arayuz.show(result)
        from pdf_report import make_pdf
        from functools import partial
        pdf_slot.download_button("PDF raporunu indir", partial(make_pdf,result,report_view,file_hash,raw_bytes=raw_bytes),
            "ImageTrace-"+file_hash[:10]+".pdf", "application/pdf", on_click="ignore",
            icon=":material/picture_as_pdf:",width="stretch",type="primary",
            help="Orijinal fotoğraf ve seçilen harita tam kadraj olarak rapora eklenir.")

        with tab_heat:
            if title == "Alarm yok" and mask.any():
                st.caption("İşaretli alanlar bölge adayıdır. Son karar bu adayları alarm olarak kabul etmedi.")
            st.image(plus["heatmap_overlay"], width="stretch")
            if mask.any():
                st.caption("Renkli alanlar kaynak ve kopyayı birlikte gösterebilir. Renkler olasılık belirtmez.")
            else:
                st.caption("İşaretlenebilen bir kopyalama bölgesi bulunamadı. Orijinal görüntü gösteriliyor.")
            ok_png, png_buf = cv2.imencode(".png", mask.astype(np.uint8) * 255)
            if ok_png and mask.any():
                st.download_button(
                    "Bölge maskesini indir",
                    png_buf.tobytes(),
                    "maske.png",
                    "image/png",
                    on_click="ignore",
                )

        with tab_original:
            st.image(result["visuals"]["original"], width="stretch")

        with tab_provenance:
            forensic_lab.render_provenance_tab(raw_bytes, result, file_hash)

        with tab_robust:
            forensic_lab.render_robustness_tab(
                raw_bytes, result, file_hash, bundle, ai_bundle, region_bundle
            )

    with st.expander("Karar nasıl veriliyor?"):
        st.write("Model, yapay zekâ üretimi, kopyalama ve bölgesel düzenleme izlerini birlikte değerlendirir. Tek başına kalan orta düzey bir sinyal için ek inceleme önerebilir.")
        st.write("Karar fotoğrafın tamamı için geçerlidir. Bölge adayları olası yerel düzenlemeleri, teknik izler sıkıştırma ve gürültü farklarını gösterir. İşaretler tek başına manipülasyon kanıtı sayılmaz.")

    _render_feedback_row(file_hash, report, title)
    _render_disclaimer()
    import xai_assistant
    _src_name = st.session_state.get("photo_name") if st.session_state.get("source") == "upload" else st.session_state.get("source")
    xai_assistant.render_floating_assistant(
        xai_assistant.build_result_context(
            result,
            file_hash,
            filename=str(_src_name) if _src_name else None,
            converted_from=st.session_state.get("converted_from"),
        )
    )


if __name__ == "__main__":
    main()






