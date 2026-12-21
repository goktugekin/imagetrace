"""ImageTrace Streamlit arayüzü (Faz 4 — v1).

Yüklenen JPEG görüntülerde 4 aşamalı güvenlik kalkanı (boş dosya, <=10 MB,
JPEG SOI başlığı, <=20 MP başlık çözünürlüğü), @st.cache_resource ile mtime_ns
anahtarlı model paketi yükleme, kalibrasyon uyarılı karar kartı ve kapalı
"Teknik Detaylar" kutusunda Baseline vs Random Forest V2 kıyası sunar.
"""

from __future__ import annotations

import io
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping

import pandas as pd
from PIL import Image
import streamlit as st

from src.baseline_ip import (
    BASELINE_FEATURE,
    DEFAULT_BASELINE_REPORT_PATH,
    load_baseline_threshold,
    predict_baseline,
)
from src.train_rf import (
    DEFAULT_MODEL_PATH,
    augment_v2_features_dict,
    load_model_bundle,
    predict_with_bundle,
)
from src.vision_bridge import (
    FEATURE_GROUPS,
    FEATURE_NAMES,
    FEATURE_SCHEMA_VERSION,
    extract_features,
    generate_visuals,
    get_vision_mode,
    is_demo_mode,
)

MAX_FILE_SIZE_MB = 10
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024
MAX_MEGAPIXELS = 20
MAX_PIXELS = MAX_MEGAPIXELS * 1_000_000
_JPEG_SOI = b"\xff\xd8\xff"
MODEL_ENV_VAR = "IMAGETRACE_MODEL_PATH"


def resolve_model_path() -> Path:
    """Resolve active model path from env var override or default path."""
    override = os.environ.get(MODEL_ENV_VAR, "").strip()
    return Path(override) if override else DEFAULT_MODEL_PATH


def format_decision_label(label: int) -> str:
    """Map binary class label to calm, non-absolute Turkish UI wording."""
    if int(label) == 1:
        return "Manipülasyon şüphesi"
    return "Manipülasyon şüphesi düşük"


def validate_uploaded_jpeg(raw_bytes: bytes) -> tuple[int, int]:
    """Validate JPEG header, byte size, and pixel count (<=20 MP) before full decode."""
    if not raw_bytes:
        raise ValueError("Yüklenen dosya boş. Lütfen geçerli bir JPEG dosyası seçin.")

    if len(raw_bytes) > MAX_FILE_SIZE_BYTES:
        size_mb = len(raw_bytes) / (1024 * 1024)
        raise ValueError(
            f"Dosya boyutu limiti aşıldı ({size_mb:.2f} MB). "
            f"Maksimum izin verilen boyut {MAX_FILE_SIZE_MB} MB'dir."
        )

    if not raw_bytes.startswith(_JPEG_SOI):
        raise ValueError(
            "Dosya geçerli bir JPEG başlığına sahip değil "
            "(uzantısı .jpg olsa da içerik JPEG değil)."
        )

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            width, height = img.size
    except Image.DecompressionBombError as exc:
        raise ValueError(
            f"Görüntü çözünürlüğü güvenlik sınırını aşıyor (maksimum {MAX_MEGAPIXELS} MP)."
        ) from exc
    except (OSError, ValueError) as exc:
        raise ValueError("JPEG başlığı okunamadı; dosya bozuk veya eksik olabilir.") from exc

    if width <= 0 or height <= 0:
        raise ValueError("Görüntü boyutları geçersiz görünüyor.")

    total_pixels = int(width) * int(height)
    if total_pixels > MAX_PIXELS:
        mp = total_pixels / 1_000_000.0
        raise ValueError(
            f"Görüntü çözünürlüğü limiti aşıldı ({width}×{height} = {mp:.1f} MP). "
            f"Maksimum izin verilen çözünürlük {MAX_MEGAPIXELS} MP'dir."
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
    """Cache loaded model bundle in memory, auto-refreshing when file mtime changes."""
    _ = mtime_ns  # Included purely as cache-invalidation key.
    return load_model_bundle(model_path_str)


def get_active_model_bundle(
    model_path: Path,
) -> tuple[dict[str, Any] | None, str | None]:
    """Return ``(bundle, error_message)`` for the configured model bundle path."""
    if not model_path.is_file():
        return None, None
    try:
        mtime_ns = model_path.stat().st_mtime_ns
        return _load_cached_bundle(str(model_path), mtime_ns), None
    except Exception as exc:
        return None, f"Model paketi yüklenemedi ({model_path}): {exc}"


def analyze_uploaded_bytes(
    raw_bytes: bytes,
    bundle: Mapping[str, Any] | None = None,
    *,
    baseline_threshold: float | None = None,
) -> dict[str, Any]:
    """Validate, extract V2 features/visuals, and run RF + Baseline inference."""
    width, height = validate_uploaded_jpeg(raw_bytes)

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir) / "uploaded.jpg"
        tmp_path.write_bytes(raw_bytes)
        features = extract_features(tmp_path)
        visuals = generate_visuals(tmp_path)

    rf_label: int | None = None
    rf_score: float | None = None
    if bundle is not None and not check_bundle_compatibility(bundle):
        rf_label, rf_score = predict_with_bundle(bundle, features)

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

    return {
        "width": width,
        "height": height,
        "megapixels": (width * height) / 1_000_000.0,
        "features": features,
        "visuals": visuals,
        "rf_label": rf_label,
        "rf_score": rf_score,
        "baseline_threshold": effective_threshold,
        "baseline_label": baseline_label,
    }


def _render_decision_card(result: Mapping[str, Any]) -> None:
    rf_label = result["rf_label"]
    rf_score = result["rf_score"]
    width = result["width"]
    height = result["height"]
    megapixels = result["megapixels"]

    if rf_label is None or rf_score is None:
        st.metric("Görüntü boyutu", f"{width} × {height} px", f"{megapixels:.2f} MP")
        return

    col_status, col_score, col_size = st.columns([2.2, 1.2, 1.2])
    with col_status:
        verdict = format_decision_label(rf_label)
        if rf_label == 1:
            st.warning(f"**Sonuç:** {verdict}")
        else:
            st.success(f"**Sonuç:** {verdict}")
    with col_score:
        st.metric("Model skoru", f"{rf_score:.2f} / 1.00")
    with col_size:
        st.metric("Görüntü boyutu", f"{width} × {height} px", f"{megapixels:.2f} MP")

    st.caption(
        "Model skoru, Random Forest ağaçlarının manipülasyon yönündeki oy oranıdır "
        "(0.00–1.00); kalibre edilmiş kesin olasılık veya adli kanıt değildir. "
        "Isı haritası ve ELA panelleriyle birlikte değerlendirilmelidir."
    )


def _render_technical_details(
    result: Mapping[str, Any],
    bundle: Mapping[str, Any] | None,
) -> None:
    features: Mapping[str, float] = result["features"]
    rf_label = result["rf_label"]
    rf_score = result["rf_score"]
    baseline_threshold = result["baseline_threshold"]
    baseline_label = result["baseline_label"]

    with st.expander(
        "Teknik Detaylar — Model Karşılaştırması ve 21 Özellik (V2)",
        expanded=False,
    ):
        comparison_rows: list[dict[str, str]] = []
        if baseline_threshold is not None and baseline_label is not None:
            ela_val = features[BASELINE_FEATURE]
            comparison_rows.append(
                {
                    "Yöntem": f"Baseline ({BASELINE_FEATURE} > T)",
                    "Karar": format_decision_label(baseline_label),
                    "Skor / Kural": f"{ela_val:.3f} > {baseline_threshold:.3f}",
                }
            )
        if rf_label is not None and rf_score is not None:
            model_name = str(bundle.get("model_name", "Random Forest V2 (21)")) if bundle else "Random Forest V2 (21)"
            rf_thresh = float(bundle.get("decision_threshold", 0.5)) if bundle else 0.5
            comparison_rows.append(
                {
                    "Yöntem": model_name,
                    "Karar": format_decision_label(rf_label),
                    "Skor / Kural": f"Model skoru: {rf_score:.4f} (Eşik: {rf_thresh:.2f})",
                }
            )

        if comparison_rows:
            st.markdown("**Yöntem Karşılaştırması**")
            st.dataframe(
                pd.DataFrame(comparison_rows),
                width="stretch",
                hide_index=True,
            )
            if baseline_label is not None and rf_label is not None:
                if baseline_label == rf_label:
                    st.info("Baseline eşik kuralı ve Random Forest V2 bu görüntüde **aynı** kararı verdi.")
                else:
                    st.warning("Baseline eşik kuralı ve Random Forest V2 bu görüntüde **farklı** karar verdi; görsel panelleri dikkatle inceleyin.")

        importances = bundle.get("feature_importances") if bundle is not None else None
        if isinstance(importances, list) and importances:
            display_features: Mapping[str, float] = (
                augment_v2_features_dict(features)
                if bundle.get("uses_derived_features", False)
                else features
            )
            top_rows = []
            for item in importances[:5]:
                feat_name = str(item["feature"])
                top_rows.append(
                    {
                        "Sıra": int(item["rank"]),
                        "Özellik": feat_name,
                        "Grup": str(item.get("group", FEATURE_GROUPS.get(feat_name, "Diğer"))),
                        "Model Ağırlığı (%)": round(float(item["importance"]) * 100.0, 2),
                        "Bu Fotoğraftaki Değer": round(float(display_features.get(feat_name, 0.0)), 6),
                    }
                )
            st.markdown("**Modelin En Çok Güvendiği İlk 5 Özellik**")
            st.dataframe(
                pd.DataFrame(top_rows),
                width="stretch",
                hide_index=True,
            )

        st.markdown("**Tüm 21 Sayısal Özellik (V2)**")
        feature_df = pd.DataFrame(
            {
                "Grup": [FEATURE_GROUPS[name] for name in FEATURE_NAMES],
                "Özellik": list(FEATURE_NAMES),
                "Değer": [round(features[name], 6) for name in FEATURE_NAMES],
            }
        )
        st.dataframe(feature_df, width="stretch", hide_index=True)

        if bundle is not None:
            cv_sum = bundle.get("cv_summary", {})
            sha_raw = bundle.get("manifest_sha256")
            sha_prefix = str(sha_raw)[:12] if sha_raw else "—"
            cv_f1 = cv_sum.get("mean_cv_f1")
            cv_text = f"{float(cv_f1):.4f}" if cv_f1 is not None else "—"
            st.caption(
                f"Model künyesi: `{bundle.get('model_name', '—')}` | "
                f"Şema: `v{bundle.get('feature_schema_version', '—')}` | "
                f"Mod: `{bundle.get('vision_mode', '—')}` | "
                f"Eğitim satırı: `{bundle.get('train_row_count', '—')}` | "
                f"Eğitim CV F1: `{cv_text}` | "
                f"Manifest SHA-256: `{sha_prefix}`"
            )


def main() -> None:
    st.set_page_config(page_title="ImageTrace", layout="wide")
    st.title("ImageTrace — Dijital Görüntü Manipülasyonu İnceleme")
    st.write(
        "Yüklenen JPEG görüntülerdeki sıkıştırma, gürültü, yapısal ve anahtar nokta "
        "(ORB/SIFT) izlerini inceleyen açıklanabilir manipülasyon analiz aracı."
    )

    if is_demo_mode():
        st.warning(
            "Demo modu aktif: Göktuğ'un görüntü işleme modülleri "
            "(`src/features.py`, `src/heatmap.py`) henüz eklenmediği için "
            "geçici demo çıktıları gösteriliyor."
        )
    else:
        st.success(
            "Gerçek görüntü işleme hattı aktif "
            "(V2 — ELA, gürültü, yapısal + ORB/SIFT)."
        )

    model_path = resolve_model_path()
    bundle, load_err = get_active_model_bundle(model_path)
    active_bundle: Mapping[str, Any] | None = None

    if load_err is not None:
        st.error(load_err)
    elif bundle is None:
        st.info(
            f"Eğitilmiş Random Forest modeli henüz bulunamadı (`{model_path}`). "
            "Modeli eğitmek için repo kökünden `python -m src.train_rf` komutunu çalıştırın."
        )
    else:
        compat_warnings = check_bundle_compatibility(bundle)
        if compat_warnings:
            st.warning(
                "Yüklenen model paketi aktif ayarlarla uyumlu olmadığı için tahmin "
                "devre dışı bırakıldı:\n- " + "\n- ".join(compat_warnings)
            )
        else:
            active_bundle = bundle

    uploaded_file = st.file_uploader(
        f"Analiz edilecek JPEG fotoğrafı yükleyin (≤ {MAX_FILE_SIZE_MB} MB, ≤ {MAX_MEGAPIXELS} MP)",
        type=["jpg", "jpeg"],
    )

    if uploaded_file is None:
        return

    try:
        result = analyze_uploaded_bytes(uploaded_file.getvalue(), active_bundle)
    except ValueError as exc:
        st.error(f"Görüntü işlenemedi: {exc}")
        return

    _render_decision_card(result)

    visuals = result["visuals"]
    col_orig, col_ela, col_heat = st.columns(3)
    with col_orig:
        st.subheader("Orijinal Görüntü")
        st.image(visuals["original"], width="stretch")
    with col_ela:
        st.subheader("ELA Analizi")
        st.image(visuals["ela"], width="stretch")
    with col_heat:
        st.subheader("Şüpheli Bölgeler")
        st.image(visuals["heatmap_overlay"], width="stretch")

    st.caption("Isı haritası, sıkıştırma ve gürültü analizinde öne çıkan bölgeleri gösterir.")

    _render_technical_details(result, active_bundle)


if __name__ == "__main__":
    main()
