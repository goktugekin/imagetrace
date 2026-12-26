"""V4 Bölge için tek karar ve rapor politikası."""
from dataclasses import replace
from collections.abc import Mapping
from numbers import Real
from math import isfinite
from pathlib import Path

import numpy as np
from src.joint_decision import joint_decision, MARGIN
from src.forensic_explainer import ReportItem
from yerel import analiz

INCOMPLETE = "İnceleme gerekli"
REVIEW = "İncelenmesi Önerilir"
AI = "Yapay Zekâ Üretimi"
ALARM = "Şüpheli"
CLEAR = "Alarm yok"
ROOT = Path(__file__).resolve().parents[1]
FILES = tuple(analiz.HERE / name for name in ("yerel.pt","region.pt","splice.pt","esik.json","renk.json","renk538.pt","renk830.pt")) + tuple(
    ROOT / "motor" / name for name in ("ince.pt","hnm_base.npz","hnm_combined.npz","sinir_model.npz")
)


class Unavailable(RuntimeError):
    pass


def require_files():
    missing = [p.name for p in FILES if not p.is_file() or not p.stat().st_size]
    if missing:
        raise Unavailable("Eksik analiz dosyası bulundu. " + ", ".join(missing))


def probability(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) or not 0 <= value <= 1:
        raise Unavailable(name + " skoru geçersiz.")
    return float(value)


def validate(label, score, threshold, jpeg, ai, region):
    score = probability(score, "Klasik model")
    threshold = probability(threshold, "Klasik model eşiği")
    if isinstance(label, bool) or label not in (0, 1) or label != int(score >= threshold):
        raise Unavailable("Klasik modelin etiketi ve skoru uyuşmuyor.")
    if not isinstance(jpeg, Mapping) or jpeg.get("fallback") or type(jpeg.get("alert")) is not bool:
        raise Unavailable("JPEG kopyalama taraması tamamlanamadı.")
    if "support" in jpeg or "threshold" in jpeg or jpeg.get("filter_mode") in ("base","combined"):
        support = probability(jpeg.get("support"), "JPEG")
        limit = probability(jpeg.get("threshold"), "JPEG eşiği")
        if jpeg["alert"] != (support >= limit):
            raise Unavailable("JPEG kararı ve skoru uyuşmuyor.")
    for result, name, key in ((ai, "Yapay zekâ", "p_ai"), (region, "Yüz ve vücut", "edit_prob")):
        if not isinstance(result, Mapping) or result.get("available") is not True:
            raise Unavailable(name + " modeli çalışmadı.")
        probability(result.get(key), name)
    probability(ai.get("ai_threshold"), "Yapay zekâ eşiği")
    for name, value in (region.get("edit_types") or {}).items():
        probability(value, "Bölge")
    for name, value in region.get("top_edits") or ():
        probability(value, "Bölge")


def resolve(report, rgb, label, score, threshold, jpeg, ai, region, *, local_reader=None):
    validate(label, score, threshold, jpeg, ai, region)
    human = report.scene_type in {"portrait", "full_body"}
    edits = region.get("edit_types") or {}
    if region.get("top_edits"):
        names = tuple(str(name).strip().lower() for name, value in region["top_edits"] if value >= .30 and str(name).strip())
    else:
        names = tuple(str(name).strip().lower() for name, value in edits.items() if value >= .45 and str(name).strip())
    reg = region["edit_prob"] if human else None
    raw_r_thr = region.get("edit_threshold", 0.62)
    reg_thr = (
        max(0.62, float(raw_r_thr))
        if isinstance(raw_r_thr, Real) and not isinstance(raw_r_thr, bool) and isfinite(float(raw_r_thr)) and 0.0 < float(raw_r_thr) <= 1.0
        else 0.62
    )
    reg_review_thr = max(0.45, reg_thr - 0.16)
    base = joint_decision(label, jpeg, ml_prob=score, ml_threshold=threshold,
                          ai_prob=ai["p_ai"], ai_threshold=ai["ai_threshold"],
                          region_prob=reg, region_edits=names if human else (),
                          region_threshold=reg_thr)
    if base[0] == INCOMPLETE:
        raise Unavailable(base[1])
    # A moderate synthetic score (<0.85) should not lock the verdict to full AI generation
    # or disable local analysis when concrete copy-move or portrait region evidence fired.
    strong_region = bool(human and names and reg >= reg_thr)
    if base[0] == AI and ai["p_ai"] < .85:
        if jpeg["alert"] or strong_region:
            base = (
                ALARM,
                "Kopyalama veya bölgesel düzenleme izleri saptandı; yapay zekâ ön kontrolü de orta düzey sinyal verdi. "
                "Haritaları orijinal fotoğrafla karşılaştırmanız önerilir.",
            )
        elif not label:
            base = (
                REVIEW,
                "Yapay zekâ modeli bir sinyal verdi. Diğer taramalarda destekleyici bir bulgu çıkmadığı için inceleme önerilir.",
            )
    if base[0] == AI:
        local = {"layers": {}, "skipped": True, "error": "Yapay zekâ üretimi kararı nedeniyle ek yerel tarama yapılmadı."}
        final = base
    else:
        try:
            local = analiz.analyze(rgb) if local_reader is None else local_reader(rgb)
            if local.get("error") or len(local["peaks"]) != 4 or type(local["splice_support"]) is not bool:
                raise ValueError()
            for peak in local["peaks"]:
                probability(peak, "Yerel analiz")
            for key, mask in local["layers"].items():
                if key not in range(4) or mask.shape != rgb.shape[:2] or mask.dtype != np.bool_ or not mask.any():
                    raise ValueError()
        except Exception as exc:
            raise Unavailable("Ek bölge taraması tamamlanamadı.") from exc
        # Sınırdaki tek kopyalama sinyali diğer uzmanlardan destek almıyorsa dur.
        raw_p_classic = ai.get("p_classic")
        p_classic = (
            float(raw_p_classic)
            if isinstance(raw_p_classic, Real) and not isinstance(raw_p_classic, bool) and isfinite(float(raw_p_classic)) and 0.0 <= float(raw_p_classic) <= 1.0
            else None
        )
        raw_c_thr = ai.get("classic_threshold", 0.80)
        classic_thr = (
            float(raw_c_thr)
            if isinstance(raw_c_thr, Real) and not isinstance(raw_c_thr, bool) and isfinite(float(raw_c_thr)) and 0.0 < float(raw_c_thr) <= 1.0
            else 0.80
        )
        deep_classic_support = p_classic is not None and p_classic >= max(0.75, classic_thr - 0.10)
        deep_classic_ok = p_classic is not None and p_classic >= classic_thr
        deep_classic_very_high = p_classic is not None and p_classic >= min(0.94, classic_thr + 0.03)

        near = "support" in jpeg and abs(jpeg["support"] - jpeg["threshold"]) <= MARGIN + 1e-12
        if jpeg["alert"] and near and not label and not (human and names and reg >= reg_thr) and not deep_classic_support:
            base = (REVIEW, "Kopyalama skoru eşiğe yakın. Klasik model ve yüz taraması bu adayı doğrulamadı.")
        # Keep the original evidence intact. Only reconsider isolated RF alarms.
        if (base[0] == ALARM and label and score < .85 and not jpeg["alert"]
                and not strong_region and not local["layers"] and not deep_classic_support):
            final = (REVIEW, "Klasik model düzenleme izi bildirdi. Kopyalama ve bölge taramaları bu bulguyu desteklemedi. Fotoğrafı incelemenizi öneririz.")
        elif base[0] == ALARM and label and deep_classic_support and not jpeg["alert"] and not strong_region:
            final = (ALARM, "Klasik adli analiz ve derin görsel model birlikte düzenleme izi tespit etti.")
        else:
            final = analiz.combine(base, local, score, threshold)
            if final[0] in (CLEAR, REVIEW) and (
                (deep_classic_ok and (local["layers"] or score >= max(0.45, threshold - 0.31) or deep_classic_very_high))
                or (deep_classic_support and (local["layers"] or score >= threshold - 0.08))
            ):
                final = (ALARM, "Derin görsel analiz ve diğer kontroller birlikte belirgin düzenleme izi tespit etti.")
            elif final[0] == CLEAR and deep_classic_ok:
                final = (REVIEW, "Derin görsel analiz olası bir düzenleme izi bildirdi. Fotoğrafı orijinaliyle karşılaştırmanız önerilir.")
    title, summary = final
    levels = {AI: "ai", CLEAR: "low", ALARM: "high", REVIEW: "medium"}
    rings = bool(human and names and reg >= reg_review_thr and title in (ALARM, REVIEW) and report.is_localized and report.regions)
    findings = []
    if local["layers"]:
        findings.append(ReportItem("Düzenleme izleri", "warning", "İşaretli alanlar bölge adayıdır. Maskeleri Isı haritası sekmesinden inceleyebilirsiniz."))
    if jpeg["alert"]:
        findings.append(ReportItem("Kopyalama", "warning", "Kopyalama sekmesinde eşleşen alanları karşılaştırabilirsiniz."))
    if rings:
        findings.append(ReportItem("Bölge taraması", "warning", "Halkalar olası rötuş alanlarını gösterir."))
    if not human and title != AI:
        findings.append(ReportItem("Sahne", "info", "Bu sahnede yüz ve vücut skorları karara katılmadı."))
    kind = {AI:"ai_generated", CLEAR:"clean", ALARM:"suspicious", REVIEW:"review"}[title]
    report = replace(report, verdict_title=title, verdict_summary=summary, verdict_level=levels[title],
                     diagnosis_kind=kind, findings=tuple(findings), is_localized=rings,
                     regions=report.regions if rings else ())
    return base, final, local, report





