"""ImageTrace V4 çoklu uzman karar birleştirme modülü.

2 argümanlı eski çağrılarla (``joint_decision(ml_label, decision)``) %100
geriye dönük uyumludur. Uzman olasılıkları veya bölge bulguları verildiğinde
Yapay Zekâ Üretimi, JPEG Plus kopyalama eşleşmesi, yerel bölge düzenlemesi ve
klasik düzenleme izlerini sade Türkçe açıklamayla tek kararda birleştirir.
"""

from __future__ import annotations

import math
from typing import Sequence

MARGIN = 0.02

_REGION_TURKISH: dict[str, str] = {
    "eyes": "göz",
    "nose": "burun",
    "lips": "dudak",
    "skin": "cilt",
    "waist": "bel",
    "background": "arka plan",
    "göz": "göz",
    "göz çevresi": "göz",
    "burun": "burun",
    "burun bölgesi": "burun",
    "dudak": "dudak",
    "dudak bölgesi": "dudak",
    "cilt": "cilt",
    "cilt dokusu": "cilt",
    "bel": "bel",
    "bel çevresi": "bel",
    "arka plan": "arka plan",
}


def _finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _clamp_prob(value: float | None) -> float | None:
    if value is None or not _finite_number(value):
        return None
    return max(0.0, min(1.0, float(value)))


def _clamp_threshold(value: float, default: float) -> float:
    if not _finite_number(value):
        return default
    return max(0.0, min(1.0, float(value)))


def _normalize_region_names(region_edits: Sequence[str] | tuple[str, ...]) -> list[str]:
    names: list[str] = []
    seen: set[str] = set()
    for raw in region_edits or ():
        key = str(raw or "").strip().lower()
        if not key:
            continue
        mapped = _REGION_TURKISH.get(key)
        if mapped is None:
            continue
        if mapped not in seen:
            seen.add(mapped)
            names.append(mapped)
    return names


def _join_turkish_list(items: list[str]) -> str:
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} ve {items[1]}"
    return ", ".join(items[:-1]) + f" ve {items[-1]}"


def _pct(prob: float) -> str:
    return f"%{int(round(prob * 100.0))}"


def joint_decision(
    ml_label: int | None,
    decision: dict,
    *,
    ml_prob: float | None = None,
    ml_threshold: float = 0.40,
    ai_prob: float | None = None,
    ai_threshold: float = 0.60,
    region_prob: float | None = None,
    region_edits: tuple[str, ...] = (),
    region_threshold: float = 0.62,
) -> tuple[str, str]:
    """JPEG Plus ve uzman çıktılarını tek bir Türkçe karar ve açıklamaya çevir."""
    plus = decision.get("alert")
    if decision.get("fallback") or plus is None or ml_label not in (0, 1):
        return "İnceleme gerekli", "Analizin bir bölümü tamamlanamadı."

    score, threshold = decision.get("support"), decision.get("threshold")
    has_score_pair = score is not None or threshold is not None
    if has_score_pair:
        if not all(_finite_number(v) for v in (score, threshold)):
            return "İnceleme gerekli", "Bölge skoru veya karar eşiği eksik."

    in_margin = bool(
        has_score_pair and (float(threshold) - MARGIN <= float(score) <= float(threshold) + MARGIN)
    )

    multi_expert = (
        ml_prob is not None
        or ai_prob is not None
        or region_prob is not None
        or bool(region_edits)
    )

    # 2 argümanlı eski çağrı yolu: mevcut test sözleşmesini birebir koru.
    if not multi_expert:
        if in_margin and bool(ml_label) != bool(plus):
            if ml_label:
                return (
                    "Şüpheli",
                    "Bölge skoru eşik yakınında. Düzenleme modeli şüphe bildirdi. Kopyalama konumu doğrulanamadı.",
                )
            return (
                "Alarm yok",
                "Bölge skoru eşik yakınında kaldı ve düzenleme modeli bulguyu desteklemedi.",
            )
        if plus:
            return (
                "Şüpheli",
                "Kopyalama analizi eşleşme buldu. İşaretli alanları orijinalle karşılaştırın.",
            )
        return (
            "Alarm yok",
            "Kopyalama için yeterli destek bulunamadı. Bu sonuç özgünlük garantisi vermez.",
        )

    ml_p = _clamp_prob(ml_prob)
    ml_thr = _clamp_threshold(ml_threshold, 0.40)
    ai_p = _clamp_prob(ai_prob)
    ai_thr = _clamp_threshold(ai_threshold, 0.60)
    reg_p = _clamp_prob(region_prob)
    region_names = _normalize_region_names(region_edits)
    region_text = _join_turkish_list(region_names)

    strong_classic_cut = max(ml_thr + 0.14, 0.58)
    ai_borderline_cut = max(0.38, ai_thr - 0.18)
    reg_strong_cut = _clamp_threshold(region_threshold, 0.62)
    reg_review_cut = max(0.45, reg_strong_cut - 0.16)

    # 1. Tam Yapay Zekâ Üretimi baskın karar
    if ai_p is not None and ai_p >= ai_thr:
        if ai_p >= 0.85:
            lead = f"Görselin büyük olasılıkla ({_pct(ai_p)}) yapay zekâ ile üretildiği değerlendirildi."
        else:
            lead = f"Görselde belirgin yapay zekâ üretim izleri görüldü ({_pct(ai_p)})."
        tail = (
            " Kopyalama taraması da tekrarlanan doku örüntüsü bildirdi; yerel rötuş halkaları bu nedenle gösterilmedi."
            if plus
            else " Bu nedenle yüz veya vücut üzerinde yerel rötuş halkası çizilmedi."
        )
        return "Yapay Zekâ Üretimi", lead + tail

    # 2. JPEG Plus kopyalama eşleşmesi
    if plus:
        agreements: list[str] = []
        if region_names and reg_p is not None and reg_p >= reg_review_cut:
            agreements.append(f"yerel bölge analizi ({region_text})")
        if ai_p is not None and ai_p >= ai_borderline_cut:
            agreements.append("yapay zekâ ön kontrolü")
        if ml_label == 1:
            agreements.append("klasik düzenleme taraması")

        if agreements:
            agree_str = _join_turkish_list(agreements)
            return (
                "Şüpheli",
                f"Kopyalama analizi eşleşen bölgeler tespit etti; {agree_str} de bu bulguyu destekledi. "
                "Isı haritasındaki alanları orijinalle karşılaştırın.",
            )
        return (
            "Şüpheli",
            "Kopyalama analizi fotoğraf içinde birbirine benzeyen eşleşmiş bölgeler buldu. "
            "Isı haritasındaki işaretli alanları orijinalle karşılaştırın.",
        )

    # 3. Öğrenilmiş yerel bölge düzenlemesi (yüksek güven)
    if region_names and reg_p is not None and reg_p >= reg_strong_cut:
        extra = ""
        if ml_label == 1:
            extra = " Klasik düzenleme taraması da bu yönde sinyal verdi."
        elif ai_p is not None and ai_p >= ai_borderline_cut:
            extra = " Hafif bir yapay görünüm izi de eşlik ediyor."
        return (
            "Şüpheli",
            f"Kopyalama eşleşmesi bulunmadı; ancak yerel bölge analizi {region_text} "
            f"bölümünde belirgin düzenleme izi ({_pct(reg_p)}) tespit etti.{extra}",
        )

    # 4. Güçlü klasik düzenleme / ekleme sinyali
    if ml_label == 1 and ml_p is not None and ml_p >= strong_classic_cut:
        extra = ""
        if region_names and reg_p is not None and reg_p >= reg_review_cut:
            extra = f" Yerel tarama da {region_text} alanında fark gördü."
        elif ai_p is not None and ai_p >= ai_borderline_cut:
            extra = " Yapay zekâ ön kontrolü de sınırda bir iz bildirdi."
        return (
            "Şüpheli",
            f"Kopyalama eşleşmesi görülmedi; ancak klasik düzenleme ve ekleme izleri "
            f"belirgin düzeyde ({_pct(ml_p)}) tespit edildi.{extra}",
        )

    # 5. Sınırda / orta düzey sinyaller -> "İncelenmesi Önerilir"
    reasons: list[str] = []
    if ai_p is not None and ai_p >= ai_borderline_cut:
        reasons.append(f"yapay zekâ ön kontrolü sınırda bir sinyal verdi ({_pct(ai_p)})")
    if in_margin:
        reasons.append("kopyalama bölge skoru karar eşiğine çok yakın kaldı")
    if reg_p is not None and reg_p >= reg_review_cut:
        if region_names:
            reasons.append(f"{region_text} alanında orta düzey bir düzenleme farkı izlendi ({_pct(reg_p)})")
        else:
            reasons.append(f"yerel bölge analizi orta düzey bir farklılık bildirdi ({_pct(reg_p)})")
    if ml_label == 1:
        if ml_p is not None:
            reasons.append(f"klasik düzenleme taraması hafif-orta düzey iz yakaladı ({_pct(ml_p)})")
        else:
            reasons.append("klasik düzenleme taraması ek inceleme gerektiren bir sinyal verdi")

    if reasons:
        detail = "; ".join(reasons)
        detail = detail[0].upper() + detail[1:] + "."
        return (
            "İncelenmesi Önerilir",
            f"Kesin bir kopyalama alarmı oluşmadı. {detail} Fotoğrafı yakından incelemeniz önerilir.",
        )

    # 6. Temiz sonuç
    if ai_p is not None or reg_p is not None:
        return (
            "Alarm yok",
            "Kopyalama, yapay zekâ üretimi ve bölgesel düzenleme kontrollerinde kayda değer bir şüphe görülmedi. "
            "Bu sonuç özgünlük garantisi vermez.",
        )
    return (
        "Alarm yok",
        "Kopyalama için yeterli destek bulunamadı ve klasik düzenleme taraması belirgin iz göstermedi. "
        "Bu sonuç özgünlük garantisi vermez.",
    )
