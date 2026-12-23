"""JPEG Plus ana kararı, eşik çevresinde ML desteği."""
import math

MARGIN = 0.02


def joint_decision(ml_label: int | None, decision: dict) -> tuple[str, str]:
    plus = decision.get("alert")
    if decision.get("fallback") or plus is None or ml_label not in (0, 1):
        return "İnceleme gerekli", "Analizin bir bölümü tamamlanamadı."
    score, threshold = decision.get("support"), decision.get("threshold")
    if score is not None or threshold is not None:
        if not all(isinstance(v, (float, int)) and math.isfinite(v) for v in (score, threshold)):
            return "İnceleme gerekli", "Bölge skoru veya karar eşiği eksik."
        if threshold - MARGIN <= score <= threshold + MARGIN and bool(ml_label) != bool(plus):
            if ml_label:
                return "Şüpheli", "Bölge skoru eşik yakınında. Düzenleme modeli şüphe bildirdi. Kopyalama konumu doğrulanamadı."
            return "Alarm yok", "Bölge skoru eşik yakınında kaldı ve düzenleme modeli bulguyu desteklemedi."
    if plus:
        return "Şüpheli", "Kopyalama analizi eşleşme buldu. İşaretli alanları orijinalle karşılaştırın."
    return "Alarm yok", "Kopyalama için yeterli destek bulunamadı. Bu sonuç özgünlük garantisi vermez."
