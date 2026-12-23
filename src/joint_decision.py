"""ImageTrace ortak karar kuralı."""

def joint_decision(ml_label: int | None, decision: dict) -> tuple[str, str]:
    """Karar düzeyinde birleştirme. Eksik analiz temiz kabul edilmez."""
    plus = decision.get("alert")
    if decision.get("fallback") or ml_label not in (0, 1) or plus is None:
        return "İnceleme gerekli", "Analizin bir bölümü tamamlanamadı. Fotoğrafı yeniden deneyin."
    if bool(ml_label) != bool(plus):
        return "İnceleme gerekli", "Bulgular birbiriyle örtüşmüyor. Karar vermeden önce orijinali ve inceleme bulgularını karşılaştırın."
    if plus:
        return "Şüpheli", "Düzenleme ve kopyalama bulguları birbiriyle uyumlu. İşaretlenen alanları orijinalle karşılaştırın."
    return "Alarm yok", "Belirgin bir düzenleme veya kopyalama izi saptanmadı. Bu sonuç özgünlük garantisi vermez."
