"""Read-only decision replay. Only compact summaries live in the current session."""
from collections import Counter
import streamlit as st
from src import decision_pipeline as policy
from yerel.analiz import TYPES


def explain(result):
    title = result["joint_decision"][0]
    if title != policy.ALARM:
        return "Yapay zekâ modeli" if title == policy.AI else "—", {}
    local = result["local"]
    report = result["user_report"]
    jpeg = result["jpeg_plus"]["decision"]
    checks = ["Random Forest", "Kopyalama", "Yüz ve vücut", "Yerel tarama", "Yapay zekâ"]

    def replay(skip=None):
        score = 0.0 if skip == checks[0] else result["rf_score"]
        mask_data = dict(local, layers={}) if skip == checks[3] else local
        return policy.resolve(
            report, result["visuals"]["original"],
            0 if skip == checks[0] else result["rf_label"], score, result["decision_threshold"],
            {"alert": False} if skip == checks[1] else jpeg,
            dict(result["ai_result"], p_ai=0.0) if skip == checks[4] else result["ai_result"],
            dict(result["region_result"], edit_prob=0.0, edit_types={}, top_edits=[])
            if skip == checks[2] else result["region_result"],
            local_reader=lambda _: mask_data,
        )[1][0]

    if replay() != title:
        return "Karar yeniden doğrulanamadı", {}
    outcomes = {key: replay(key) for key in checks}
    essential = [key for key in checks if outcomes[key] not in (policy.ALARM, policy.AI)]
    if essential:
        reason = " + ".join(essential)
    else:
        reason = "Tek bir sinyali çıkarmak alarmı kaldırmadı"
    return reason, outcomes


def display(result, digest, fresh):
    history = st.session_state.setdefault("upload_checks", [])
    title = result["joint_decision"][0]
    if fresh or not history or history[-1][0] != digest:
        try:
            reason, changes = explain(result)
        except (policy.Unavailable, ValueError, KeyError, TypeError):
            reason, changes = "Ayrıştırılamadı", {}
        layers = ", ".join(TYPES[k] for k in result["local"]["layers"])
        history.append((digest, title, reason, changes, layers))
        del history[:-20]
    _, _, reason, changes, layers = history[-1]
    if len(history) > 1:
        st.caption("Öncekiyle aynı JPEG yüklendi." if history[-2][0] == digest
                   else "Öncekinden farklı bir JPEG analiz edildi.")
    if title == policy.ALARM:
        st.markdown("**Alarmı belirleyen sinyal**")
        st.write(reason)
        if layers:
            st.caption("Yerel adaylar · " + layers)
    with st.expander("Bu oturumdaki yüklemeler"):
        if changes:
            st.caption("Her satırda yalnızca belirtilen sinyali devre dışı bırakarak karar kuralını tekrar uyguladık.")
            for key, outcome in changes.items():
                st.write(f"{key} olmadan → {outcome}")
        unique = {row[0]:row for row in history}
        alarms = [row for row in unique.values() if row[1] == policy.ALARM]
        st.write(f"{len(unique)} farklı JPEG içinde {len(alarms)} şüpheli karar")
        for source, count in Counter(r[2] for r in alarms).most_common():
            st.write(f"{source} · {count}")
        st.caption("Son 20 yükleme. Kodlar dosyanın kısa parmak izidir. Bu liste yalnızca açık oturumda kalır.")
        for code, decision, source, _, _ in reversed(history):
            st.text(f"{code[:8]} · {decision}" + (f" · {source}" if source != "—" else ""))

