"""ImageTrace V5.0 — Hibrit Akıllı Asistan (Gemini API + Tam Çevrimdışı Yerel XAI Yedek).

Tamamen modüler tek dosya bileşeni:
- Proje kökündeki `.env` dosyasında `GEMINI_API_KEY` varsa (veya ortam değişkeninde tanımlıysa)
  Google Gemini API (`gemini-2.5-flash` -> fallback `gemini-2.5-flash-lite`) ile doğal, bağlama
  duyarlı sohbet yürütür. Fotoğraflar ASLA buluta gönderilmez; yalnızca sohbet metni ve aktif
  analizin sayısal özet bağlamı gönderilir.
- Anahtar yoksa, internet kesilirse veya ücretsiz kota dolarsa sıfır hatayla anında dahili
  çevrimdışı yerel Türkçe XAI + sohbet motoruna düşer.
- Streamlit sayfasını rerun etmeden çalışmak için yalnızca `127.0.0.1` üzerinde rastgele boş bir
  portta oturum token'lı hafif yerel HTTP proxy başlatır; API anahtarı tarayıcıya asla sızmaz.
"""

from __future__ import annotations

import json
import os
import secrets
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import streamlit as st

_ROOT = Path(__file__).resolve().parent
_ENV_FILE = _ROOT / ".env"

_GEMINI_MODELS = (
    "gemini-3.5-flash-lite",
    "gemini-flash-lite-latest",
    "gemini-3.5-flash",
    "gemini-flash-latest",
)

_SYSTEM_PROMPT_BASE = """Sen ImageTrace V5.0 uygulamasının sağ alt köşesinde yaşayan samimi, zeki ve yardımsever Türkçe yapay zekâ asistanısın.

Kimliğin ve Görevin:
- Hem günlük sohbetlere ("naber", "nasılsın", "kimsin", "şaka yap" vb.) kısa, sıcak ve doğal Türkçe ile karşılık ver;
- Hem de ImageTrace V5.0, Görüntü İşleme, Makine Öğrenmesi ve aktif analiz sonuçları hakkında son derece net, doğru ve anlaşılır bilgi ver.
- Yanıtlarını mümkün olduğunca kısa, okunaklı ve sade tut (genelde 2–5 cümle veya 3–4 kısa madde); gerektiğinde **kalın** vurgu ve `kod` biçimi kullan.

ImageTrace V5.0 Hakkında Kesin ve Doğru Bilgiler (asla uydurma):
- Ekip: Hasan Göktuğ Ekin (Görüntü İşleme + Arayüz/Laboratuvar) ve Emir Furkan Altınbaş (Makine Öğrenmesi + Değerlendirme) — OSTİM Teknik Üniversitesi, Mühendislik Fakültesi. Danışman: Dr. Öğr. Üyesi Ramin ABBASZADİ.
- Gizlilik: Fotoğraf analizi %100 yerel bilgisayarda yapılır; fotoğraflar hiçbir buluta gönderilmez.
- Desteklenen formatlar: JPEG/JPG (ham bayt korunur), PNG, WebP ve iPhone HEIC/HEIF (tek geçişli Windows WIC Q=95 JPEG dönüşümü), maks. 10 MB / 20 MP. 12 MP gibi büyük görsellerde kopyalama taraması hız için >1600 px ölçeklenir.
- 50 Adli Görüntü İşleme Özelliği: Kromatik ELA (Cb/Cr — model ağırlığında #1, %45,8), Çoklu-Kalite ELA (Q75-Q90 — #2, %29,6), SRM 3x3 yüksek geçiren gürültü filtresi (p95/p10), Hann pencereli 2D FFT, JPEG Blok Izgarası (BAG), 8x8 JPEG DQT kuantizasyon matrisi ve ORB + SIFT + RANSAC kopyalama eşleştirmesi.
- Makine Öğrenmesi Çekirdeği: 900 ağaçlı Ağırlıklı Soft Voting Ensemble (300 Random Forest + 300 ExtraTrees + 300 HistGradientBoosting, ağırlık 1:1:2; eşik 0,76). SVM, KNN veya tek karar ağacı KULLANILMADI (ağaç toplulukları 50 farklı ölçekli özellikte normalizasyon gerektirmediği ve XAI sunduğu için seçildi).
- Çoklu Uzman: Klasik ML + JPEG Plus Kopyalama Motoru + bölgesel lokalizasyon/sentetik üretim için yardımcı ön-eğitimli görsel modüller. 3 kademeli karar politikası: Alarm yok / İncelenmesi Önerilir / Şüpheli (veya Yapay Zekâ Üretimi).
- Doğrulanmış Testler (4 katman, 16.500+ görsel):
  * 5-Kat CV (14.989 görsel): Klasik ML Kesinlik %92,8, ROC-AUC 0,841, Yeniden-Kayıt FP %4,62 (Tek-ELA Baseline'a göre +35,4 puan F1, +45,3 puan Kesinlik).
  * 10K Hold-out Test (1.050 görsel): Klasik ML ROC-AUC 0,913 (Kesinlik %92,2), AI Uzmanı ROC-AUC 0,972.
  * Dış Veri Seti (IMD2020, 485 görsel) + 200 görsellik yeniden-kayıt stres testi.
  * Uçtan Uca 10-Kategori Bağımsız Sistem Testi (200 görsel): Geniş Doğruluk %86,5, Kesinlik (Precision) %97,6 (123/126 alarm doğru), Temiz FP %7,5.
- Sekmeler: Bulgular, Isı haritası (1x-6x yakınlaştırma + yeşil ayırıcı), Kopyalama, Orijinal, Sinyal ve köken (EXIF/XMP/C2PA, 8x8 DQT, FFT, SRM), Dayanıklılık testi (canlı JPEG/WhatsApp/Gauss gürültü + PSNR/SSIM eğrisi), üst menüde Model metrikleri (XAI).
- Hukuki sınır: Sonuçlar teknik ön inceleme ve karar desteğidir; tek başına kesin hukuki/adli kanıt sayılmaz.
"""


def _read_gemini_api_key() -> str:
    """Önce proje kökündeki .env dosyasından, yoksa ortam değişkeninden GEMINI_API_KEY oku."""
    try:
        if _ENV_FILE.is_file():
            for raw_line in _ENV_FILE.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                if k.strip() == "GEMINI_API_KEY":
                    val = v.strip().strip('"').strip("'")
                    if val:
                        return val
    except OSError:
        pass
    return (os.environ.get("GEMINI_API_KEY") or "").strip()


def _format_context_for_prompt(ctx: dict[str, Any] | None) -> str:
    if not ctx:
        return "\n[AKTİF EKRAN: Ana Giriş Sayfası — henüz analiz edilmiş bir fotoğraf açık değil.]"
    parts = [
        "\n[AKTİF EKRAN: Analiz Sonucu — Kullanıcının şu an incelediği fotoğrafın gerçek canlı skorları:]",
        f"- Dosya: {ctx.get('filename')} ({ctx.get('width')}x{ctx.get('height')} px)",
        f"- Sistem Kararı: {ctx.get('title')}",
        f"- Özet Açıklama: {ctx.get('note')}",
        f"- Klasik ML (Soft Voting) Skoru: {ctx.get('rf_score', 0):.3f} / eşik {ctx.get('rf_thr', 0.76):.3f}",
    ]
    if ctx.get("ai_score") is not None:
        parts.append(f"- Yapay Zekâ Uzmanı Skoru: {ctx.get('ai_score'):.3f} / eşik {ctx.get('ai_thr', 0.635):.3f}")
    parts.append(f"- Kopyalama (Copy-Move) Taraması: {'Alarm' if ctx.get('copy_alert') else 'Alarm yok'}")
    if ctx.get("scene_type") in ("portrait", "full_body"):
        parts.append(f"- Yüz/Vücut Analizi ({ctx.get('scene_type')}): {ctx.get('region_prob', 0):.3f}")
    parts.append(
        f"- Bölgesel Isı Haritası: {'Atlandı' if ctx.get('local_skipped') else str(ctx.get('local_layers', 0)) + ' işlem türü işaretlendi'}"
    )
    if ctx.get("converted_from"):
        parts.append(f"- Format Dönüşümü: {ctx.get('converted_from')} -> Q=95 JPEG (DQT/EXIF özgün değil)")
    return "\n".join(parts)


def _call_gemini_api(
    api_key: str,
    user_message: str,
    history: list[dict[str, str]],
    ctx: dict[str, Any] | None,
) -> tuple[str | None, str | None]:
    """Google Gemini REST API'ye istek at; başarılıysa (cevap, model_adı), değilse (None, hata) döner."""
    system_text = _SYSTEM_PROMPT_BASE + _format_context_for_prompt(ctx)

    contents: list[dict[str, Any]] = []
    # Son 8 mesajlık bağlam (ilk greeting hariç tutulabilir veya tutulabilir)
    for item in (history or [])[-8:]:
        role = "model" if item.get("role") == "bot" else "user"
        txt = str(item.get("text") or "").strip()
        if txt:
            contents.append({"role": role, "parts": [{"text": txt}]})
    contents.append({"role": "user", "parts": [{"text": user_message}]})

    payload = {
        "system_instruction": {"parts": [{"text": system_text}]},
        "contents": contents,
        "generationConfig": {
            "temperature": 0.65,
            "maxOutputTokens": 480,
        },
    }
    body = json.dumps(payload).encode("utf-8")

    last_err = "Bilinmeyen hata"
    for model in _GEMINI_MODELS:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        req = urllib.request.Request(
            url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": api_key,
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=14) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            cands = data.get("candidates") or []
            if cands:
                parts = ((cands[0].get("content") or {}).get("parts") or [])
                reply = "".join(str(p.get("text") or "") for p in parts).strip()
                if reply:
                    return reply, model
        except urllib.error.HTTPError as exc:
            last_err = f"HTTP {exc.code}"
            # 400/401/403 (geçersiz key) ise diğer modelleri denemeye gerek yok
            if exc.code in (400, 401, 403):
                break
        except Exception as exc:
            last_err = str(exc)
            break
    return None, last_err


@st.cache_resource
def _start_local_chat_proxy() -> tuple[int, str]:
    """Yalnızca 127.0.0.1 üzerinde çalışan sıfır-rerun yerel chat proxy sunucusu."""
    token = secrets.token_urlsafe(16)

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _cors(self) -> None:
            origin = self.headers.get("Origin") or "*"
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, X-IT-Token")

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self._cors()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self._cors()
            self.end_headers()

        def do_GET(self) -> None:
            if self.path == "/status":
                has_key = bool(_read_gemini_api_key())
                self._send_json(200, {"ok": True, "gemini_configured": has_key})
                return
            self._send_json(404, {"ok": False})

        def do_POST(self) -> None:
            if self.path != "/chat":
                self._send_json(404, {"ok": False})
                return
            if self.headers.get("X-IT-Token") != token:
                self._send_json(403, {"ok": False, "error": "forbidden"})
                return
            try:
                length = int(self.headers.get("Content-Length") or "0")
                if length <= 0 or length > 65536:
                    self._send_json(400, {"ok": False, "error": "invalid_length"})
                    return
                req_data = json.loads(self.rfile.read(length).decode("utf-8"))
            except Exception:
                self._send_json(400, {"ok": False, "error": "bad_json"})
                return

            message = str(req_data.get("message") or "").strip()
            history = req_data.get("history") or []
            ctx = req_data.get("context")
            if not message:
                self._send_json(400, {"ok": False, "error": "empty_message"})
                return

            api_key = _read_gemini_api_key()
            if not api_key:
                self._send_json(200, {"ok": True, "mode": "local", "reply": None})
                return

            reply, model_or_err = _call_gemini_api(api_key, message, history, ctx)
            if reply:
                self._send_json(200, {"ok": True, "mode": "gemini", "model": model_or_err, "reply": reply})
            else:
                self._send_json(200, {"ok": True, "mode": "local", "fallback_reason": model_or_err, "reply": None})

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = int(server.server_address[1])
    th = threading.Thread(target=server.serve_forever, daemon=True, name="imagetrace-xai-proxy")
    th.start()
    return port, token


_ASSISTANT_CSS = """
#it-xai-root, #it-xai-root * {
  box-sizing: border-box;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
}
#it-xai-root {
  position: fixed;
  right: 24px;
  bottom: 24px;
  z-index: 999999;
  display: flex;
  flex-direction: column;
  align-items: flex-end;
  gap: 12px;
  pointer-events: none;
}
#it-xai-root > * {
  pointer-events: auto;
}

.it-xai-launcher-row {
  display: flex;
  align-items: center;
  gap: 12px;
}
.it-xai-callout {
  position: relative;
  display: flex;
  align-items: center;
  gap: 8px;
  background: rgba(18, 20, 18, 0.94);
  backdrop-filter: blur(12px);
  -webkit-backdrop-filter: blur(12px);
  border: 1px solid rgba(8, 235, 4, 0.42);
  color: #f2f5f2;
  padding: 10px 14px;
  border-radius: 14px;
  font-size: 13.5px;
  font-weight: 500;
  letter-spacing: 0.01em;
  box-shadow: 0 10px 30px rgba(0, 0, 0, 0.55), 0 0 18px rgba(8, 235, 4, 0.12);
  cursor: pointer;
  animation: itCalloutFloat 3.4s ease-in-out infinite;
  transition: transform 0.2s ease, border-color 0.2s ease, opacity 0.22s ease;
  user-select: none;
}
.it-xai-callout:hover {
  border-color: rgba(8, 235, 4, 0.85);
  transform: translateY(-2px);
}
.it-xai-callout::after {
  content: "";
  position: absolute;
  right: -6px;
  top: 50%;
  width: 10px;
  height: 10px;
  background: rgba(18, 20, 18, 0.96);
  border-top: 1px solid rgba(8, 235, 4, 0.42);
  border-right: 1px solid rgba(8, 235, 4, 0.42);
  transform: translateY(-50%) rotate(45deg);
}
.it-xai-callout.it-hidden {
  display: none !important;
}
.it-xai-callout-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: #08eb04;
  box-shadow: 0 0 8px #08eb04;
  flex-shrink: 0;
}
.it-xai-callout-close {
  background: transparent;
  border: none;
  color: #8f9b90;
  font-size: 15px;
  line-height: 1;
  padding: 0 0 0 4px;
  cursor: pointer;
}
.it-xai-callout-close:hover {
  color: #ffffff;
}

.it-xai-fab {
  position: relative;
  width: 62px;
  height: 62px;
  border-radius: 50%;
  border: 1.5px solid rgba(8, 235, 4, 0.65);
  background: radial-gradient(circle at 32% 28%, #1f2a1f 0%, #111411 72%, #090b09 100%);
  box-shadow: 0 12px 28px rgba(0, 0, 0, 0.65), 0 0 22px rgba(8, 235, 4, 0.22);
  cursor: pointer;
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 0;
  animation: itBotBob 3.2s ease-in-out infinite;
  transition: transform 0.22s ease, box-shadow 0.22s ease, border-color 0.22s ease;
}
.it-xai-fab:hover {
  transform: scale(1.07);
  border-color: #08eb04;
  box-shadow: 0 14px 32px rgba(0, 0, 0, 0.72), 0 0 30px rgba(8, 235, 4, 0.42);
}
.it-xai-fab::before {
  content: "";
  position: absolute;
  inset: -6px;
  border-radius: 50%;
  border: 1px solid rgba(8, 235, 4, 0.35);
  animation: itPulseRing 2.8s cubic-bezier(0.25, 0.8, 0.25, 1) infinite;
  pointer-events: none;
}

.it-bot-eyes {
  transform-origin: 32px 33px;
  animation: itEyeBlink 4.6s infinite, itEyeLook 7s ease-in-out infinite;
}
.it-bot-antenna {
  animation: itAntennaGlow 2.2s ease-in-out infinite;
}

.it-xai-panel {
  width: min(392px, calc(100vw - 32px));
  height: min(540px, calc(100vh - 116px));
  background: rgba(16, 17, 16, 0.96);
  backdrop-filter: blur(18px);
  -webkit-backdrop-filter: blur(18px);
  border: 1px solid rgba(8, 235, 4, 0.34);
  border-radius: 18px;
  box-shadow: 0 24px 60px rgba(0, 0, 0, 0.75), 0 0 32px rgba(8, 235, 4, 0.10);
  display: flex;
  flex-direction: column;
  overflow: hidden;
  transform-origin: bottom right;
  animation: itPanelIn 0.22s cubic-bezier(0.2, 0.9, 0.3, 1);
}
.it-xai-panel.it-hidden {
  display: none !important;
}

.it-xai-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 13px 15px;
  background: linear-gradient(180deg, rgba(24, 30, 24, 0.98) 0%, rgba(18, 20, 18, 0.96) 100%);
  border-bottom: 1px solid rgba(255, 255, 255, 0.08);
}
.it-xai-head-left {
  display: flex;
  align-items: center;
  gap: 10px;
}
.it-xai-avatar-sm {
  width: 34px;
  height: 34px;
  border-radius: 50%;
  background: #101610;
  border: 1px solid rgba(8, 235, 4, 0.55);
  display: flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
}
.it-xai-title {
  color: #f5f7f5;
  font-size: 14px;
  font-weight: 700;
  line-height: 1.2;
}
.it-xai-sub {
  display: flex;
  align-items: center;
  gap: 5px;
  color: #8ee88c;
  font-size: 11px;
  font-weight: 500;
  margin-top: 2px;
}
.it-xai-sub-dot {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: #08eb04;
  box-shadow: 0 0 6px #08eb04;
}
.it-xai-head-actions {
  display: flex;
  align-items: center;
  gap: 4px;
}
.it-xai-icon-btn {
  width: 28px;
  height: 28px;
  border-radius: 8px;
  border: 1px solid transparent;
  background: transparent;
  color: #a4afa5;
  font-size: 15px;
  cursor: pointer;
  display: flex;
  align-items: center;
  justify-content: center;
  transition: background 0.15s ease, color 0.15s ease;
}
.it-xai-icon-btn:hover {
  background: rgba(255, 255, 255, 0.08);
  color: #ffffff;
}

.it-xai-ctxbar {
  padding: 7px 14px;
  background: rgba(8, 235, 4, 0.07);
  border-bottom: 1px solid rgba(8, 235, 4, 0.16);
  color: #cde8cc;
  font-size: 11.5px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
}
.it-xai-ctxbar.it-hidden {
  display: none !important;
}
.it-xai-ctxbar strong {
  color: #ffffff;
}

.it-xai-msgs {
  flex: 1;
  overflow-y: auto;
  padding: 14px 14px 10px 14px;
  display: flex;
  flex-direction: column;
  gap: 10px;
  scrollbar-width: thin;
  scrollbar-color: #2f382f transparent;
}
.it-xai-msg {
  max-width: 88%;
  padding: 10px 13px;
  border-radius: 14px;
  font-size: 13px;
  line-height: 1.5;
  word-wrap: break-word;
  white-space: pre-line;
  animation: itMsgIn 0.18s ease-out;
}
.it-xai-msg.bot {
  align-self: flex-start;
  background: #1a1d1a;
  border: 1px solid rgba(255, 255, 255, 0.08);
  color: #e6ece6;
  border-bottom-left-radius: 4px;
}
.it-xai-msg.user {
  align-self: flex-end;
  background: rgba(8, 235, 4, 0.16);
  border: 1px solid rgba(8, 235, 4, 0.42);
  color: #f4fff4;
  border-bottom-right-radius: 4px;
}
.it-xai-msg strong {
  color: #ffffff;
  font-weight: 600;
}
.it-xai-msg code {
  background: rgba(255, 255, 255, 0.09);
  padding: 1px 5px;
  border-radius: 4px;
  font-size: 12px;
  color: #9bf798;
}

.it-typing {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 4px 2px;
}
.it-typing span {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: #08eb04;
  opacity: 0.4;
  animation: itTypingDot 1.1s infinite ease-in-out;
}
.it-typing span:nth-child(2) { animation-delay: 0.16s; }
.it-typing span:nth-child(3) { animation-delay: 0.32s; }

.it-xai-chips {
  padding: 8px 12px 6px 12px;
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  border-top: 1px solid rgba(255, 255, 255, 0.06);
  background: rgba(20, 22, 20, 0.72);
}
.it-xai-chip {
  background: rgba(255, 255, 255, 0.05);
  border: 1px solid rgba(255, 255, 255, 0.12);
  color: #d6dfd6;
  font-size: 11.5px;
  padding: 5px 9px;
  border-radius: 999px;
  cursor: pointer;
  transition: background 0.15s ease, border-color 0.15s ease, color 0.15s ease;
  text-align: left;
}
.it-xai-chip:hover {
  background: rgba(8, 235, 4, 0.14);
  border-color: rgba(8, 235, 4, 0.55);
  color: #ffffff;
}

.it-xai-form {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 10px 12px 12px 12px;
  border-top: 1px solid rgba(255, 255, 255, 0.08);
  background: #121412;
}
.it-xai-input {
  flex: 1;
  background: #1b1e1b;
  border: 1px solid rgba(255, 255, 255, 0.14);
  color: #f4f7f4;
  border-radius: 10px;
  padding: 9px 12px;
  font-size: 13px;
  outline: none;
  transition: border-color 0.15s ease;
}
.it-xai-input::placeholder {
  color: #7d877e;
}
.it-xai-input:focus {
  border-color: rgba(8, 235, 4, 0.72);
}
.it-xai-send {
  background: #08eb04;
  color: #081008;
  border: none;
  border-radius: 10px;
  padding: 9px 14px;
  font-size: 12.5px;
  font-weight: 700;
  cursor: pointer;
  transition: filter 0.15s ease, transform 0.1s ease;
  flex-shrink: 0;
}
.it-xai-send:hover {
  filter: brightness(1.08);
}
.it-xai-send:disabled {
  opacity: 0.55;
  cursor: wait;
}

@keyframes itBotBob {
  0%, 100% { transform: translateY(0px); }
  50% { transform: translateY(-4px); }
}
@keyframes itCalloutFloat {
  0%, 100% { transform: translateY(0px); }
  50% { transform: translateY(-3px); }
}
@keyframes itPulseRing {
  0% { transform: scale(0.95); opacity: 0.65; }
  70% { transform: scale(1.22); opacity: 0.0; }
  100% { transform: scale(1.22); opacity: 0.0; }
}
@keyframes itEyeBlink {
  0%, 44%, 48%, 92%, 96%, 100% { transform: scaleY(1); }
  46%, 94% { transform: scaleY(0.12); }
}
@keyframes itEyeLook {
  0%, 35%, 100% { translate: 0px 0px; }
  50%, 62% { translate: 1.5px -0.5px; }
  75%, 86% { translate: -1.5px 0px; }
}
@keyframes itAntennaGlow {
  0%, 100% { opacity: 0.65; }
  50% { opacity: 1; }
}
@keyframes itPanelIn {
  from { opacity: 0; transform: scale(0.92) translateY(10px); }
  to { opacity: 1; transform: scale(1) translateY(0); }
}
@keyframes itMsgIn {
  from { opacity: 0; transform: translateY(6px); }
  to { opacity: 1; transform: translateY(0); }
}
@keyframes itTypingDot {
  0%, 80%, 100% { opacity: 0.25; transform: scale(0.85); }
  40% { opacity: 1; transform: scale(1.1); }
}
"""

_ASSISTANT_JS = r"""
export default function(component) {
  const data = (component && component.data) || {};
  const ctx = data.context || null;
  const CSS_TEXT = data.css || "";
  const CHAT_URL = data.chat_url || "";
  const CHAT_TOKEN = data.chat_token || "";
  const INITIAL_GEMINI = Boolean(data.gemini_configured);

  if (!document.getElementById("it-xai-style")) {
    const st = document.createElement("style");
    st.id = "it-xai-style";
    st.textContent = CSS_TEXT;
    document.head.appendChild(st);
  }

  function botSvg(size) {
    return `
      <svg width="${size}" height="${size}" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
        <path d="M12 22V14C12 12.8954 12.8954 12 14 12H22" stroke="#08EB04" stroke-width="2.6" stroke-linecap="round"/>
        <path d="M42 12H50C51.1046 12 52 12.8954 52 14V22" stroke="#08EB04" stroke-width="2.6" stroke-linecap="round"/>
        <path d="M12 42V50C12 51.1046 12.8954 52 14 52H22" stroke="#08EB04" stroke-width="2.6" stroke-linecap="round"/>
        <path d="M52 42V50C52 51.1046 51.1046 52 50 52H42" stroke="#08EB04" stroke-width="2.6" stroke-linecap="round"/>
        <line x1="32" y1="13" x2="32" y2="19" stroke="#08EB04" stroke-width="2.2" stroke-linecap="round"/>
        <circle class="it-bot-antenna" cx="32" cy="11.5" r="2.6" fill="#08EB04"/>
        <rect x="17" y="20" width="30" height="24" rx="8" fill="#171C17" stroke="#2D3C2D" stroke-width="1.8"/>
        <rect x="20.5" y="24" width="23" height="14" rx="5" fill="#0A0E0A"/>
        <g class="it-bot-eyes">
          <rect x="24.5" y="28.2" width="4.5" height="6" rx="2.2" fill="#08EB04"/>
          <rect x="35" y="28.2" width="4.5" height="6" rx="2.2" fill="#08EB04"/>
        </g>
        <path d="M28.5 40.5C30.2 41.8 33.8 41.8 35.5 40.5" stroke="#8EE88C" stroke-width="1.7" stroke-linecap="round"/>
      </svg>
    `;
  }

  function normTr(s) {
    return (s || "")
      .toLowerCase()
      .replace(/ç/g, "c")
      .replace(/ğ/g, "g")
      .replace(/ı/g, "i")
      .replace(/İ/g, "i")
      .replace(/ö/g, "o")
      .replace(/ş/g, "s")
      .replace(/ü/g, "u")
      .replace(/â/g, "a")
      .replace(/[^a-z0-9\s%.,?]/g, " ")
      .replace(/\s+/g, " ")
      .trim();
  }

  function fmt(num, digits) {
    if (typeof num !== "number" || isNaN(num)) return "—";
    return num.toFixed(digits).replace(".", ",");
  }

  function buildLiveExplanation(c) {
    if (!c) {
      return "Şu an aktif bir analiz sonucu açık değil. Yukarıdan bir fotoğraf yüklediğinde veya hazır örneklerden birini seçtiğinde, o fotoğrafın **tüm model skorlarını ve karar nedenini** burada tek tek yorumlayabilirim!";
    }
    const lines = [];
    lines.push(`**İncelenen görsel:** \`${c.filename || "Yüklenen fotoğraf"}\` (${c.width} × ${c.height} px)`);
    lines.push(`**Sistem kararı:** **${c.title}**`);
    if (c.note) lines.push(`**Özet neden:** ${c.note}`);
    lines.push("");
    lines.push("**Canlı Uzman Skorları:**");
    lines.push(`• **Klasik ML (Soft Voting · 50 özellik):** \`${fmt(c.rf_score, 3)}\` (eşik: \`${fmt(c.rf_thr, 3)}\`) → ${c.rf_score >= c.rf_thr ? "Eşik aşıldı (alarm)" : "Eşik altında"}`);
    if (typeof c.ai_score === "number") {
      lines.push(`• **Yapay Zekâ Uzmanı:** \`${fmt(c.ai_score, 3)}\` (eşik: \`${fmt(c.ai_thr, 3)}\`) → ${c.ai_score >= c.ai_thr ? "Üretim izi yüksek" : "Belirgin AI izi yok"}`);
    }
    lines.push(`• **Kopyalama Taraması (Copy-Move):** ${c.copy_alert ? "**Alarm** (eşleşen bölge bulundu)" : "Alarm yok"}`);
    if (c.scene_type === "portrait" || c.scene_type === "full_body") {
      lines.push(`• **Yüz ve Vücut Analizi:** \`${fmt(c.region_prob, 3)}\` (${c.scene_type === "portrait" ? "Portre" : "Tam vücut"})`);
    }
    lines.push(`• **Bölgesel Isı Haritası:** ${c.local_skipped ? "Atlandı" : `${c.local_layers || 0} işlem türü işaretlendi`}`);
    return lines.join("\n");
  }

  function answerLocalFallback(rawQ, c) {
    const q = normTr(rawQ);

    if (/neden.*(karar|supheli|alarm|yapay|cikti|verdi|dedi)|bu foto|sonuc.*(ne|anlat|yorum|ozet)|skorlar/.test(q)) {
      return buildLiveExplanation(c);
    }

    const KB = [
      {
        keys: ["naber", "ne haber", "nbr", "nasilsin", "nasil gidiyor", "ne yapiyorsun", "napion", "napyon", "keyifler"],
        answer: "İyiyim, teşekkürler! Pikselleri taramaya hazırım — senden naber? Bir fotoğrafı birlikte inceleyelim mi, yoksa ImageTrace hakkında merak ettiğin bir şey mi var?"
      },
      {
        keys: ["iyiyim", "iyi bende", "bende iyi", "superim", "harikayim"],
        answer: "Ne güzel, hep iyi ol! Fotoğraf analizi, ısı haritası veya algoritmalar hakkında ne zaman istersen sorabilirsin."
      },
      {
        keys: ["sen kimsin", "adin ne", "ismin ne", "nesin sen", "bot musun", "yapay zeka misin"],
        answer: "Ben **ImageTrace Asistan**'ım! Fotoğraflardaki manipülasyon analizlerini, ısı haritalarını ve arkasındaki görüntü işleme / makine öğrenmesi yöntemlerini anlaşılır Türkçe'yle anlatmak için buradayım."
      },
      {
        keys: ["merhaba", "selam", "slm", "hey", "gunaydin", "iyi aksamlar", "iyi geceler", "hos geldin"],
        answer: "Selam! Ben **ImageTrace Asistan**. Fotoğraf yükleme, ısı haritası okuma, algoritmalar veya canlı analiz sonuçları hakkında ne istersen sorabilirsin!"
      },
      {
        keys: ["gorusuruz", "bay bay", "hoscakal", "iyi gunler", "kapat"],
        answer: "Görüşürüz! Ne zaman bir fotoğrafı incelemek istersen sağ altta seni bekliyorum."
      },
      {
        keys: ["saka", "espri", "gul"],
        answer: "Fotoşopla 2026'yı 2027 yapmaya çalışan arkadaşa ne denir? *'Kromatik ELA yakalar, boşuna uğraşma!'* 😄"
      },
      {
        keys: ["format", "heic", "png", "webp", "jpg", "jpeg", "yukle", "boyut", "mb", "iphone", "destek"],
        answer: "**Desteklenen Formatlar:**\n• **JPEG / JPG:** Ham dosya baytları korunarak doğrudan analiz edilir.\n• **PNG, WebP ve iPhone HEIC/HEIF:** Tek geçişte yüksek kaliteli (`Q=95`) JPEG'e çevrilir.\n• **Sınır:** En fazla `10 MB` ve `20 MP` (12 MP+ görsellerde kopyalama taraması hız için `1600 px` ölçeklenir)."
      },
      {
        keys: ["whatsapp", "instagram", "sosyal", "yeniden kayit", "sikistirma", "resave", "wp", "belge"],
        answer: "**WhatsApp / Sosyal Medya Fotoğrafları:**\nStandart gönderimde WhatsApp fotoğrafı sıkıştırıp EXIF bilgisini siler. ImageTrace V5.0 yeniden sıkıştırılmış temiz fotoğraflarla eğitildiği için testte temiz yeniden kayıtta **`%95` doğru (yalnızca `%5` FP)** veriyor. En net sonuç için fotoğrafı **Belge** olarak aktarmanı öneririm."
      },
      {
        keys: ["isi haritasi", "heatmap", "renk", "sari", "kirmizi", "yesil ayirici", "karsilastir", "nasil oku", "harita"],
        answer: "**Isı Haritası Nasıl Okunur?**\nParlak **sarı-turuncu-kırmızı** bölgeler, çevresinden farklı sıkıştırma/düzenleme izi taşıyan alanları gösterir. Ortadaki **yeşil `<>` ayırıcıyı** sürükleyip `+ / −` ile `1×–6×` yakınlaştırarak orijinalle kıyaslayabilirsin."
      },
      {
        keys: ["ela", "kromatik", "coklu", "kalite", "cb", "cr", "ycbcr"],
        answer: "**Kromatik ELA (`Cb/Cr`) & Çoklu-Kalite ELA (`Q75 − Q90`):**\nİnsan gözü renk kanallarındaki (`Cb/Cr`) ince sıkıştırma farkını görmez ama modelimizde **#1 en güçlü sinyal (`%45,8`)**. Çoklu-Kalite ELA ise zaten `Q90` olan fotoğraflarda kontrastı korur (`%29,6`)."
      },
      {
        keys: ["srm", "fft", "dqt", "bag", "gurultu", "frekans", "kuantizasyon", "sinyal", "koken", "exif", "c2pa"],
        answer: "**Sinyal ve Köken Sekmesi:**\n• **EXIF / XMP / C2PA:** Kamera ve yazılım kökeni.\n• **8×8 JPEG DQT:** Kuantizasyon tablosu.\n• **SRM `3×3` (`p95/p10`):** Sensör gürültüsü.\n• **Hann Pencereli 2D FFT & BAG:** Frekans spektrumu ve `8×8` blok ızgarası."
      },
      {
        keys: ["kopyala", "yapistir", "copy", "move", "sift", "orb", "ransac"],
        answer: "**Kopyala-Yapıştır (Copy-Move):**\n**ORB + SIFT + RANSAC** ve uzamsal küme yoğunluğu filtresi ile fotoğraf içindeki kopyalanan alanlar yakalanır (200'lü testte **`%95`** başarı)."
      },
      {
        keys: ["model", "algoritma", "random forest", "rf", "extratrees", "hist", "voting", "svm", "knn", "makine", "ml", "egitim"],
        answer: "**Makine Öğrenmesi Çekirdeği (V5.0):**\n50 adli görüntü işleme özelliği üzerinde çalışan **900 ağaçlı Ağırlıklı Soft Voting Ensemble**: `300 Random Forest` + `300 ExtraTrees` + `300 HistGradientBoosting` (`1:1:2`). Üst menüdeki **Model metrikleri** düğmesinden canlı XAI ağırlıklarını görebilirsin!"
      },
      {
        keys: ["dogruluk", "kesinlik", "precision", "basari", "metrik", "yuzde", "kac foto", "200", "test", "97", "86", "auc", "f1"],
        answer: "**Doğrulanmış Sonuçlar (16.500+ Görsel):**\n• **5-Kat CV (`14.989`):** Kesinlik `%92,8` · ROC-AUC `0,841` · Yeniden-Kayıt FP `%4,62`.\n• **10K Hold-out (`1.050`):** Klasik ML AUC `0,913` · AI Uzmanı AUC `0,972`.\n• **200'lü 10-Kategori Test:** Geniş Doğruluk **`%86,5`**, Kesinlik **`%97,6`**, Temiz FP **`%7,5`**."
      },
      {
        keys: ["dayaniklilik", "psnr", "ssim", "stres", "kalite dusur"],
        answer: "**Dayanıklılık Testi:** Canlı JPEG kalite düşürme (`Q95→Q50`), WhatsApp yeniden kaydı ve Gauss gürültüsünde **PSNR / SSIM** ve karar eşiği (`0,76`) eğrisini ölçer."
      },
      {
        keys: ["gizlilik", "bulut", "internet", "yerel", "guvenli", "sunucu", "offline", "cevrimdisi", "veri"],
        answer: "**Gizlilik:** Fotoğrafların **asla buluta gönderilmez**; tüm görüntü işleme ve model analizi %100 yerel bilgisayarında çalışır."
      },
      {
        keys: ["kanit", "mahkeme", "hukuki", "kesin", "garanti", "guvenebilir"],
        answer: "**Hukuki Sınır:** ImageTrace yüksek kesinlikli (`%97,6`) bir ön inceleme ve karar destek aracıdır; tek başına kesin hukuki kanıt yerine geçmez."
      },
      {
        keys: ["pdf", "rapor", "indir", "metin", "ozet"],
        answer: "**PDF Raporu:** Dosya `SHA-256` parmak izini, köken özetini, sistem kararını ve seçili tam kadraj ısı haritasını tek sayfalık PDF olarak indirir."
      },
      {
        keys: ["nasil calisir", "asama", "boru hatti", "pipeline", "ne ise yarar", "nedir", "yardim"],
        answer: "**ImageTrace V5.0 (5 Aşama):**\n1. Güvenli Giriş → 2. 50 Adli Özellik → 3. Çoklu Uzman Analizi (Soft Voting + Kopyalama + Destek Modüller) → 4. 3 Kademeli Karar → 5. Isı Haritası, Sinyal/Köken, Dayanıklılık Testi ve PDF Raporu."
      },
      {
        keys: ["kim", "ekip", "yapan", "gelistiren", "ostim", "hoca", "danisman", "goktug", "emir", "ramin"],
        answer: "**Proje Ekibi:** Hasan Göktuğ Ekin (Görüntü İşleme & Arayüz) · Emir Furkan Altınbaş (Makine Öğrenmesi & Değerlendirme) — OSTİM Teknik Üniversitesi · Danışman: Dr. Öğr. Üyesi Ramin ABBASZADİ."
      },
      {
        keys: ["tesekkur", "sagol", "eyvallah", "harika", "super", "tamam", "kralsin"],
        answer: "Rica ederim! Başka bir sorun olursa buradayım."
      }
    ];

    let best = null;
    let bestScore = 0;
    for (const item of KB) {
      let sc = 0;
      for (const k of item.keys) {
        if (q.includes(k)) sc += k.length >= 5 ? 3 : 2;
      }
      if (sc > bestScore) {
        bestScore = sc;
        best = item;
      }
    }
    if (best && bestScore >= 2) return best.answer;

    return (
      "Şu an çevrimdışı moddayım (`.env` dosyasına ücretsiz Gemini API anahtarı eklendiğinde her konuda serbest sohbet edebilirim!).\n" +
      "Şimdilik **formatlar, ELA/SRM/FFT, Soft Voting ML, %97,6 kesinlik, WhatsApp sıkıştırması** veya **aktif fotoğrafın skorları** hakkında her şeyi sorabilirsin!"
    );
  }

  function renderMarkdownLite(el, text) {
    const esc = (text || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
      .replace(/\*(.+?)\*/g, "<em>$1</em>")
      .replace(/`([^`]+)`/g, "<code>$1</code>");
    el.innerHTML = esc;
  }

  function getChips(c) {
    if (c) {
      return [
        "Bu fotoğrafta neden bu karar çıktı?",
        "Isı haritasını nasıl okuyayım?",
        "Hangi ML modelleri var?",
        "Sonuç kesin kanıt mı?",
        "WhatsApp fotoğrafı neden riskli?"
      ];
    }
    return [
      "Sistem nasıl çalışıyor?",
      "Hangi formatlar destekleniyor?",
      "Hangi ML modelleri var?",
      "Doğruluk oranları kaç?",
      "WhatsApp fotoğrafı neden riskli?"
    ];
  }

  function getGreeting(c) {
    if (c) {
      return (
        `Merhaba! Şu an incelenen **\`${c.filename || "fotoğraf"}\`** için sistem kararı **${c.title}**.\n` +
        `İstersen bu kararın arkasındaki canlı skorları birlikte inceleyelim ya da aklındaki herhangi bir şeyi sorabilirsin.`
      );
    }
    return (
      "Merhaba! Ben **ImageTrace Asistan**.\n" +
      "Fotoğraf yükleme, kullanılan algoritmalar, analiz sonuçları ya da aklına takılan herhangi bir konuda bana yazabilirsin!"
    );
  }

  const state = (window.__itXaiState = window.__itXaiState || {
    open: false,
    calloutDismissed: false,
    ctxKey: null,
    mode: INITIAL_GEMINI ? "gemini" : "local",
    busy: false,
    messages: []
  });

  state.chatUrl = CHAT_URL;
  state.chatToken = CHAT_TOKEN;
  if (INITIAL_GEMINI && state.mode !== "gemini") state.mode = "gemini";

  const newCtxKey = ctx ? `${ctx.hash || ""}|${ctx.title || ""}` : "__landing__";
  const ctxChanged = state.ctxKey !== newCtxKey;
  state.ctxKey = newCtxKey;
  state.ctx = ctx;

  if (ctxChanged || state.messages.length === 0) {
    state.messages = [{ role: "bot", text: getGreeting(ctx) }];
    if (ctxChanged && !state.open) state.calloutDismissed = false;
  }

  let root = document.getElementById("it-xai-root");
  if (!root) {
    root = document.createElement("div");
    root.id = "it-xai-root";
    root.innerHTML = `
      <div class="it-xai-panel it-hidden" id="it-xai-panel" role="dialog" aria-label="ImageTrace Yardım Asistanı">
        <div class="it-xai-head">
          <div class="it-xai-head-left">
            <div class="it-xai-avatar-sm">${botSvg(26)}</div>
            <div>
              <div class="it-xai-title">ImageTrace Asistan</div>
              <div class="it-xai-sub"><span class="it-xai-sub-dot"></span><span id="it-xai-mode-lbl">Yerel XAI · Çevrimdışı</span></div>
            </div>
          </div>
          <div class="it-xai-head-actions">
            <button class="it-xai-icon-btn" id="it-xai-reset" title="Sohbeti sıfırla" type="button">↺</button>
            <button class="it-xai-icon-btn" id="it-xai-close" title="Kapat" type="button">✕</button>
          </div>
        </div>
        <div class="it-xai-ctxbar it-hidden" id="it-xai-ctxbar"></div>
        <div class="it-xai-msgs" id="it-xai-msgs"></div>
        <div class="it-xai-chips" id="it-xai-chips"></div>
        <form class="it-xai-form" id="it-xai-form">
          <input class="it-xai-input" id="it-xai-input" type="text" placeholder="Sorunuzu yazın..." autocomplete="off" />
          <button class="it-xai-send" id="it-xai-send" type="submit">Gönder</button>
        </form>
      </div>
      <div class="it-xai-launcher-row">
        <div class="it-xai-callout" id="it-xai-callout" role="button" tabindex="0">
          <span class="it-xai-callout-dot"></span>
          <span id="it-xai-callout-text">Yardıma mı ihtiyacınız var?</span>
          <button class="it-xai-callout-close" id="it-xai-callout-x" title="Gizle" type="button">×</button>
        </div>
        <button class="it-xai-fab" id="it-xai-fab" title="ImageTrace Asistan" type="button" aria-label="Yardım asistanını aç">
          ${botSvg(44)}
        </button>
      </div>
    `;
    document.body.appendChild(root);

    const panel = root.querySelector("#it-xai-panel");
    const callout = root.querySelector("#it-xai-callout");
    const calloutX = root.querySelector("#it-xai-callout-x");
    const fab = root.querySelector("#it-xai-fab");
    const closeBtn = root.querySelector("#it-xai-close");
    const resetBtn = root.querySelector("#it-xai-reset");
    const form = root.querySelector("#it-xai-form");
    const input = root.querySelector("#it-xai-input");
    const sendBtn = root.querySelector("#it-xai-send");
    const modeLbl = root.querySelector("#it-xai-mode-lbl");

    function syncModeBadge() {
      if (state.mode === "gemini") {
        modeLbl.textContent = "Gemini AI · Yerel Analiz";
      } else {
        modeLbl.textContent = "Yerel XAI · Çevrimdışı";
      }
    }

    function syncVisibility() {
      panel.classList.toggle("it-hidden", !state.open);
      callout.classList.toggle("it-hidden", state.open || state.calloutDismissed);
      if (state.open) setTimeout(() => input.focus(), 60);
    }

    function renderMessages() {
      const msgsEl = root.querySelector("#it-xai-msgs");
      msgsEl.innerHTML = "";
      for (const m of state.messages) {
        const d = document.createElement("div");
        d.className = `it-xai-msg ${m.role}`;
        renderMarkdownLite(d, m.text);
        msgsEl.appendChild(d);
      }
      msgsEl.scrollTop = msgsEl.scrollHeight;
    }

    async function sendUserText(txt) {
      const clean = (txt || "").trim();
      if (!clean || state.busy) return;
      state.busy = true;
      sendBtn.disabled = true;

      const historySnapshot = state.messages.slice(-8);
      state.messages.push({ role: "user", text: clean });
      renderMessages();

      const msgsEl = root.querySelector("#it-xai-msgs");
      const typingDiv = document.createElement("div");
      typingDiv.className = "it-xai-msg bot";
      typingDiv.innerHTML = `<span class="it-typing"><span></span><span></span><span></span></span>`;
      msgsEl.appendChild(typingDiv);
      msgsEl.scrollTop = msgsEl.scrollHeight;

      let replyText = null;
      if (state.chatUrl) {
        try {
          const resp = await fetch(state.chatUrl, {
            method: "POST",
            headers: {
              "Content-Type": "application/json",
              "X-IT-Token": state.chatToken || ""
            },
            body: JSON.stringify({
              message: clean,
              history: historySnapshot,
              context: state.ctx || null
            })
          });
          if (resp.ok) {
            const payload = await resp.json();
            if (payload && payload.mode === "gemini" && payload.reply) {
              state.mode = "gemini";
              replyText = payload.reply;
            } else {
              state.mode = "local";
            }
          }
        } catch (_err) {
          state.mode = "local";
        }
      }

      if (!replyText) {
        await new Promise((r) => setTimeout(r, 220));
        replyText = answerLocalFallback(clean, state.ctx);
      }

      syncModeBadge();
      state.messages.push({ role: "bot", text: replyText });
      state.busy = false;
      sendBtn.disabled = false;
      renderMessages();
      input.focus();
    }

    function renderChipsAndCtx() {
      const c = state.ctx;
      const ctxBar = root.querySelector("#it-xai-ctxbar");
      const calloutTxt = root.querySelector("#it-xai-callout-text");
      if (c) {
        ctxBar.classList.remove("it-hidden");
        ctxBar.innerHTML = `<span>Aktif analiz: <strong>${(c.filename || "Fotoğraf").replace(/</g, "&lt;")}</strong></span><strong>${(c.title || "").replace(/</g, "&lt;")}</strong>`;
        calloutTxt.textContent = "Bu sonucu açıklayayım mı?";
      } else {
        ctxBar.classList.add("it-hidden");
        calloutTxt.textContent = "Yardıma mı ihtiyacınız var?";
      }

      const chipsEl = root.querySelector("#it-xai-chips");
      chipsEl.innerHTML = "";
      for (const label of getChips(c)) {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "it-xai-chip";
        b.textContent = label;
        b.addEventListener("click", () => sendUserText(label));
        chipsEl.appendChild(b);
      }
      syncModeBadge();
    }

    root.__sync = () => {
      renderChipsAndCtx();
      renderMessages();
      syncVisibility();
    };

    fab.addEventListener("click", () => {
      state.open = !state.open;
      syncVisibility();
    });
    callout.addEventListener("click", (e) => {
      if (e.target === calloutX) return;
      state.open = true;
      syncVisibility();
    });
    calloutX.addEventListener("click", (e) => {
      e.stopPropagation();
      state.calloutDismissed = true;
      syncVisibility();
    });
    closeBtn.addEventListener("click", () => {
      state.open = false;
      syncVisibility();
    });
    resetBtn.addEventListener("click", () => {
      state.messages = [{ role: "bot", text: getGreeting(state.ctx) }];
      renderMessages();
    });
    form.addEventListener("submit", (e) => {
      e.preventDefault();
      const val = input.value;
      input.value = "";
      sendUserText(val);
    });
  }

  if (typeof root.__sync === "function") {
    root.__sync();
  }
}
"""


@st.cache_resource
def _assistant_component():
    return st.components.v2.component(
        "image_trace_xai_assistant_v2",
        html='<div style="display:none"></div>',
        css="",
        js=_ASSISTANT_JS,
    )


def build_result_context(
    result: dict[str, Any],
    file_hash: str,
    filename: str | None = None,
    converted_from: str | None = None,
) -> dict[str, Any]:
    """Analiz sonucundan asistanın canlı okuyacağı hafif JSON bağlamını oluştur."""
    title, note = result["joint_decision"]
    plus = result.get("jpeg_plus") or {}
    ai_res = result.get("ai_result") or {}
    reg_res = result.get("region_result") or {}
    report = result.get("user_report")
    local = result.get("local") or {}
    orig = (result.get("visuals") or {}).get("original")
    h, w = (orig.shape[:2] if orig is not None else (0, 0))

    return {
        "hash": file_hash[:12],
        "filename": filename or "Analiz edilen fotoğraf",
        "width": int(w),
        "height": int(h),
        "title": str(title),
        "note": str(note),
        "rf_score": float(result.get("rf_score", 0.0)),
        "rf_thr": float(result.get("decision_threshold", 0.76)),
        "ai_score": float(ai_res["p_ai"]) if "p_ai" in ai_res else None,
        "ai_thr": float(ai_res.get("ai_threshold", 0.635)) if "p_ai" in ai_res else None,
        "copy_alert": bool((plus.get("decision") or {}).get("alert", False)),
        "scene_type": getattr(report, "scene_type", "general") if report is not None else "general",
        "region_prob": float(reg_res.get("edit_prob", 0.0)) if reg_res else 0.0,
        "local_skipped": bool(local.get("skipped", False)),
        "local_layers": len(local.get("layers") or {}),
        "converted_from": converted_from,
    }


def render_floating_assistant(context: dict[str, Any] | None = None) -> None:
    """Sağ altta yüzen, hibrit (Gemini AI + Çevrimdışı Yerel) ImageTrace Asistanını göster."""
    port, token = _start_local_chat_proxy()
    comp = _assistant_component()
    payload = {
        "css": _ASSISTANT_CSS,
        "chat_url": f"http://127.0.0.1:{port}/chat",
        "chat_token": token,
        "gemini_configured": bool(_read_gemini_api_key()),
        "context": json.loads(json.dumps(context)) if context is not None else None,
    }
    comp(data=payload, key="it_xai_assistant_widget_v2")
