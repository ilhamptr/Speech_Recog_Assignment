"""GUI lokal. Jalankan dari root project:  streamlit run application/gui.py"""
import json
import subprocess
import tempfile
import urllib.error
import urllib.parse
import urllib.request

import streamlit as st
from websockets.exceptions import ConnectionClosed, WebSocketException
from websockets.sync.client import connect

from config import ENROLL_PARAGRAPH, MIN_ENROLL_SEC, SR, THRESHOLD, WS_URL

st.set_page_config(page_title="Speaker ID", page_icon="🎙️")


def _base_urls(raw_url: str) -> tuple[str, str]:
    """Kembalikan (ws_base, http_base) dari input URL server."""
    u = raw_url.strip().rstrip("/")
    for suffix in ("/ws/enroll", "/ws/identify", "/ws"):
        if u.endswith(suffix):
            u = u[: -len(suffix)]
            break
    if u.startswith("wss://"):
        return u, "https://" + u[6:]
    if u.startswith("ws://"):
        return u, "http://" + u[5:]
    if u.startswith("https://"):
        return "wss://" + u[8:], u
    if u.startswith("http://"):
        return "ws://" + u[7:], u
    return "ws://" + u, "http://" + u


def _http_json(method: str, url: str) -> dict:
    req = urllib.request.Request(url, method=method)
    with urllib.request.urlopen(req, timeout=5) as resp:
        return json.loads(resp.read().decode())


def _ffmpeg_pcm16(audio) -> bytes:
    """Decode audio apa pun via ffmpeg menjadi PCM int16 mono SR Hz.
    Ditulis ke file dulu: m4a tidak bisa dibaca dari stdin (indeksnya di akhir file)."""
    with tempfile.NamedTemporaryFile() as tmp:
        tmp.write(audio.getvalue()); tmp.flush()
        out = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", tmp.name, "-f", "s16le", "-ac", "1", "-ar", str(SR), "pipe:1"],
            capture_output=True,
        )
    if out.returncode or not out.stdout:
        st.error("Gagal membaca audio. " + out.stderr.decode()[:200]); st.stop()
    return out.stdout


def _stream_pcm_ws(ws_url: str, header: dict, pcm_bytes: bytes) -> dict:
    """Kirim header JSON + stream PCM int16 mono SR Hz ke WebSocket lalu baca respons JSON."""
    with connect(ws_url) as ws:
        ws.send(json.dumps(header))
        chunk_size = SR * 2  # 1 detik PCM int16 mono per frame
        for i in range(0, len(pcm_bytes), chunk_size):
            try:
                ws.send(pcm_bytes[i:i + chunk_size])
            except ConnectionClosed:
                break
        else:
            try:
                ws.send(json.dumps({"type": "end"}))
            except ConnectionClosed:
                pass
        return json.loads(ws.recv())


def audio_input(key):
    return (st.audio_input("Rekam", sample_rate=SR, key=key + "_mic")
            or st.file_uploader("atau upload file", type=["wav", "m4a", "mp3", "flac"], key=key + "_up"))


with st.sidebar:
    ws_base, http_base = _base_urls(st.text_input("Server WebSocket URL", WS_URL))
    threshold = st.slider("Threshold jarak cosine", 0.1, 1.0, THRESHOLD, 0.01,
                          help="Jarak di atas nilai ini = Unknown. Makin kecil makin ketat.")
    st.subheader("Terdaftar")
    try:
        speakers = _http_json("GET", f"{http_base}/speakers")
    except (urllib.error.URLError, OSError, ValueError, json.JSONDecodeError):
        st.caption(f"Server backend ({http_base}) belum terhubung.")
        speakers = {}
    for spk, n in sorted(speakers.items()):
        c1, c2 = st.columns([3, 1])
        c1.write(f"{spk} ({n} sampel)")
        if c2.button("🗑️", key="del_" + spk):
            try:
                _http_json("DELETE", f"{http_base}/speakers/{urllib.parse.quote(spk, safe='')}")
                st.rerun()
            except (urllib.error.URLError, OSError, ValueError) as e:
                st.error(f"Gagal menghapus '{spk}': {e}")

st.title("🎙️ Speaker Identification")
tab1, tab2 = st.tabs(["Daftar", "Kenali"])

with tab1:
    st.write(f"Baca paragraf ini dengan tempo biasa, minimal {MIN_ENROLL_SEC:.0f} detik, di tempat tenang:")
    st.markdown(f"<div style='font-size:1.3rem;line-height:1.8;padding:1rem 1.3rem;border-radius:10px;"
                f"background:rgba(128,128,128,.12);border-left:5px solid #ff4b4b'>{ENROLL_PARAGRAPH}</div>",
                unsafe_allow_html=True)
    name = st.text_input("Nama").strip()
    consent = st.checkbox("Saya setuju suara saya disimpan sebagai voiceprint dan bisa dihapus kapan saja.")
    audio = audio_input("enroll")
    if st.button("Simpan", type="primary", disabled=not (name and consent and audio)):
        pcm_bytes = _ffmpeg_pcm16(audio)
        dur = len(pcm_bytes) / (SR * 2)
        if dur < MIN_ENROLL_SEC:
            st.error(f"Rekaman {dur:.1f} detik, minimal {MIN_ENROLL_SEC:.0f} detik.")
        else:
            enroll_url = f"{ws_base}/ws/enroll"
            try:
                with st.spinner("Memproses..."):
                    res = _stream_pcm_ws(
                        enroll_url,
                        {"name": name, "consent": consent, "sample_rate": SR, "channels": 1, "format": "int16"},
                        pcm_bytes,
                    )
            except (ConnectionClosed, WebSocketException, OSError, ValueError, json.JSONDecodeError) as e:
                st.error(f"Gagal terhubung ke endpoint enroll ({enroll_url}): {e}")
            else:
                if res.get("status") != "ok":
                    st.error(res.get("error", "Gagal mendaftarkan suara."))
                else:
                    st.success(
                        f"'{res['name']}' tersimpan ({res['duration']} detik)."
                        + (" Ada lebih dari 1 suara, dipakai yang paling lama." if res.get("multiple_speakers") else "")
                    )

with tab2:
    audio = audio_input("identify")
    if st.button("Kenali", type="primary", disabled=not audio):
        pcm_bytes = _ffmpeg_pcm16(audio)
        identify_url = f"{ws_base}/ws/identify"
        try:
            with st.spinner("Memproses..."):
                res = _stream_pcm_ws(
                    identify_url,
                    {"threshold": threshold, "sample_rate": SR, "channels": 1, "format": "int16"},
                    pcm_bytes,
                )
        except (ConnectionClosed, WebSocketException, OSError, ValueError, json.JSONDecodeError) as e:
            st.error(f"Gagal terhubung ke endpoint identify ({identify_url}): {e}")
        else:
            if res.get("status") != "ok":
                st.error(res.get("error", "Gagal mengenali suara."))
            else:
                segments = res.get("segments", [])
                if not segments:
                    st.warning("Tidak ada suara terdeteksi.")
                st.dataframe([
                    {
                        "mulai": round(seg["start"], 1),
                        "selesai": round(seg["end"], 1),
                        "speaker": seg["speaker"],
                        "jarak": seg["distance"],
                        "teks": seg.get("text", ""),
                    }
                    for seg in segments
                ], hide_index=True, column_config={"teks": st.column_config.TextColumn(width="large")})
