import asyncio
import json
import numpy as np
import soxr
import torch
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
import store
from config import (CHUNK_BYTES, CHUNK_SEC, ENROLL_PARAGRAPH, MAX_ENROLL_SEC,
                    MIN_ENROLL_SEC, SR, THRESHOLD)
from pipeline import diarize, enroll_embedding,transcribe_segments
app = FastAPI()
model_lock = asyncio.Lock()  # jaga supaya pipeline tidak dipakai bersamaan



def run_diarize(wav: torch.Tensor):
    segments, embeddings = diarize(wav)
    return segments, embeddings, transcribe_segments(wav, segments)

async def identify_segments(segments, embeddings, texts, threshold: float = THRESHOLD,
                            offset: float = 0.0) -> list[dict]:
    who = {lab: await asyncio.to_thread(store.identify, emb, threshold)
           for lab, emb in embeddings.items()}
    out = []
    for (lab, a, b), text in zip(segments, texts):
        name, dist = who.get(lab, ("Unknown", None))
        out.append({"speaker": name,
                    "distance": None if dist is None else round(dist, 3),
                    "label": lab,
                    "start": offset + a,
                    "end": offset + b,
                    "text": text})
    return out

def pcm_to_wav(pcm_bytes: bytes) -> torch.Tensor:
    pcm = np.frombuffer(pcm_bytes, dtype=np.int16)
    return torch.from_numpy(pcm.astype(np.float32) / 32768.0).unsqueeze(0)  # (1, waktu)


def to_mono_float(data: bytes, fmt: dict) -> np.ndarray:
    """PCM int16 interleaved -> float32 mono."""
    if fmt.get("format", "int16") != "int16":
        raise ValueError("format harus int16")
    ch = int(fmt.get("channels", 1))
    if ch < 1 or len(data) % (2 * ch):
        raise ValueError("data audio tidak valid")
    x = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
    return x.reshape(-1, ch).mean(axis=1) if ch > 1 else x



@app.websocket("/ws")
async def ws_audio(ws: WebSocket):
    await ws.accept()
    buf = bytearray()
    offset = 0.0  # detik awal chunk di timeline total
    try:
        while True:
            buf.extend(await ws.receive_bytes())
            while len(buf) >= CHUNK_BYTES:
                chunk = bytes(buf[:CHUNK_BYTES])
                del buf[:CHUNK_BYTES]
                async with model_lock:
                    segments, embeddings, texts = await asyncio.to_thread(run_diarize, pcm_to_wav(chunk))
                await ws.send_json(await identify_segments(segments, embeddings, texts, offset=offset))
                offset += CHUNK_SEC
    except WebSocketDisconnect:
        pass


@app.get("/speakers")
def list_speakers():
    return store.list_speakers()


@app.delete("/speakers/{name}")
def delete_speaker(name: str):
    return {"deleted": store.delete(name)}


# endpoint websocket enroll baseline
@app.get("/enroll/paragraph")
def enroll_paragraph():
    return {"paragraph": ENROLL_PARAGRAPH, "min_seconds": MIN_ENROLL_SEC}


async def ws_error(ws: WebSocket, msg: str):
    await ws.send_json({"status": "error", "error": msg})
    await ws.close()


async def receive_pcm_stream(ws: WebSocket, fmt: dict, max_sec: float | None = None) -> np.ndarray | None:
    """Terima stream PCM int16 hingga {"type": "end"} -> float32 mono SR Hz."""
    rs = None
    if fmt["sample_rate"] != SR:
        rs = soxr.ResampleStream(fmt["sample_rate"], SR, 1, dtype="float32")

    parts, total = [], 0
    while True:
        msg = await ws.receive()
        if msg["type"] == "websocket.disconnect":
            return None
        if msg.get("text") is not None:
            if json.loads(msg["text"]).get("type") == "end":
                break
            continue
        x = to_mono_float(msg["bytes"], fmt)
        if rs:
            x = rs.resample_chunk(x)
        parts.append(x)
        total += len(x)
        if max_sec is not None and total > max_sec * SR:
            await ws_error(ws, "rekaman terlalu panjang")
            return None

    if rs:
        parts.append(rs.resample_chunk(np.zeros(0, dtype=np.float32), last=True))
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)


@app.websocket("/ws/enroll")
async def ws_enroll(ws: WebSocket):
    await ws.accept()
    # pesan pertama: {"name": "Budi", "consent": true,
    #                 "sample_rate": 44100, "channels": 1, "format": "int16"}
    try:
        fmt = json.loads(await ws.receive_text())
        name = str(fmt.get("name", "")).strip()
        if not name or len(name) > 50:
            return await ws_error(ws, "nama tidak valid")
        if fmt.get("consent") is not True:
            return await ws_error(ws, "persetujuan wajib")

        x = await receive_pcm_stream(ws, fmt, max_sec=MAX_ENROLL_SEC)
        if x is None:
            return
        dur = len(x) / SR
        if dur < MIN_ENROLL_SEC:
            return await ws_error(ws, f"rekaman {dur:.1f} detik, minimal {MIN_ENROLL_SEC:.0f} detik")

        wav = torch.from_numpy(x).unsqueeze(0)          # (1, waktu)
        async with model_lock:
            emb, talk = await asyncio.to_thread(enroll_embedding, wav)
        await asyncio.to_thread(store.enroll, name, emb)
        await ws.send_json({"status": "ok", "name": name,
                            "duration": round(dur, 1),
                            "multiple_speakers": len(talk) > 1})
        await ws.close()
    except (KeyError, ValueError, RuntimeError, json.JSONDecodeError) as e:
        await ws_error(ws, str(e))
    except WebSocketDisconnect:
        pass


@app.websocket("/ws/identify")
async def ws_identify(ws: WebSocket):
    await ws.accept()
    # pesan pertama: {"threshold": 0.6, "sample_rate": 16000, "channels": 1, "format": "int16"}
    try:
        fmt = json.loads(await ws.receive_text())
        threshold = float(fmt.get("threshold", THRESHOLD))
        x = await receive_pcm_stream(ws, fmt)
        if x is None:
            return
        if len(x) == 0:
            return await ws_error(ws, "audio kosong")

        wav = torch.from_numpy(x).unsqueeze(0)
        async with model_lock:
            segments, embeddings, texts = await asyncio.to_thread(run_diarize, wav)
        results = await identify_segments(segments, embeddings, texts, threshold=threshold)
        await ws.send_json({"status": "ok", "segments": results})
        await ws.close()
    except (KeyError, ValueError, RuntimeError, json.JSONDecodeError) as e:
        await ws_error(ws, str(e))
    except WebSocketDisconnect:
        pass
