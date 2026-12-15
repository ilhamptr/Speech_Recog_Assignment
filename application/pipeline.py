import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")   # inference tidak boleh menghubungi Hugging Face

import numpy as np
import torch
from pyannote.audio import Pipeline
from faster_whisper import WhisperModel
from config import (MIN_TRANSCRIBE_SEC, MODEL_DIR, SR, WHISPER_COMPUTE, WHISPER_DEVICE,
                    WHISPER_DIR, WHISPER_LANGUAGE)

_diarization_pipeline = Pipeline.from_pretrained(str(MODEL_DIR))   # dimuat sekali
_transcribe_pipeline = WhisperModel(
    str(WHISPER_DIR),
    device=WHISPER_DEVICE,
    compute_type=WHISPER_COMPUTE,
    local_files_only=True,
)


def diarize(wav: torch.Tensor):
    """wav: (1, waktu) float32 mono 16 kHz.

    Return (segments, embeddings):
      segments   = [(label, start, end)] dari exclusive diarization, waktu relatif awal chunk
      embeddings = {label: vektor 256-dim}
    Label SPEAKER_xx hanya berlaku di dalam satu panggilan ini.
    """
    out = _diarization_pipeline({"waveform": wav, "sample_rate": SR})
    segments = [(label, t.start, t.end)
                for t, _, label in out.exclusive_speaker_diarization.itertracks(yield_label=True)]
    labels = out.speaker_diarization.labels()
    embs = out.speaker_embeddings
    embeddings = {}
    if embs is not None:
        for i, lab in enumerate(labels):
            if i < len(embs):
                vec = np.asarray(embs[i], dtype=np.float32)
                if np.isfinite(vec).all() and np.linalg.norm(vec) > 0:
                    embeddings[lab] = vec
    print(f"seg: {segments}")
    print(f"emb: {list(embeddings.keys())}")
    return segments, embeddings


def transcribe(audio: np.ndarray) -> str:
    """audio: 1D float32 mono 16 kHz."""
    segs, _ = _transcribe_pipeline.transcribe(
        audio, language=WHISPER_LANGUAGE, beam_size=5, condition_on_previous_text=False)
    return " ".join(s.text.strip() for s in segs).strip()


def transcribe_segments(wav: torch.Tensor, segments) -> list[str]:
    audio = wav[0].numpy()
    return [transcribe(audio[int(a * SR):int(b * SR)]) if b - a >= MIN_TRANSCRIBE_SEC else ""
            for _, a, b in segments]


def enroll_embedding(wav: torch.Tensor):
    segments, embeddings = diarize(wav)
    if not segments:
        raise ValueError("Tidak ada suara terdeteksi di rekaman baseline")
    if not embeddings:
        raise RuntimeError("Pipeline tidak mengeluarkan speaker_embeddings di versi ini")
    talk = {}
    for label, a, b in segments:
        if label in embeddings:
            talk[label] = talk.get(label, 0.0) + (b - a)
    if not talk:
        raise RuntimeError("Embedding speaker tidak valid")
    return embeddings[max(talk, key=talk.get)], talk