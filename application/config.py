import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Semua nilai bisa di-override lewat environment variable.
MODEL_DIR = Path(os.getenv("MODEL_DIR", ROOT / "models" / "community-1"))
WHISPER_DIR = Path(os.getenv("WHISPER_DIR", ROOT / "models" / "whisper-small"))
VOICEPRINT_DIR = Path(os.getenv("VOICEPRINT_DIR", ROOT / "voiceprints"))

WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "cpu")        # Mac M2: cpu, GPU: cuda
WHISPER_COMPUTE = os.getenv("WHISPER_COMPUTE", "int8")     # CPU: int8, GPU: float16
MIN_TRANSCRIBE_SEC = float(os.getenv("MIN_TRANSCRIBE_SEC", 0.5))   # segmen lebih pendek dari ini tidak ditranskripsi

SR = 16000
CHUNK_SEC = float(os.getenv("CHUNK_SEC", 5))
CHUNK_BYTES = int(SR * CHUNK_SEC) * 2          # int16 = 2 byte per sample

# Jarak cosine (0 = identik, 1 = tegak lurus). Belum dikalibrasi, tentukan dari data nyata.
THRESHOLD = float(os.getenv("THRESHOLD", 0.6))
MIN_SEGMENT_SEC = float(os.getenv("MIN_SEGMENT_SEC", 1.0))                          # segmen lebih pendek dari ini embedding-nya tidak stabil
MIN_ENROLL_SEC = float(os.getenv("MIN_ENROLL_SEC", 20.0))
MAX_ENROLL_SEC = float(os.getenv("MAX_ENROLL_SEC", 60.0))


# Paragraf baca untuk enrollment (~30 detik dengan tempo normal). Bisa diganti sesuai kebutuhan.
ENROLL_PARAGRAPH = (
  """
  Hello there! Today is a beautiful day, or at least that is what I keep telling myself. I woke up feeling productive, but my bed had other plans. I told myself, "Just five more minutes," and somehow, those five minutes turned into two hours. Now I am sitting here, drinking coffee, pretending to understand everything happening around me. Yesterday, I tried to cook an egg, but somehow, the egg managed to defeat me. Maybe cooking is just not my calling. Anyway, I am recording this paragraph to test a speech recognition system. So, please listen carefully, because I am putting a lot of effort into sounding like a normal human being. Thank you, and have a wonderful day!
  """
)

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")
WHISPER_LANGUAGE = "en"
WS_URL = os.getenv("WS_URL", "ws://localhost:8000")
