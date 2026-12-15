import threading
import uuid

import chromadb

from config import THRESHOLD, VOICEPRINT_DIR

_lock = threading.Lock()
_client = chromadb.PersistentClient(path=str(VOICEPRINT_DIR))
_col = _client.get_or_create_collection(
    "speakers",
    configuration={"hnsw": {"space": "cosine"}},   # jarak cosine (dicek di chromadb 1.5.9)
)


def enroll(name: str, embedding) -> str:
    """Simpan satu sampel voiceprint. Satu nama boleh punya banyak sampel."""
    sample_id = f"{name}_{uuid.uuid4().hex[:8]}"
    with _lock:
        _col.add(ids=[sample_id], embeddings=[list(map(float, embedding))], metadatas=[{"name": name}])
    return sample_id


def identify(embedding, threshold: float = THRESHOLD):
    """Return (nama atau 'Unknown', jarak cosine ke sampel terdekat)."""
    with _lock:
        if _col.count() == 0:
            return "Unknown", None
        res = _col.query(query_embeddings=[list(map(float, embedding))], n_results=1)
    distance = res["distances"][0][0]
    name = res["metadatas"][0][0]["name"]
    return (name if distance <= threshold else "Unknown"), distance


def list_speakers() -> dict:
    """{nama: jumlah sampel}"""
    counts = {}
    with _lock:
        metadatas = _col.get(include=["metadatas"])["metadatas"]
    for meta in metadatas:
        counts[meta["name"]] = counts.get(meta["name"], 0) + 1
    return counts


def delete(name: str) -> int:
    """Hapus semua voiceprint milik nama itu. Return jumlah yang dihapus."""
    with _lock:
        ids = _col.get(where={"name": name})["ids"]
        if ids:
            _col.delete(ids=ids)
    return len(ids)
