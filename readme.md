# Speech Rec: Speaker Identification + Transcription

Aplikasi yang mengenali **siapa yang bicara** dan mentranskripsi **apa yang dikatakan** dari audio, lewat WebSocket.

Setiap orang mendaftar dulu dengan membaca satu paragraf (baseline). Suaranya disimpan sebagai voiceprint di ChromaDB. Saat audio masuk, server memisahkan pembicara, mencocokkan tiap suara ke voiceprint yang tersimpan, lalu mentranskripsi ucapannya dengan Whisper.

## Model dari Hugging Face

Semua model diunduh sekali ke folder lokal. Setelah itu inference berjalan tanpa menghubungi Hugging Face (`HF_HUB_OFFLINE=1` diset di `pipeline.py`).

| Fungsi | Model | Lisensi | Folder lokal |
|---|---|---|---|
| Diarization + embedding speaker | [`pyannote/speaker-diarization-community-1`](https://huggingface.co/pyannote/speaker-diarization-community-1) | CC-BY-4.0 (cek model card) | `models/community-1` |
| Transkripsi (format CTranslate2) | [`Systran/faster-whisper-small`](https://huggingface.co/Systran/faster-whisper-small) | MIT | `models/whisper-small` |

Catatan:
- `community-1` adalah model **gated**. Buka halaman modelnya, setujui persyaratannya dengan akun Hugging Face kamu, lalu login dengan token sebelum mengunduh.
- Whisper dipakai lewat `faster-whisper`, jadi yang diunduh harus repo berformat CTranslate2 (`Systran/faster-whisper-*`), bukan `openai/whisper-*` yang berformat PyTorch.

## Struktur proyek

```
speech-rec/
  application/
    main.py        # FastAPI + WebSocket
    pipeline.py    # diarization (pyannote) + transkripsi (faster-whisper)
    store.py       # voiceprint di ChromaDB
    config.py      # semua pengaturan
    gui.py         # GUI Streamlit
  models/
    community-1/
    whisper-small/
  voiceprints/     # data ChromaDB (dibuat otomatis)
```

## Instalasi

Butuh Python 3.10 atau lebih baru dan `ffmpeg` (dipakai GUI untuk membaca file audio).

```bash
python -m venv .venv
source .venv/bin/activate

pip install pyannote.audio faster-whisper chromadb fastapi "uvicorn[standard]" \
            soxr numpy websockets streamlit

brew install ffmpeg      # macOS. Linux: sudo apt install ffmpeg
```

Gunakan versi `pyannote.audio` yang didukung model `community-1` (lihat model card). Konfigurasi ChromaDB di `store.py` dicek pada versi 1.5.9.

## Mengunduh model

```bash
pip install -U huggingface_hub
hf auth login            # tempel token dari huggingface.co/settings/tokens

hf download pyannote/speaker-diarization-community-1 --local-dir ./models/community-1
hf download Systran/faster-whisper-small            --local-dir ./models/whisper-small
```

Pastikan `./models/whisper-small` berisi `config.json`, `model.bin`, `tokenizer.json`, dan file vocabulary.

Ukuran Whisper lain (`base`, `medium`, `large-v3`) tersedia di `Systran/faster-whisper-<ukuran>`. Arahkan `WHISPER_DIR` ke foldernya.

## Menjalankan dengan Docker Compose (CPU)

Siapkan Docker Compose v2 dan unduh kedua model sesuai langkah di atas.
Untuk Docker, instalasi dependensi aplikasi di komputer lokal bisa dilewati.
Pastikan folder `models/community-1/` dan `models/whisper-small/` sudah terisi.
Jalankan dari root proyek:

```bash
docker compose up --build
```

Buka [GUI Streamlit](http://localhost:8501) setelah [API](http://localhost:8000/speakers)
siap. Biarkan URL WebSocket di GUI tetap `ws://api:8000` karena Streamlit
menghubungi API dari dalam jaringan Docker.

Container membaca model lokal dalam mode baca saja. Data pendaftaran suara
tersimpan di volume Docker `voiceprints`, terpisah dari folder lokal `voiceprints/`.
Gunakan `docker compose down` untuk menghentikan aplikasi tanpa menghapus volume.

## Menjalankan tanpa Docker

Server (dari folder `application/`):

```bash
cd application
uvicorn main:app --port 8000
```

GUI (dari root proyek, server harus sudah jalan):

```bash
streamlit run application/gui.py
```

Di GUI: tab **Daftar** untuk mendaftarkan suara (baca paragraf, centang persetujuan), tab **Kenali** untuk mengenali dan mentranskripsi rekaman.

## API

| Endpoint | Fungsi |
|---|---|
| `WS /ws` | Streaming per chunk (`CHUNK_SEC` detik) |
| `WS /ws/enroll` | Daftarkan voiceprint dari satu rekaman |
| `WS /ws/identify` | Kenali dan transkripsi satu rekaman utuh |
| `GET /speakers` | Daftar nama dan jumlah sampel |
| `DELETE /speakers/{name}` | Hapus semua voiceprint milik nama itu |
| `GET /enroll/paragraph` | Paragraf baca dan durasi minimum |

Audio selalu berupa **PCM int16** (bytes mentah).

**`/ws/enroll`**

1. Kirim pesan teks JSON: `{"name": "Budi", "consent": true, "sample_rate": 44100, "channels": 1, "format": "int16"}`
2. Kirim frame audio (binary).
3. Kirim `{"type": "end"}`.
4. Terima `{"status": "ok", "name": "Budi", "duration": 28.4, "multiple_speakers": false}`, atau `{"status": "error", "error": "..."}`.

**`/ws/identify`**

1. Kirim pesan teks JSON: `{"threshold": 0.6, "sample_rate": 16000, "channels": 1, "format": "int16"}`
2. Kirim frame audio, lalu `{"type": "end"}`.
3. Terima:

```json
{"status": "ok", "segments": [
  {"speaker": "Budi", "distance": 0.31, "label": "SPEAKER_00",
   "start": 0.4, "end": 3.2, "text": "halo semua"}
]}
```

`speaker` bernilai `Unknown` kalau jarak cosine melewati threshold. `label` hanya penanda internal dan tidak konsisten antar panggilan.

**`/ws`**

Tanpa pesan pembuka. Client mengirim PCM int16 mono 16 kHz, dan server membalas satu daftar segmen untuk setiap `CHUNK_SEC` detik audio. Timestamp sudah ditambah offset dari awal sesi.

## Konfigurasi

Semua bisa diubah lewat environment variable (lihat `config.py`).

| Variabel | Default | Fungsi |
|---|---|---|
| `MODEL_DIR` | `models/community-1` | Folder model diarization |
| `WHISPER_DIR` | `models/whisper-small` | Folder model Whisper |
| `VOICEPRINT_DIR` | `voiceprints` | Folder data ChromaDB |
| `WHISPER_DEVICE` | `cpu` | `cpu` atau `cuda` |
| `WHISPER_COMPUTE` | `int8` | CPU: `int8`, GPU: `float16` |
| `CHUNK_SEC` | `5` | Panjang chunk untuk `/ws` |
| `THRESHOLD` | `0.6` | Batas jarak cosine untuk `Unknown` |
| `MIN_ENROLL_SEC` | `20` | Durasi minimum rekaman baseline |
| `MAX_ENROLL_SEC` | `60` | Durasi maksimum rekaman baseline |
| `WS_URL` | `ws://localhost:8000` | Alamat server untuk GUI |

Contoh di server GPU NVIDIA:

```bash
WHISPER_DEVICE=cuda WHISPER_COMPUTE=float16 uvicorn main:app --port 8000
```

## Cara kerja

1. **Enrollment**: rekaman baseline diproses pyannote, lalu embedding speaker yang paling lama bicara disimpan ke ChromaDB (jarak cosine).
2. **Identifikasi**: audio dipisah per pembicara oleh pyannote. Embedding tiap pembicara dicocokkan ke voiceprint terdekat. Jarak di atas `THRESHOLD` berarti `Unknown`.
3. **Transkripsi**: tiap segmen diproses faster-whisper dalam Bahasa Indonesia.
4. Model hanya dipakai satu pekerjaan sekali jalan (`model_lock`).

## Keterbatasan

- `THRESHOLD` belum dikalibrasi. Tentukan dari rekaman nyata dengan membandingkan jarak orang yang sama dan orang yang berbeda.
- Pada `/ws`, tiap chunk diproses sendiri-sendiri. Ucapan yang terpotong di batas chunk tercatat sebagai dua segmen.
- `/ws` belum meresample, jadi client harus mengirim 16 kHz mono int16.
- Dua orang yang bicara bersamaan tidak ditangani dengan baik.
- Belum ada autentikasi di endpoint mana pun.
- Segmen yang sangat pendek bisa menghasilkan embedding atau transkripsi yang kurang akurat.


## Atribusi dan lisensi

Proyek ini memakai karya pihak lain. Cek model card masing-masing untuk ketentuan terbaru dan format sitasi.

- **pyannote.audio** dan model `pyannote/speaker-diarization-community-1`: tim pyannote (CC-BY-4.0, wajib mencantumkan atribusi).
- **Whisper**: OpenAI (MIT). Konversi CTranslate2 oleh SYSTRAN (`Systran/faster-whisper-small`, MIT).
- **faster-whisper** dan **CTranslate2**: SYSTRAN dan OpenNMT.
- **ChromaDB**: vector database untuk voiceprint.
