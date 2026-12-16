FROM python:3.11-slim-bookworm AS base
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1
WORKDIR /app/application
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libsndfile1 libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home app

FROM base AS gui
RUN pip install "streamlit>=1.40,<2" "websockets>=13,<18"
COPY application/gui.py application/config.py ./
USER app
EXPOSE 8501
CMD ["streamlit", "run", "gui.py", "--server.address=0.0.0.0", "--server.headless=true"]

FROM base AS api
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0 torchaudio==2.11.0
RUN pip install torch==2.11.0 torchaudio==2.11.0 torchcodec==0.11.1 pyannote.audio==4.2.0 \
    faster-whisper==1.2.1 chromadb==1.5.9 fastapi "uvicorn[standard]" soxr numpy \
    && pip check
# Paket TorchCodec dari PyPI untuk ARM64 membutuhkan CUDA.
RUN pip install --force-reinstall --no-deps --index-url https://download.pytorch.org/whl/cpu torchcodec==0.13.0 \
    && pip check && python -c "import torchcodec"
RUN install -d -o app -g app /app/voiceprints
COPY application/*.py ./
USER app
EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
