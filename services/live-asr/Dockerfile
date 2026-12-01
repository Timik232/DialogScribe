# Live ASR sidecar, CPU dev image. Build context = repository root.
# Weights are never fetched at runtime: mount the gigaam cache read-only at
# /models/gigaam (v4_rnnt.ckpt + v4_rnnt_{raw,e2e}_tokenizer.model).
FROM python:3.12-slim AS build
RUN apt-get update \
    && apt-get install -y --no-install-recommends git build-essential \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY services/live-asr/requirements.txt .
# Package index used inside the image build. Defaults to the LAN devpi mirror so builds reuse its
# wheel cache; the pipeline's PIP_INDEX_URL never reaches `docker build` without an explicit ARG.
# Outside the LAN pass --build-arg PIP_INDEX_URL=https://pypi.org/simple
# pip ignores a plain-HTTP index unless its host is trusted, hence the second ARG.
ARG PIP_INDEX_URL=http://192.168.1.48:3141/root/pypi/+simple/
ARG PIP_TRUSTED_HOST=192.168.1.48
# devpi serves a not-yet-mirrored wheel only after mirroring it in full (up to ~20 min for the large CUDA wheels at ~1 MB/s); pip's defaults (15 s x 5) would abort a cold download.
RUN pip install --no-cache-dir --prefix=/install \
    --index-url "${PIP_INDEX_URL}" --trusted-host "${PIP_TRUSTED_HOST}" \
    --timeout 1800 --retries 3 \
    --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

FROM python:3.12-slim
RUN useradd --uid 10001 --create-home sidecar
COPY --from=build /install /usr/local
COPY services/live-asr/live_asr /opt/live-asr/live_asr
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/opt/live-asr \
    LIVE_ASR_CACHE_DIR=/models/gigaam \
    LIVE_ASR_DEVICE=cpu \
    LIVE_ASR_TORCH_THREADS=2 \
    HF_HUB_OFFLINE=1 \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=2
USER sidecar
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=3s --start-period=600s --retries=3 \
    CMD python -c "import sys,urllib.request; opener = urllib.request.build_opener(urllib.request.ProxyHandler({})); sys.exit(0 if opener.open('http://127.0.0.1:8080/healthz', timeout=2).status == 200 else 1)"
CMD ["python", "-m", "live_asr.asgi"]
