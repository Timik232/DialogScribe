# live-asr sidecar

Private native streaming ASR (gigaam `v4_rnnt`, frozen runtime) behind one
WebSocket. One model, one inference worker thread, at most two source streams.
No audio or recognised text is ever logged, written to disk or sent anywhere
else than the owning socket.

## Wire contract

- `GET /healthz` → `200 {"ready": true}` once the model is warm and no inference
  is stalled; `503 {"ready": false}` during warm-up, while a stalled inference
  occupies the worker, and while the process is exiting.
- `WS /internal/v1/stream` — one connection = one source stream.
  - On open: `{"type":"ready","stream_id":"<uuid4>"}`, or
    `{"type":"refused","reason":"capacity"}` + close `4429` (not ready, or two
    streams already open).
  - Client → server binary: raw PCM16LE mono 16 kHz, even length, 2..3200 bytes.
  - Server → client text: `{"type":"delta","words":[{"n":<int>,"text":<str>,
    "start":<float>,"end":<float>}]}`. `n` is a per-connection counter starting
    at 0 that continues across internal decoder resets; times are seconds of
    accepted audio since open; `end` never exceeds accepted audio; empty word
    lists are never sent.
  - Client → server text `{"type":"flush"}`: remaining deltas, then
    `{"type":"done","samples":<int>,"words":<int>}` and close `1000`.
  - Client → server text `{"type":"ping"}`: reservation keepalive. It resets
    the idle deadline exactly like a PCM frame, draws no response, feeds nothing
    to the recognizer and changes no word or sample accounting.
  - Errors: `{"type":"error","code":...}` then close `4413`:
    `bad_frame` (odd length, >3200 bytes, empty, any text that is not flush
    or ping),
    `idle` (no PCM or ping frame for 120 s), `provider_error` (upstream exception),
    `inference_timeout` (an inference exceeded 5 s: every open stream fails,
    queued work is discarded, late output is suppressed and new streams are
    refused until the worker returns; if it has not returned after a further
    5 s the watchdog exits the process with code 70).
    The model warm-up (load) is not bounded by the inference timeout: readiness
    stays 503 until the load completes, however long it takes.
  - Closing without flush simply releases the stream slot.
- Shutdown (`SIGTERM`): open streams are closed with code `1012` (service
  restart), their slots are released before the close handshake, and uvicorn's
  graceful-shutdown timeout is 5 s so `docker stop` never ends in `SIGKILL`.

Decoder epochs are reset inside the connection (invisible on the wire except
through `n` and time): after 2 s of trailing silence once a word exists
(160-sample RMS grid, 300 ms window, −50 dBFS) or at exactly 120 s of audio.
The packet is split at the exact reset sample; nothing is replayed.

## Environment

| Variable | Default | Meaning |
| --- | --- | --- |
| `LIVE_ASR_CACHE_DIR` | `~/.cache/gigaam` | Read-only model cache; weights are never downloaded at runtime |
| `LIVE_ASR_MODEL_NAME` | `v4_rnnt` | gigaam model name |
| `LIVE_ASR_CONTEXT_MS` | `320` | Shared `future_context_ms`; never mix contexts on one model |
| `LIVE_ASR_DEVICE` | `cpu` | `cpu` (GPU variant is a separate image) |
| `LIVE_ASR_TORCH_THREADS` | `2` | Intra-op torch threads |
| `LIVE_ASR_HOST` / `LIVE_ASR_PORT` | `0.0.0.0` / `8080` | Bind address |
| `LIVE_ASR_LOG_LEVEL` | `INFO` | Python log level |

## Run

```sh
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r services/live-asr/requirements.txt
PYTHONPATH=services/live-asr LIVE_ASR_CACHE_DIR=~/.cache/gigaam \
  HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 python -m live_asr.asgi
```

Docker (build context = repository root, cache mounted read-only):

```sh
docker build -f services/live-asr/Dockerfile -t live-asr:cpu .
docker run --rm -p 8080:8080 -v ~/.cache/gigaam:/models/gigaam:ro live-asr:cpu
```

The image installs its Python packages through the LAN devpi mirror by default
(`ARG PIP_INDEX_URL` in the Dockerfile), so the build above works as is in the
LAN. Outside the LAN pass the public index:

```sh
docker build -f services/live-asr/Dockerfile --build-arg PIP_INDEX_URL=https://pypi.org/simple -t live-asr:cpu .
```

## GPU variant (unverified until built by Jenkins)

`Dockerfile.gpu` is the Arch staging image: the same application code, non-root
user and `/healthz` HEALTHCHECK as the CPU image; only the torch wheels
(`+cu126` via `--extra-index-url https://download.pytorch.org/whl/cu126`,
NVIDIA driver ≥ 560) and `LIVE_ASR_DEVICE=cuda` differ. cu126 is the CUDA build
that exists for the pinned torch line on the PyTorch index (torch 2.12.0 cp312
ships cu126 and cu130; there is no cu124/cu128/cu129 wheel). It has never been
built: nothing in this section is verified until Jenkins builds it and the
digest is pinned through a reviewed PR.

- Build: Jenkins `image-builder` only, never a workstation or Arch
  `docker build`/`docker push`; the job needs no change. Both `CONTEXT` and
  `DOCKERFILE` are resolved relative to the source root, and this Dockerfile
  needs the repository root as its context, so: `SOURCE=git`,
  `GIT_URL=https://github.com/Timik232/DialogScribe.git`,
  `GIT_REF=ci-<sha8>` (annotated tag on the release commit), `CONTEXT=.`,
  `DOCKERFILE=services/live-asr/Dockerfile.gpu`,
  `IMAGE=dialogscribe-live-asr`, `TAG=gpu-<sha8>`, pushing
  `192.168.1.47:7002/dialogscribe-live-asr:gpu-<sha8>`.
- Pin: set the pushed digest in the Arch `.env` as
  `LIVE_ASR_IMAGE=192.168.1.47:7002/dialogscribe-live-asr@sha256:<digest>`
  (never a tag), then start with the `live-asr` Compose profile.
- Unverified until that build: cu126 wheel resolution through the Jenkins pip
  mirror, the wheel set against the Arch driver, first model load inside the
  600 s `start_period`.
- Run: the `live-asr` profile in `docker-compose.yaml`: internal-only network
  shared with `dialogscribe-web`, no host port, read-only `LIVE_ASR_CACHE_DIR`,
  one GPU by the reviewed `LIVE_ASR_GPU_UUID`, CPU/RAM limits `LIVE_ASR_CPUS`
  and `LIVE_ASR_MEMORY`. Not started on Arch without an explicit go.

## Tests

`tests/test_live_asr_sidecar.py` runs in the default CI test run without torch
or gigaam: a scripted recognizer is injected through the `Recognizer` protocol.
