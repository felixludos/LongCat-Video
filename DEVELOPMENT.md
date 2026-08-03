# Local Development Guide

This guide explains how to run the LongCat-Video **avatar** serving stack locally:

1. The **BentoML HTTP service** (`service.py`) that loads the model and generates videos.
2. The **Temporal worker** (`avatar_worker.py`) that orchestrates jobs end-to-end.
3. The **MinIO (S3-compatible) object store** that the worker uses to stage inputs/outputs.
4. The **job starter** (`start_job.py`) that submits a workflow to Temporal.

You can go two ways:

- **Quick path (recommended for first runs)** — start the BentoML service and call it
  directly with `client.py`. No Temporal, no MinIO.
- **Full path** — run Temporal + MinIO, upload inputs to MinIO, start the worker, and
  submit jobs through Temporal.

---

## Architecture

```
                     ┌──────────────────────────────────────────────┐
                     │                  Temporal                    │
                     │   dev server  (localhost:7233, UI :8233)     │
                     └──────▲──────────────────────▲───────────────┘
                            │ execute_workflow     │ poll task queue
              ┌─────────────┴─────────┐   ┌────────┴──────────────┐
              │   start_job.py        │   │   avatar_worker.py    │
              │   (submits job)       │   │  ┌──────────────────┐ │
              └───────────────────────┘   │  │ AvatarVideoWorkflow│ │
                                          │  │   generate_avatar_│ │
                                          │  │   video (activity)│ │
                                          │  └────────┬─────────┘ │
                                          └───────────┼───────────┘
                                        downloads inputs, │ uploads MP4
                                        uploads output    │
                                        ┌────────┴───────────┐   ┌──────────────────────┐
                                        │ MinIO (localhost:  │   │ BentoML service      │
                                        │   9000, console    │   │ (localhost:3000,     │
                                        │   :9001)           │   │  POST /generate)     │
                                        └────────────────────┘   └──────────────────────┘
                                                                  loads weights & runs
                                                                  the avatar pipeline
```

Data flow for the full path:

1. `start_job.py` creates an `AvatarVideoWorkflow` on Temporal with MinIO object keys.
2. The worker picks it up and the `generate_avatar_video` activity runs.
3. The activity downloads the audio + image from MinIO.
4. It POSTs them to the BentoML service `POST /generate` as a multipart upload.
5. The service runs the avatar pipeline and returns an MP4.
6. The activity uploads the MP4 back to MinIO and returns its URL.

---

## Prerequisites

- **GPU with ≥ 24 GB VRAM** (an RTX 5090 works; the model is ~13.6B params and runs with
  INT8 + CPU offload by default).
- **Model weights** already downloaded:
  - `./weights/LongCat-Video` (~91 GB) — shared text encoder / VAE / tokenizer
  - `./weights/LongCat-Video-Avatar-1.5` (~70 GB) — the avatar DiT, Whisper, vocal separator
- **Python 3.10 venv** with all requirements installed. This repo uses `.venv`.
  `requirements.txt` + `requirements_avatar.txt` cover the runtime deps, and
  `temporalio`/`boto3`/`bentoml` are already installed.
- **Docker** (for the full path — Temporal and MinIO run in containers).
- **Temporal CLI** (optional but convenient — lets you run a bare-metal dev server and
  inspect workflows). Install on Linux:

  ```bash
  curl -sSf "https://temporal.download/cli/archive/latest?platform=linux&arch=amd64" -o /tmp/temporal.tar.gz
  tar -xzf /tmp/temporal.tar.gz -C /tmp
  sudo mv /tmp/temporal /usr/local/bin/
  ```

---

## Installation (one-time)

```bash
# activate the venv (this repo already has one)
source .venv/bin/activate

# make sure the heavy runtime deps are present
pip install -r requirements.txt
pip install -r requirements_avatar.txt

# install the dev/test dependency (pytest) — do NOT run `uv sync`!
#   `uv sync` would prune the manually installed torch/bentoml/etc. because
#   pyproject.toml only lists boto3 + temporalio.
pip install pytest
```

Run the unit tests (no GPU needed, ~3 s):

```bash
python -m pytest tests/ -v
```

---

## Quick path — BentoML service + direct client

### 1. Start the BentoML service

From the repo root:

```bash
source .venv/bin/activate

# defaults: AVATAR_MODEL_TYPE=avatar-v1.5, AVATAR_USE_INT8=1, AVATAR_USE_DISTILL=1
bentoml serve service.py:LongCatAvatarService --port 3000
```

Useful environment variables:

| Variable | Default | Purpose |
| --- | --- | --- |
| `AVATAR_MODEL_TYPE` | `avatar-v1.5` | `avatar-v1.5` (Whisper) or `avatar-v1.0` (wav2vec2) |
| `AVATAR_USE_INT8` | `1` | Load the INT8-quantized DiT (much lower VRAM) |
| `AVATAR_USE_DISTILL` | `1` | Use distillation sampling (fewer steps, faster) |
| `AVATAR_BASE_DIR` | `./weights/LongCat-Video` | Shared text-encoder/VAE/tokenizer weights |
| `AVATAR_CHECKPOINT_DIR` | `./weights/LongCat-Video-Avatar-1.5` | Avatar checkpoint directory |

Notes:

- The service **starts and leaves the process idle** until the first request, but it does
  load the full pipeline in `__init__`. Watch the log for
  `[INFO] Avatar model loaded and ready.` before sending anything heavy.
- Because `traffic={"timeout": 1800}`, a single generation is allowed up to 30 minutes.
  The default client timeout is 1 hour (`timeout=3600` in `client.py`).
- The service serializes jobs with a lock (`self._lock`), so concurrent requests queue up.

### 2. Call it directly (simple test)

The repo ships sample assets under `assets/avatar/single/`. From a **second terminal**:

```bash
source .venv/bin/activate

python client.py \
  --audio assets/avatar/single/man.mp3 \
  --image assets/avatar/single/man.png \
  --prompt "A western man stands on stage under dramatic lighting, holding a microphone close to their mouth. Wearing a vibrant red jacket with gold embroidery, the singer is speaking while smoke swirls around them, creating a dynamic and atmospheric scene." \
  --resolution 480p \
  --output avatar_output.mp4
```

If the service is listening, you should eventually see:

```
Saved avatar video to avatar_output.mp4 (<size> bytes)
```

Optional knobs:

```bash
--num-frames 93          # frames per segment; must satisfy (n-1) % 4 == 0 (49, 93, 137, ...)
--num-segments 0         # 0 = auto-computed from audio duration
--num-inference-steps 8  # 8 recommended with distill
--text-guidance-scale 1.0 --audio-guidance-scale 1.0
--crf 15 --seed 42
```

**This is the fastest way to verify the model works.** If this works, skip straight to
the troubleshooting section if you hit problems on the full path later.

---

## Full path — Temporal + MinIO + worker

### 3. Start Temporal and MinIO (Docker)

The repo includes `docker-compose.dev.yml` with a lightweight Temporal dev server and a
MinIO server:

```bash
docker compose -f docker-compose.dev.yml up -d
```

This starts:

- **Temporal** on `localhost:7233` (gRPC) with the Web UI on `http://localhost:8233`.
- **MinIO** API on `http://localhost:9000` and the console on `http://localhost:9001`
  (login `minioadmin` / `minioadmin`).

Alternative — Temporal via the CLI binary instead of Docker:

```bash
temporal server start-dev --db-filename /tmp/temporal.db   # UI: http://localhost:8233
```

> **No `docker compose` plugin?** Run the two containers with plain `docker run`:
>
> ```bash
> docker run -d --name longcat-temporal -p 7233:7233 -p 8233:8233 \
>   temporalio/temporal:latest server start-dev --ip 0.0.0.0 --ui-ip 0.0.0.0
>
> docker run -d --name longcat-minio -p 9000:9000 -p 9001:9001 \
>   -e MINIO_ROOT_USER=minioadmin -e MINIO_ROOT_PASSWORD=minioadmin \
>   minio/minio:latest server /data --console-address ":9001"
> ```

### 4. Create a bucket and upload the sample inputs

```bash
source .venv/bin/activate
```

```python
# upload_assets.py
import boto3

s3 = boto3.client(
    "s3",
    endpoint_url="http://localhost:9000",
    aws_access_key_id="minioadmin",
    aws_secret_access_key="minioadmin",
    region_name="us-east-1",
)

bucket = "avatar-bucket"
s3.create_bucket(Bucket=bucket)

s3.upload_file("assets/avatar/single/man.mp3", bucket, "man.mp3")
s3.upload_file("assets/avatar/single/man.png", bucket, "man.png")
print("uploaded")
```

or, with the `mc` client:

```bash
mc alias set local http://localhost:9000 minioadmin minioadmin
mc mb local/avatar-bucket
mc cp assets/avatar/single/man.mp3 local/avatar-bucket/
mc cp assets/avatar/single/man.png local/avatar-bucket/
```

### 5. Start the Temporal worker

The worker needs to know where Temporal, MinIO, and the BentoML service live:

```bash
source .venv/bin/activate

export TEMPORAL_ADDRESS="localhost:7233"
export TEMPORAL_NAMESPACE="default"
export TEMPORAL_TASK_QUEUE="avatar-jobs"

export S3_ENDPOINT_URL="http://localhost:9000"
export S3_ACCESS_KEY_ID="minioadmin"
export S3_SECRET_ACCESS_KEY="minioadmin"
export S3_REGION="us-east-1"
export S3_BUCKET="avatar-bucket"
export AVATAR_OUTPUT_KEY_PREFIX="avatar_videos"

export BENTOML_URL="http://localhost:3000"

python avatar_worker.py
```

You should see:

```
Avatar Temporal worker listening on task queue 'avatar-jobs' (address=localhost:7233, namespace=default)
```

Keep this terminal running.

### 6. Submit a job

From a third terminal:

```bash
source .venv/bin/activate

python start_job.py \
  --audio-key man.mp3 \
  --image-key man.png \
  --prompt "A western man stands on stage under dramatic lighting, holding a microphone close to their mouth. Wearing a vibrant red jacket with gold embroidery, the singer is speaking while smoke swirls around them, creating a dynamic and atmospheric scene." \
  --bucket avatar-bucket
```

If the BentoML service is still running, the worker will:

1. print `Downloading s3://avatar-bucket/man.mp3 ...`
2. print `Submitting avatar job to http://localhost:3000/generate`
3. wait (this is the slow part — GPU generation)
4. print `Avatar video ready: http://localhost:9000/avatar-bucket/avatar_videos/...`

and `start_job.py` will exit with:

```
Video URL: http://localhost:9000/avatar-bucket/avatar_videos/<workflow_id>/<ts>_<run>.mp4
Object   : s3://avatar-bucket/avatar_videos/...
```

### 7. Verify the result

- Download the MP4 from MinIO:
  ```bash
  mc cp "local/avatar-bucket/avatar_videos/<workflow_id>/<name>.mp4" ./result.mp4
  ```
  or open the `video_url` in a browser (MinIO serves objects via GET).
- Inspect the workflow in the Temporal UI: `http://localhost:8233` → search the workflow
  ID (printed by `start_job.py`). You can see each activity and its retries/errors.
- Check MinIO console `http://localhost:9001` → bucket `avatar-bucket` →
  `avatar_videos/`.

---

## Running the unit tests

```bash
source .venv/bin/activate
python -m pytest tests/ -v
```

The suite (`tests/test_bentoml_service.py`) is intentionally dependency-light and needs
**no GPU or weights**. It covers:

- The BentoML service definition (name, registered `generate` API, input schema, MP4 output).
- The pure helper functions extracted from `service.py` (`resolve_model_meta`,
  `normalize_num_frames`, `resolution_to_size`, `auto_calc_num_segments`).
- `client.py` CLI defaults and the `AvatarJob` dataclass defaults.

---

## Troubleshooting

### The service never says "Avatar model loaded and ready"

- Check you are using the venv: `which python` should point into `.venv/`.
- Check the weights exist: `ls ./weights/LongCat-Video ./weights/LongCat-Video-Avatar-1.5`.
- Watch the logs for the actual error (commonly a missing weight file, a
  `flash_attn`/CUDA build mismatch, or an OOM). If you see an OOM, set
  `AVATAR_USE_INT8=1` (default) and/or use `--resolution 480p` in the client.

### `client.py` fails with a connection error

- Is `bentoml serve` running in another terminal? Default endpoint is
  `http://localhost:3000` (override with `BENTOML_URL` or `--server`).
- Is the GPU machine reachable if serving remotely? The client accepts
  `--server http://<host>:<port>`.

### The Temporal worker starts but never picks up a task

- Confirm the task queue name matches: worker default `avatar-jobs`, `start_job.py`
  default `avatar-jobs` (override with `TEMPORAL_TASK_QUEUE`).
- Confirm the worker's `TEMPORAL_ADDRESS` matches the running dev server.
- In the Temporal UI (`:8233`) the workflow should exist; if it is stuck in `Running`
  with no worker, that is the symptom of a queue mismatch.

### The activity fails with an S3 error

- Verify `S3_ENDPOINT_URL`, `S3_ACCESS_KEY_ID`, `S3_SECRET_ACCESS_KEY`, `S3_REGION` are
  exported in the worker's shell.
- Verify the bucket exists and the object keys are correct (the `--audio-key` /
  `--image-key` are **relative to the bucket**, not filesystem paths).
- MinIO creds default to `minioadmin`/`minioadmin` from `docker-compose.dev.yml`.

### `uv` is used in this project — why do you say not to `uv sync`?

`pyproject.toml` only declares `boto3` + `temporalio`. The heavy runtime deps (torch,
bentoml, transformers, diffusers, …) were installed into `.venv` manually. Running
`uv sync` would reconcile the lockfile and **remove those packages**. Use
`pip install pytest` (or `uv pip install pytest`) instead. If you later convert the
project to a full `uv`-managed environment, update `pyproject.toml` to list all runtime
deps and re-lock.

### The workflow keeps retrying / failing after retries

The workflow uses `RetryPolicy(maximum_attempts=3)` and a 2-hour
`start_to_close_timeout`. Transient errors (e.g. the BentoML service still loading) will
be retried automatically. Check the activity failure reason in the Temporal UI for the
root cause.

---

## Reference

| Component | Entry point | Port(s) |
| --- | --- | --- |
| BentoML avatar service | `service.py:LongCatAvatarService` | `3000` |
| Temporal worker | `avatar_worker.py` | (polling) |
| Job starter | `start_job.py` | (gRPC `7233`) |
| Temporal dev server | `temporal server start-dev` / `docker-compose.dev.yml` | `7233` (UI `8233`) |
| MinIO | `docker-compose.dev.yml` | `9000` (console `9001`) |
| Unit tests | `tests/test_bentoml_service.py` | — |
