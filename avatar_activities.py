from __future__ import annotations

import asyncio
import mimetypes
import os
import shutil
import tempfile
import time
from pathlib import Path

import httpx

from temporalio import activity

from avatar_common import AvatarJob, AvatarJobResult
from resource_catalog import default_catalog

BENTOML_URL = os.environ.get("BENTOML_URL", "http://localhost:3000").rstrip("/")
BENTOML_TIMEOUT_SECONDS = float(os.environ.get("BENTOML_TIMEOUT_SECONDS", "3600"))
BENTOML_ENDPOINT = f"{BENTOML_URL}/generate"

OUTPUT_KEY_PREFIX = os.environ.get("AVATAR_OUTPUT_KEY_PREFIX", "avatar_videos").strip("/")


def _guess_mime(path: Path, default: str) -> str:
    return mimetypes.guess_type(str(path))[0] or default


@activity.defn
async def generate_avatar_video(job: AvatarJob) -> AvatarJobResult:
    catalog = default_catalog()

    info = activity.info()
    work_id = info.workflow_id
    run_id = info.workflow_run_id or "run"
    object_prefix = f"{work_id}/{int(time.time())}_{run_id[:8]}"

    tmp_dir = Path(tempfile.mkdtemp(prefix="avatar_job_"))
    audio_path = tmp_dir / (Path(job.audio_key).name or "audio.wav")
    image_path = tmp_dir / (Path(job.image_key).name or "image.png")
    mp4_path = tmp_dir / "avatar_video.mp4"

    try:
        print(f"Downloading catalog assets {job.audio_key} and {job.image_key}")
        await asyncio.gather(
            asyncio.to_thread(catalog.download, job.audio_key, audio_path),
            asyncio.to_thread(catalog.download, job.image_key, image_path),
        )

        params = {
            "prompt": job.prompt,
            "resolution": job.resolution,
            "num_frames": job.num_frames,
            "num_segments": job.num_segments,
            "num_inference_steps": job.num_inference_steps,
            "text_guidance_scale": job.text_guidance_scale,
            "audio_guidance_scale": job.audio_guidance_scale,
            "ref_img_index": job.ref_img_index,
            "mask_frame_range": job.mask_frame_range,
            "crf": job.crf,
            "seed": job.seed,
        }

        print(f"Submitting avatar job to {BENTOML_ENDPOINT}")
        async with httpx.AsyncClient(timeout=BENTOML_TIMEOUT_SECONDS) as client:
            with open(audio_path, "rb") as af, open(image_path, "rb") as imf:
                resp = await client.post(
                    BENTOML_ENDPOINT,
                    files={
                        "audio": (audio_path.name, af, _guess_mime(audio_path, "audio/wav")),
                        "image": (image_path.name, imf, _guess_mime(image_path, "image/png")),
                    },
                    data={key: str(value) for key, value in params.items()},
                )
                resp.raise_for_status()
                mp4_path.write_bytes(resp.content)

        key = f"{OUTPUT_KEY_PREFIX}/{object_prefix}.mp4"
        print(f"Uploading {len(mp4_path.read_bytes())} bytes to s3://{catalog.bucket}/{key}")
        await asyncio.to_thread(catalog.put_file, key, mp4_path)

        video_url = catalog.url(key)
        print(f"Avatar video ready: {video_url}")
        return AvatarJobResult(video_url=video_url, key=key)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
