from __future__ import annotations

import argparse
import asyncio
import os
import time
from pathlib import Path

from temporalio.client import Client

from avatar_common import AvatarJob
from avatar_workflows import AvatarVideoWorkflow
from resource_catalog import default_catalog


def _required_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise SystemExit(f"Missing required env var: {name}")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Start an avatar-video job on Temporal. Local inputs are uploaded to "
        "the resource catalog (MinIO) by content hash."
    )
    parser.add_argument("--audio", required=True, type=Path, help="Path to the audio clip")
    parser.add_argument("--image", required=True, type=Path, help="Path to the avatar image")
    parser.add_argument("--prompt", required=True, help="Text prompt describing the character/scene")
    parser.add_argument("--resolution", default="480p", choices=["480p", "720p"])
    parser.add_argument("--num-frames", type=int, default=93)
    parser.add_argument("--num-segments", type=int, default=0)
    parser.add_argument("--num-inference-steps", type=int, default=8)
    parser.add_argument("--text-guidance-scale", type=float, default=1.0)
    parser.add_argument("--audio-guidance-scale", type=float, default=1.0)
    parser.add_argument("--ref-img-index", type=int, default=10)
    parser.add_argument("--mask-frame-range", type=int, default=3)
    parser.add_argument("--crf", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workflow-id", default=None)
    parser.add_argument(
        "--address", default=None, help="Temporal address (defaults to $TEMPORAL_ADDRESS)"
    )
    parser.add_argument(
        "--namespace", default=os.environ.get("TEMPORAL_NAMESPACE", "default")
    )
    parser.add_argument(
        "--task-queue", default=os.environ.get("TEMPORAL_TASK_QUEUE", "avatar-jobs")
    )
    return parser


async def main() -> None:
    args = build_parser().parse_args()

    for path in (args.audio, args.image):
        if not path.is_file():
            raise SystemExit(f"Input file not found: {path}")

    catalog = default_catalog()
    audio_key = catalog.store_file(args.audio)
    image_key = catalog.store_file(args.image)
    print(f"Stored audio in catalog: {catalog.bucket}/{audio_key}")
    print(f"Stored image in catalog: {catalog.bucket}/{image_key}")

    job = AvatarJob(
        audio_key=audio_key,
        image_key=image_key,
        prompt=args.prompt,
        resolution=args.resolution,
        num_frames=args.num_frames,
        num_segments=args.num_segments,
        num_inference_steps=args.num_inference_steps,
        text_guidance_scale=args.text_guidance_scale,
        audio_guidance_scale=args.audio_guidance_scale,
        ref_img_index=args.ref_img_index,
        mask_frame_range=args.mask_frame_range,
        crf=args.crf,
        seed=args.seed,
    )

    workflow_id = args.workflow_id or f"avatar-{audio_key.replace('/', '_')}-{int(time.time())}"

    address = args.address or _required_env("TEMPORAL_ADDRESS")
    client = await Client.connect(address, namespace=args.namespace)
    print(
        f"Starting AvatarVideoWorkflow id={workflow_id} on task queue {args.task_queue!r} "
        f"audio={job.audio_key} image={job.image_key}"
    )
    result = await client.execute_workflow(
        AvatarVideoWorkflow.run,
        job,
        id=workflow_id,
        task_queue=args.task_queue,
    )
    print(f"Video URL: {result.video_url}")
    print(f"Object   : {result.key}")


if __name__ == "__main__":
    asyncio.run(main())
