from __future__ import annotations

import argparse
import os
from pathlib import Path

import bentoml


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Submit an avatar-video job directly to the BentoML service using local files."
    )
    parser.add_argument("--audio", required=True, help="Path to the audio clip")
    parser.add_argument("--image", required=True, help="Path to the avatar image")
    parser.add_argument("--prompt", required=True, help="Text prompt describing the character/scene")
    parser.add_argument("--output", default="avatar_output.mp4", help="Where to save the MP4")
    parser.add_argument(
        "--server", default=os.environ.get("BENTOML_URL", "http://localhost:3000")
    )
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
    return parser


def main() -> None:
    args = build_parser().parse_args()

    audio = Path(args.audio)
    image = Path(args.image)
    if not audio.exists() or not image.exists():
        raise SystemExit(f"Input files not found: {audio} / {image}")

    with bentoml.SyncHTTPClient(args.server, timeout=3600) as client:
        video = client.generate(
            audio=audio,
            image=image,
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

    out = Path(args.output)
    out.write_bytes(video)
    print(f"Saved avatar video to {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
