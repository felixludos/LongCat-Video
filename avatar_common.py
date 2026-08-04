from __future__ import annotations

from dataclasses import dataclass


@dataclass
class AvatarJob:
    """A single avatar-video generation job.

    Inputs are resource catalog object keys (content-addressed assets stored in
    MinIO by their SHA-256 hash). The Temporal worker downloads them, submits
    them to the BentoML avatar service and uploads the resulting video back to
    MinIO.
    """

    audio_key: str
    image_key: str
    prompt: str
    resolution: str = "480p"
    num_frames: int = 93
    num_segments: int = 0
    num_inference_steps: int = 8
    text_guidance_scale: float = 1.0
    audio_guidance_scale: float = 1.0
    ref_img_index: int = 10
    mask_frame_range: int = 3
    crf: int = 15
    seed: int = 42


@dataclass
class AvatarJobResult:
    """Result of an avatar-video job.

    The generated MP4 is stored in MinIO under ``key`` and reachable at
    ``video_url``.
    """

    video_url: str
    key: str
    frames: int = 0
    duration_seconds: float = 0.0
