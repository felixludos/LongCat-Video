from __future__ import annotations

import math
import os
import random
import shutil
import threading
import time
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import PIL.Image
import torch
import torch.distributed as dist

import bentoml
from bentoml.validators import ContentType
from pydantic import Field

from transformers import AutoTokenizer, UMT5EncoderModel
from diffusers.utils import load_image
import librosa

from longcat_video.pipeline_longcat_video_avatar import LongCatVideoAvatarPipeline
from longcat_video.modules.scheduling_flow_match_euler_discrete import FlowMatchEulerDiscreteScheduler
from longcat_video.modules.autoencoder_kl_wan import AutoencoderKLWan
from longcat_video.modules.avatar.longcat_video_dit_avatar import LongCatVideoAvatarTransformer3DModel
from longcat_video.modules.quantization import load_quantized_dit
from longcat_video.context_parallel import context_parallel_util
from longcat_video.audio_process import get_audio_encoder, get_audio_feature_extractor
from longcat_video.audio_process.torch_utils import save_video_ffmpeg
from audio_separator.separator import Separator

REPO_DIR = Path(__file__).resolve().parent
DEFAULT_BASE_DIR = REPO_DIR / "weights" / "LongCat-Video"
DEFAULT_CHECKPOINT_DIR = REPO_DIR / "weights" / "LongCat-Video-Avatar-1.5"

MODEL_TYPE = os.environ.get("AVATAR_MODEL_TYPE", "avatar-v1.5")
USE_INT8 = os.environ.get("AVATAR_USE_INT8", "1") == "1"
USE_DISTILL = os.environ.get("AVATAR_USE_DISTILL", "1") == "1"
USE_CPU_OFFLOAD = os.environ.get("AVATAR_USE_CPU_OFFLOAD", "1") == "1"
REQUEST_TIMEOUT_SECONDS = int(os.environ.get("AVATAR_REQUEST_TIMEOUT_SECONDS", "7200"))

NUM_COND_FRAMES = 13


def resolve_model_meta(model_type: str) -> tuple[int, int]:
    """Return (save_fps, audio_stride) for the given avatar model type."""
    if model_type == "avatar-v1.5":
        return 25, 1
    if model_type == "avatar-v1.0":
        return 16, 2
    raise ValueError(
        f"Unsupported MODEL_TYPE: {model_type}. Expected 'avatar-v1.0' or 'avatar-v1.5'."
    )


SAVE_FPS, AUDIO_STRIDE = resolve_model_meta(MODEL_TYPE)


def normalize_num_frames(num_frames: int) -> int:
    """Round num_frames down so that (n - 1) % 4 == 0, with a minimum of 1."""
    return max(1, (num_frames - 1) // 4 * 4 + 1)


def resolution_to_size(resolution: str) -> tuple[int, int]:
    """Map a resolution name to a (height, width) tuple."""
    if resolution == "480p":
        return 480, 832
    if resolution == "720p":
        return 768, 1280
    raise ValueError(f"Unsupported resolution: {resolution}. Expected '480p' or '720p'.")


def auto_calc_num_segments(
    source_duration: float,
    num_frames: int,
    save_fps: int,
    num_cond_frames: int,
) -> int:
    """Compute how many continuation segments are needed to cover the audio."""
    frames_per_segment = num_frames - num_cond_frames
    needed_frames = source_duration * save_fps
    return max(1, math.ceil((needed_frames - num_frames) / frames_per_segment) + 1)

NEGATIVE_PROMPT = (
    "Close-up, Bright tones, overexposed, static, blurred details, subtitles, style, works, "
    "paintings, images, static, overall gray, worst quality, low quality, JPEG compression "
    "residue, ugly, incomplete, extra fingers, poorly drawn hands, poorly drawn faces, "
    "deformed, disfigured, misshapen limbs, fused fingers, still picture, messy background, "
    "three legs, many people in the background, walking backwards"
)


def torch_gc():
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()


def generate_random_uid():
    timestamp_part = str(int(time.time()))[-6:]
    random_part = str(random.randint(100000, 999999))
    return timestamp_part + random_part


def _ensure_distributed():
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29500")
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("LOCAL_RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl")
    if context_parallel_util.dp_group is None:
        context_parallel_util.init_context_parallel(
            context_parallel_size=1, global_rank=0, world_size=1
        )


@bentoml.service(
    workers=1,
    resources={"gpu": 1, "memory": "48Gi"},
    traffic={"timeout": REQUEST_TIMEOUT_SECONDS},
)
class LongCatAvatarService:

    def __init__(self):
        self._lock = threading.Lock()

        base_dir = Path(os.environ.get("AVATAR_BASE_DIR", str(DEFAULT_BASE_DIR)))
        checkpoint_dir = Path(os.environ.get("AVATAR_CHECKPOINT_DIR", str(DEFAULT_CHECKPOINT_DIR)))

        _ensure_distributed()
        local_rank = 0
        torch.cuda.set_device(local_rank)

        # text encoder / vae / tokenizer come from the shared LongCat-Video weights
        tokenizer = AutoTokenizer.from_pretrained(
            os.path.join(base_dir, "tokenizer"), torch_dtype=torch.bfloat16
        )
        text_encoder = UMT5EncoderModel.from_pretrained(
            os.path.join(base_dir, "text_encoder"), torch_dtype=torch.bfloat16
        )
        vae = AutoencoderKLWan.from_pretrained(
            os.path.join(base_dir, "vae"), torch_dtype=torch.bfloat16
        )

        if MODEL_TYPE == "avatar-v1.0":
            scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
                os.path.join(base_dir, "scheduler"), torch_dtype=torch.bfloat16
            )
        else:
            scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
                os.path.join(checkpoint_dir, "scheduler"), torch_dtype=torch.bfloat16
            )

        cp_split_hw = context_parallel_util.get_optimal_split(1)
        if MODEL_TYPE == "avatar-v1.0":
            dit = LongCatVideoAvatarTransformer3DModel.from_pretrained(
                checkpoint_dir, subfolder="avatar_single", cp_split_hw=cp_split_hw, torch_dtype=torch.bfloat16
            )
        else:
            if USE_INT8:
                print("[INFO] Loading INT8 quantized DiT model...")
                dit = load_quantized_dit(checkpoint_dir, subfolder="base_model_int8", cp_split_hw=cp_split_hw)
            else:
                dit = LongCatVideoAvatarTransformer3DModel.from_pretrained(
                    checkpoint_dir, subfolder="base_model", cp_split_hw=cp_split_hw, torch_dtype=torch.bfloat16
                )
            if USE_DISTILL:
                distill_checkpoint_path = os.path.join(checkpoint_dir, "lora", "dmd_lora.safetensors")
                if os.path.exists(distill_checkpoint_path):
                    dit.load_lora(distill_checkpoint_path, "dmd", multiplier=1.0, lora_network_dim=128, lora_network_alpha=64)
                    dit.enable_loras(["dmd"])

        if MODEL_TYPE == "avatar-v1.0":
            audio_model_checkpoint_path = os.path.join(checkpoint_dir, "chinese-wav2vec2-base")
        else:
            audio_model_checkpoint_path = os.path.join(checkpoint_dir, "whisper-large-v3")
        audio_encoder = get_audio_encoder(audio_model_checkpoint_path, MODEL_TYPE).to(local_rank)
        audio_feature_extractor = get_audio_feature_extractor(audio_model_checkpoint_path, MODEL_TYPE)

        vocal_separator_path = os.path.join(checkpoint_dir, "vocal_separator", "Kim_Vocal_2.onnx")
        self._vocal_tmp_root = Path(f"/tmp/longcat_vocal_{generate_random_uid()}")
        self._vocal_tmp_root.mkdir(parents=True, exist_ok=True)
        self.vocal_separator = Separator(
            output_dir=self._vocal_tmp_root / "vocals",
            output_single_stem="vocals",
            model_file_dir=os.path.dirname(vocal_separator_path),
        )
        self.vocal_separator.load_model(os.path.basename(vocal_separator_path))

        self.pipe = LongCatVideoAvatarPipeline(
            tokenizer=tokenizer,
            text_encoder=text_encoder,
            vae=vae,
            scheduler=scheduler,
            dit=dit,
            audio_encoder=audio_encoder,
            audio_feature_extractor=audio_feature_extractor,
            model_type=MODEL_TYPE,
        )
        device = torch.device(f"cuda:{local_rank}")
        if USE_CPU_OFFLOAD:
            self.pipe.enable_model_cpu_offload(local_rank)
            self.pipe.device = device
            print("[INFO] Avatar model loaded with CPU offload (lower VRAM, slower per request).")
        else:
            self.pipe.to(device)
            self.pipe.audio_encoder = self.pipe.audio_encoder.to(device)
            print("[INFO] Avatar model loaded on GPU (weights stay resident for faster repeat requests).")
        print("[INFO] Avatar model loaded and ready.")

    # ------------------------------------------------------------------ #
    # helpers
    # ------------------------------------------------------------------ #
    def _extract_vocal(self, source_path, target_path):
        vocals_dir = self._vocal_tmp_root / "vocals"
        if vocals_dir.exists():
            for f in vocals_dir.iterdir():
                if f.is_file():
                    f.unlink()
        outputs = self.vocal_separator.separate(source_path)
        if len(outputs) <= 0:
            print("Audio separate failed. Using raw audio.")
            return None
        default_vocal_path = vocals_dir / outputs[0]
        if not default_vocal_path.exists():
            print("Audio separate produced no file. Using raw audio.")
            return None
        shutil.move(str(default_vocal_path), str(target_path))
        return target_path

    def _run_job(self, *, audio_path, image_path, prompt, resolution, num_frames,
                 num_segments, num_inference_steps, text_guidance_scale,
                 audio_guidance_scale, ref_img_index, mask_frame_range, crf, seed,
                 work_dir):
        pipe = self.pipe
        local_rank = 0

        if USE_DISTILL and MODEL_TYPE == "avatar-v1.5":
            num_inference_steps = 8
        #     text_guidance_scale = 1.0
        #     audio_guidance_scale = 1.0

        height, width = resolution_to_size(resolution)

        num_frames = normalize_num_frames(num_frames)

        # vocal separation (falls back to raw audio)
        vocal_path = work_dir / f"vocal_{generate_random_uid()}.wav"
        speech_source = self._extract_vocal(audio_path, vocal_path)
        if speech_source is None:
            speech_source = audio_path

        speech_array, sr = librosa.load(speech_source, sr=16000)
        source_duration = len(speech_array) / sr

        if num_segments == 0:
            num_segments = auto_calc_num_segments(
                source_duration, num_frames, SAVE_FPS, NUM_COND_FRAMES
            )
            print(f"Auto-calculated num_segments={num_segments} to cover {source_duration:.1f}s audio")

        generate_duration = num_frames / SAVE_FPS + (num_segments - 1) * (num_frames - NUM_COND_FRAMES) / SAVE_FPS
        added_sample_nums = math.ceil((generate_duration - source_duration) * sr)
        if added_sample_nums > 0:
            speech_array = np.append(speech_array, [0.0] * added_sample_nums)

        # audio embedding
        if USE_CPU_OFFLOAD:
            pipe.audio_encoder = pipe.audio_encoder.to(f"cuda:{local_rank}")
        full_audio_emb = pipe.get_audio_embedding(
            speech_array, fps=SAVE_FPS * AUDIO_STRIDE, device=local_rank, sample_rate=sr, model_type=MODEL_TYPE
        )
        if torch.isnan(full_audio_emb).any():
            raise ValueError("broken audio embedding with nan values")
        if USE_CPU_OFFLOAD:
            pipe.audio_encoder = pipe.audio_encoder.to("cpu")
            torch_gc()

        indices = torch.arange(2 * 2 + 1) - 2
        audio_start_idx = 0
        audio_end_idx = audio_start_idx + AUDIO_STRIDE * num_frames
        center_indices = torch.arange(audio_start_idx, audio_end_idx, AUDIO_STRIDE).unsqueeze(1) + indices.unsqueeze(0)
        center_indices = torch.clamp(center_indices, min=0, max=full_audio_emb.shape[0] - 1)
        audio_emb = full_audio_emb[center_indices][None, ...].to(local_rank)

        generator = torch.Generator(device=local_rank)
        generator.manual_seed(seed)

        # stage 1: audio + image -> video
        image = load_image(image_path)
        output_tuple = pipe.generate_ai2v(
            image=image,
            prompt=prompt,
            negative_prompt=NEGATIVE_PROMPT,
            resolution=resolution,
            num_frames=num_frames,
            num_inference_steps=num_inference_steps,
            text_guidance_scale=text_guidance_scale,
            audio_guidance_scale=audio_guidance_scale,
            output_type="both",
            generator=generator,
            audio_emb=audio_emb,
            use_distill=USE_DISTILL,
        )
        output, latent = output_tuple
        output = output[0]
        video = [(output[i] * 255).astype(np.uint8) for i in range(output.shape[0])]
        video = [PIL.Image.fromarray(img) for img in video]
        del output
        if USE_CPU_OFFLOAD:
            torch_gc()

        if num_segments > 1:
            width, height = video[0].size
            current_video = video
            ref_latent = latent[:, :, :1].clone()
            all_generated_frames = list(video)

            for segment_idx in range(1, num_segments):
                print(f"Generating segment {segment_idx + 1}/{num_segments}...")

                audio_start_idx = audio_start_idx + AUDIO_STRIDE * (num_frames - NUM_COND_FRAMES)
                audio_end_idx = audio_start_idx + AUDIO_STRIDE * num_frames
                center_indices = torch.arange(audio_start_idx, audio_end_idx, AUDIO_STRIDE).unsqueeze(1) + indices.unsqueeze(0)
                center_indices = torch.clamp(center_indices, min=0, max=full_audio_emb.shape[0] - 1)
                audio_emb = full_audio_emb[center_indices][None, ...].to(local_rank)

                output_tuple = pipe.generate_avc(
                    video=current_video,
                    video_latent=latent,
                    prompt=prompt,
                    negative_prompt=NEGATIVE_PROMPT,
                    height=height,
                    width=width,
                    num_frames=num_frames,
                    num_cond_frames=NUM_COND_FRAMES,
                    num_inference_steps=num_inference_steps,
                    text_guidance_scale=text_guidance_scale,
                    audio_guidance_scale=audio_guidance_scale,
                    generator=generator,
                    output_type="both",
                    use_kv_cache=True,
                    offload_kv_cache=USE_CPU_OFFLOAD,
                    enhance_hf=True if not USE_DISTILL else False,
                    audio_emb=audio_emb,
                    ref_latent=ref_latent,
                    ref_img_index=ref_img_index,
                    mask_frame_range=mask_frame_range,
                    use_distill=USE_DISTILL,
                )
                output, latent = output_tuple
                output = output[0]
                new_video = [(output[i] * 255).astype(np.uint8) for i in range(output.shape[0])]
                new_video = [PIL.Image.fromarray(img) for img in new_video]
                del output

                all_generated_frames.extend(new_video[NUM_COND_FRAMES:])
                current_video = new_video
                if USE_CPU_OFFLOAD:
                    torch_gc()

            frames = all_generated_frames
        else:
            frames = video

        # mux video + original audio and write final mp4
        output_base = str(work_dir / "avatar_video")
        output_tensor = torch.from_numpy(np.array(frames))
        save_video_ffmpeg(output_tensor, output_base, audio_path, fps=SAVE_FPS, quality=5, crf=crf)
        del output_tensor

        final_path = Path(output_base + ".mp4")
        if not final_path.exists():
            raise RuntimeError(f"Failed to produce video at {final_path}")
        print(f"Saved video ({len(frames)} frames) to {final_path}")
        return final_path

    # ------------------------------------------------------------------ #
    # API
    # ------------------------------------------------------------------ #
    @bentoml.api
    def generate(
        self,
        ctx: bentoml.Context,
        audio: Path,
        image: Path,
        prompt: str = Field(description="Text prompt describing the character, action and scene"),
        resolution: Literal["480p", "720p"] = Field(default="480p", description="Output resolution"),
        num_frames: int = Field(default=93, description="Frames per segment (must satisfy (n-1)%4==0, e.g. 49, 93, 137)"),
        num_segments: int = Field(default=0, description="Number of segments (0 = auto-calculate from audio duration)"),
        num_inference_steps: int = Field(default=8, description="Diffusion sampling steps (8 recommended for distill)"),
        text_guidance_scale: float = Field(default=1.0, description="Text classifier-free guidance scale"),
        audio_guidance_scale: float = Field(default=1.0, description="Audio classifier-free guidance scale"),
        ref_img_index: int = Field(default=10, description="Reference image index for continuation segments"),
        mask_frame_range: int = Field(default=3, description="Mask frame range for continuation segments"),
        crf: int = Field(default=15, description="H.264 CRF for the output video (0=lossless, 23=default)"),
        seed: int = Field(default=42, description="Random seed"),
    ) -> Annotated[Path, ContentType("video/mp4")]:
        work_dir = Path(ctx.temp_dir)
        work_dir.mkdir(parents=True, exist_ok=True)

        # normalize file names/extensions for downstream tools
        audio_suffix = audio.suffix or ".wav"
        image_suffix = image.suffix or ".png"
        audio_path = work_dir / f"audio{audio_suffix}"
        image_path = work_dir / f"image{image_suffix}"
        shutil.copyfile(audio, audio_path)
        shutil.copyfile(image, image_path)

        # GPU inference and the vocal separator are shared -> serialize jobs
        with self._lock:
            result = self._run_job(
                audio_path=str(audio_path),
                image_path=str(image_path),
                prompt=prompt,
                resolution=resolution,
                num_frames=num_frames,
                num_segments=num_segments,
                num_inference_steps=num_inference_steps,
                text_guidance_scale=text_guidance_scale,
                audio_guidance_scale=audio_guidance_scale,
                ref_img_index=ref_img_index,
                mask_frame_range=mask_frame_range,
                crf=crf,
                seed=seed,
                work_dir=work_dir,
            )
        return result
