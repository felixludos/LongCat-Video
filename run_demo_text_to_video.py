import os
import argparse
import datetime
import PIL.Image
import numpy as np

import torch
import torch.distributed as dist

from transformers import AutoTokenizer, UMT5EncoderModel
from longcat_video.utils.video_io import write_video

from longcat_video.pipeline_longcat_video import LongCatVideoPipeline
from longcat_video.modules.scheduling_flow_match_euler_discrete import FlowMatchEulerDiscreteScheduler
from longcat_video.modules.autoencoder_kl_wan import AutoencoderKLWan
from longcat_video.modules.longcat_video_dit import LongCatVideoTransformer3DModel
from longcat_video.modules.quantization import load_quantized_non_avatar_dit
from longcat_video.context_parallel import context_parallel_util
from longcat_video.context_parallel.context_parallel_util import init_context_parallel


def torch_gc():
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()


def generate(args):
    # case setup
    prompt = "In a realistic photography style, a white boy around seven or eight years old sits on a park bench, wearing a light blue T-shirt, denim shorts, and white sneakers. He holds an ice cream cone with vanilla and chocolate flavors, and beside him is a medium-sized golden Labrador. Smiling, the boy offers the ice cream to the dog, who eagerly licks it with its tongue. The sun is shining brightly, and the background features a green lawn and several tall trees, creating a warm and loving scene."
    prompt = "A handsome young man with black hair and a well-groomed beard is hiking through a pristine forest in the Pacific North West. He wears a dark green jacket, brown cargo pants, and sturdy hiking boots. He smiles as he walks along a narrow dirt trail, surrounded by towering evergreen trees and lush ferns. Sunlight filters through the dense canopy, casting dappled shadows on the forest floor. The man is enjoying the fresh air and the peaceful sounds of nature, taking in the beauty of the wilderness around him."
    prompt = "A handsome young man and a pretty young woman are chatting and laughing in a cozy coffee shop. The woman is attractive, with long brown hair and a warm smile, wearing a stylish outfit. The man is charming, with short black hair and a friendly demeanor, dressed in casual attire. They sit across from each other at a small wooden table, with the man telling a funny story and the woman listening while sipping her coffee. The coffee shop has a welcoming atmosphere, with soft lighting and comfortable seating, creating a perfect setting for their fun casual date."
    negative_prompt = "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, still picture, messy background, three legs, many people in the background, walking backwards"
    spatial_refine_only = False 

    # load parsed args
    checkpoint_dir = args.checkpoint_dir
    context_parallel_size = args.context_parallel_size
    enable_compile = args.enable_compile
    use_int8 = args.use_int8
    debug_mode = args.debug

    # Default profile keeps original behavior; debug profile is minimal for fast iteration.
    t2v_steps = 50
    t2v_distill_steps = 16
    t2v_frames = 93
    refine_steps = 50
    refine_segment_frames = None
    refine_overlap = 0

    if use_int8:
        # INT8 path still has large activation peaks in refinement.
        spatial_refine_only = True
        refine_steps = 5
        refine_segment_frames = 25
        refine_overlap = 4

    if debug_mode:
        t2v_steps = 2
        t2v_distill_steps = 2
        t2v_frames = 33
        refine_steps = 1
        refine_segment_frames = 13
        refine_overlap = 2

    # prepare distributed environment
    rank = int(os.environ['RANK'])
    num_gpus = torch.cuda.device_count()
    local_rank = rank % num_gpus
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl", timeout=datetime.timedelta(seconds=3600*24))
    global_rank    = dist.get_rank()
    num_processes  = dist.get_world_size()

    # initialize context parallel before loading models
    init_context_parallel(context_parallel_size=context_parallel_size, global_rank=global_rank, world_size=num_processes)
    cp_size = context_parallel_util.get_cp_size()
    cp_split_hw = context_parallel_util.get_optimal_split(cp_size)

    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir, subfolder="tokenizer", torch_dtype=torch.bfloat16)
    text_encoder = UMT5EncoderModel.from_pretrained(checkpoint_dir, subfolder="text_encoder", torch_dtype=torch.bfloat16)
    vae = AutoencoderKLWan.from_pretrained(checkpoint_dir, subfolder="vae", torch_dtype=torch.bfloat16)
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(checkpoint_dir, subfolder="scheduler", torch_dtype=torch.bfloat16)
    if use_int8:
        print("[INFO] Loading INT8 quantized non-avatar DiT model...")
        dit = load_quantized_non_avatar_dit(checkpoint_dir, subfolder="dit_int8", cp_split_hw=cp_split_hw)
    else:
        dit = LongCatVideoTransformer3DModel.from_pretrained(checkpoint_dir, subfolder="dit", cp_split_hw=cp_split_hw, torch_dtype=torch.bfloat16)

    if enable_compile:
        dit = torch.compile(dit)

    pipe = LongCatVideoPipeline(
        tokenizer = tokenizer,
        text_encoder = text_encoder,
        vae = vae,
        scheduler = scheduler,
        dit = dit,
    )
    pipe.enable_model_cpu_offload(local_rank)
    pipe.to(local_rank)
    pipe.dit.enable_bsa()

    global_seed = 42
    seed = global_seed + global_rank

    generator = torch.Generator(device=local_rank)
    generator.manual_seed(seed)

    ### t2v (480p)
    output = pipe.generate_t2v(
        prompt=prompt,
        negative_prompt=negative_prompt,
        height=480,
        width=832,
        num_frames=t2v_frames,
        num_inference_steps=t2v_steps,
        guidance_scale=4.0,
        generator=generator,
    )[0]

    if local_rank == 0:
        output_tensor = torch.from_numpy(np.array(output))
        output_tensor = (output_tensor * 255).clamp(0, 255).to(torch.uint8)
        write_video("output_t2v.mp4", output_tensor, fps=15, video_codec="libx264", options={"crf": f"{18}"})
    del output
    torch_gc()

    ### t2v distill (480p)
    cfg_step_lora_path = os.path.join(checkpoint_dir, 'lora/cfg_step_lora.safetensors')
    pipe.dit.load_lora(cfg_step_lora_path, 'cfg_step_lora')
    pipe.dit.enable_loras(['cfg_step_lora'])

    if enable_compile:
        dit = torch.compile(dit)

    output_distill = pipe.generate_t2v(
        prompt=prompt,
        height=480,
        width=832,
        num_frames=t2v_frames,
        num_inference_steps=t2v_distill_steps,
        use_distill=True,
        guidance_scale=1.0,
        generator=generator,
    )[0]
    pipe.dit.disable_all_loras()
    pipe.dit.lora_dict.pop('cfg_step_lora', None)
    if getattr(pipe, "_cpu_offload", False):
        pipe._offload_to_cpu('dit')
    torch_gc()

    if local_rank == 0:
        output_processed_tensor = torch.from_numpy(np.array(output_distill))
        output_processed_tensor = (output_processed_tensor * 255).clamp(0, 255).to(torch.uint8)
        write_video("output_t2v_distill.mp4", output_processed_tensor, fps=15, video_codec="libx264", options={"crf": f"{18}"})

    ### t2v refinement (720p)
    if getattr(pipe, "_cpu_offload", False):
        pipe._offload_to_cpu('dit')
    torch_gc()

    refinement_lora_path = os.path.join(checkpoint_dir, 'lora/refinement_lora.safetensors')
    pipe.dit.load_lora(refinement_lora_path, 'refinement_lora')
    pipe.dit.enable_loras(['refinement_lora'])
    pipe.dit.enable_bsa()

    if enable_compile:
        dit = torch.compile(dit)

    stage1_video = [(output_distill[i] * 255).astype(np.uint8) for i in range(output_distill.shape[0])]
    stage1_video = [PIL.Image.fromarray(img) for img in stage1_video]
    del output_distill 
    torch_gc()

    def run_refine(video_frames, steps, segment_frames=None, overlap=0):
        if not segment_frames or len(video_frames) <= segment_frames:
            return pipe.generate_refine(
                prompt=prompt,
                stage1_video=video_frames,
                num_inference_steps=steps,
                generator=generator,
                spatial_refine_only=spatial_refine_only,
            )[0]

        stitched_frames = []
        cur_condition_video = None
        cur_num_cond_frames = 0
        start_id = 0
        stride = max(1, segment_frames - overlap)

        while start_id < len(video_frames):
            chunk = video_frames[start_id:start_id + segment_frames]
            if len(chunk) < 2:
                break

            chunk_refine = pipe.generate_refine(
                video=cur_condition_video,
                prompt=prompt,
                stage1_video=chunk,
                num_cond_frames=cur_num_cond_frames,
                num_inference_steps=steps,
                generator=generator,
                spatial_refine_only=spatial_refine_only,
            )[0]

            chunk_refine = [(chunk_refine[i] * 255).astype(np.uint8) for i in range(chunk_refine.shape[0])]
            chunk_refine = [PIL.Image.fromarray(img) for img in chunk_refine]

            stitched_frames.extend(chunk_refine[cur_num_cond_frames:])
            cur_condition_video = chunk_refine
            cur_num_cond_frames = overlap if spatial_refine_only else overlap * 2
            start_id += stride

            torch_gc()

        output_refine_np = np.array(stitched_frames)
        return output_refine_np.astype(np.float32) / 255.0

    refine_profiles = [(refine_steps, refine_segment_frames, refine_overlap)]
    if use_int8:
        refine_profiles.extend([
            (2 if not debug_mode else 1, 17 if not debug_mode else 9, 2),
            (1, 9 if not debug_mode else 7, 1),
        ])

    output_refine = None
    last_err = None
    for idx, (steps, seg_frames, overlap) in enumerate(refine_profiles):
        try:
            if idx > 0 and local_rank == 0:
                print(f"[WARN] Retrying refinement with lower-memory profile: steps={steps}, segment_frames={seg_frames}, overlap={overlap}")
            output_refine = run_refine(stage1_video, steps, seg_frames, overlap)
            break
        except RuntimeError as err:
            is_oom = isinstance(err, torch.OutOfMemoryError) or "out of memory" in str(err).lower()
            if not is_oom:
                raise
            last_err = err
            if getattr(pipe, "_cpu_offload", False):
                pipe._offload_to_cpu('dit')
            torch_gc()

    if output_refine is None and last_err is not None:
        raise last_err

    pipe.dit.disable_all_loras()
    pipe.dit.disable_bsa()
    pipe.dit.lora_dict.pop('refinement_lora', None)
    if getattr(pipe, "_cpu_offload", False):
        pipe._offload_to_cpu('dit')
    torch_gc()

    if local_rank == 0:
        output_tensor = torch.from_numpy(output_refine)
        output_tensor = (output_tensor * 255).clamp(0, 255).to(torch.uint8)
        fps = 15 if spatial_refine_only else 30
        write_video("output_t2v_refine.mp4", output_tensor, fps=fps, video_codec="libx264", options={"crf": f"{10}"})


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--context_parallel_size",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        default=None,
    )
    parser.add_argument(
        '--enable_compile',
        action='store_true',
    )
    parser.add_argument(
        '--use_int8',
        action='store_true',
        help='Use INT8 quantized non-avatar DiT from checkpoint_dir/dit_int8.',
    )
    parser.add_argument(
        '--debug',
        action='store_true',
        help='Use a minimal fast profile for quick debugging (low steps/frames).',
    )

    args = parser.parse_args()

    return args


if __name__ == "__main__":
    args = _parse_args()
    generate(args)