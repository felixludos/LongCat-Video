import os
import argparse
import datetime
import PIL.Image
import numpy as np

import torch
import torch.distributed as dist

from transformers import AutoTokenizer, UMT5EncoderModel
from longcat_video.utils.video_io import write_video
from diffusers.utils import load_image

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


def generate(args): # python -m torch.distributed.run run_demo_image_to_video.py --checkpoint_dir=./weights/LongCat-Video --debug --use_int8
    # case setup
    image_path = "assets/girl.png"
    prompt = "A woman sits at a wooden table by the window in a cozy café. She reaches out with her right hand, picks up the white coffee cup from the saucer, and gently brings it to her lips to take a sip. After drinking, she places the cup back on the table and looks out the window, enjoying the peaceful atmosphere."

    image_path = "cloud_data/pumo/oven.png"
    prompt = "A delicious pizza is being placed into a professional pizza oven using a long-handled pizza peel to join the other pizzas already cooking inside. The oven's interior is glowing with heat, and the pizza's crust is starting to crisp up as it bakes to perfection."

    image_path = 'cloud_data/pumo/serve.png'
    prompt = 'A professional caterer is carefully arranging a beautifully plated dish on a table, adding the final touches to the presentation. She prepares to serve the dish to a guest, who is waiting eagerly to enjoy the delicious meal. There are several other dishes on the table, showcasing the caterer\'s culinary skills and attention to detail.'

    image = load_image(image_path)
    negative_prompt = "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, still picture, messy background, three legs, many people in the background, walking backwards"
    spatial_refine_only = False

    # load parsed args
    checkpoint_dir = args.checkpoint_dir
    context_parallel_size = args.context_parallel_size
    enable_compile = args.enable_compile
    use_int8 = args.use_int8
    debug_mode = args.debug

    # Default profile keeps original behavior; debug profile is minimal for fast iteration.
    i2v_steps = 50
    i2v_distill_steps = 16
    i2v_frames = 93
    refine_steps = 50
    refine_segment_frames = None
    refine_overlap = 0

    if use_int8:
        spatial_refine_only = True
        refine_steps = 5
        refine_segment_frames = 25
        refine_overlap = 4

    if debug_mode:
        i2v_steps = 2
        i2v_distill_steps = 2
        i2v_frames = 33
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

    target_size = image.size  # (width, height)

    ### i2v (480p)
    output = pipe.generate_i2v(
        image=image,
        prompt=prompt,
        negative_prompt=negative_prompt,
        resolution='480p', # 480p / 720p
        num_frames=i2v_frames,
        num_inference_steps=i2v_steps,
        guidance_scale=4.0,
        generator=generator
    )[0]

    if local_rank == 0:
        output = [(output[i] * 255).astype(np.uint8) for i in range(output.shape[0])]
        output = [PIL.Image.fromarray(img) for img in output]
        output = [frame.resize(target_size, PIL.Image.BICUBIC) for frame in output]

        output_tensor = torch.from_numpy(np.array(output))
        write_video("output_i2v.mp4", output_tensor, fps=15, video_codec="libx264", options={"crf": f"{18}"})
    del output
    torch_gc()

    ### i2v distill (480p)
    cfg_step_lora_path = os.path.join(checkpoint_dir, 'lora/cfg_step_lora.safetensors')
    pipe.dit.load_lora(cfg_step_lora_path, 'cfg_step_lora')
    pipe.dit.enable_loras(['cfg_step_lora'])

    if enable_compile:
        dit = torch.compile(dit)

    output_distill = pipe.generate_i2v(
        image=image,
        prompt=prompt,
        resolution='480p', # 480p / 720p
        num_frames=i2v_frames,
        num_inference_steps=i2v_distill_steps,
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
        output_processed = [(output_distill[i] * 255).astype(np.uint8) for i in range(output_distill.shape[0])]
        output_processed = [PIL.Image.fromarray(img) for img in output_processed]
        output_processed = [frame.resize(target_size, PIL.Image.BICUBIC) for frame in output_processed]

        output_processed_tensor = torch.from_numpy(np.array(output_processed))
        write_video("output_i2v_distill.mp4", output_processed_tensor, fps=15, video_codec="libx264", options={"crf": f"{18}"})

    ### i2v refinement (720p)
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
                image=image,
                prompt=prompt,
                stage1_video=video_frames,
                num_cond_frames=1,
                num_inference_steps=steps,
                generator=generator,
                spatial_refine_only=spatial_refine_only,
            )[0]

        stitched_frames = []
        cur_condition_video = None
        cur_num_cond_frames = 1
        start_id = 0
        stride = max(1, segment_frames - overlap)

        while start_id < len(video_frames):
            chunk = video_frames[start_id:start_id + segment_frames]
            if len(chunk) < 2:
                break

            if cur_condition_video is None:
                chunk_refine = pipe.generate_refine(
                    image=image,
                    prompt=prompt,
                    stage1_video=chunk,
                    num_cond_frames=cur_num_cond_frames,
                    num_inference_steps=steps,
                    generator=generator,
                    spatial_refine_only=spatial_refine_only,
                )[0]
            else:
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
        output_refine = [(output_refine[i] * 255).astype(np.uint8) for i in range(output_refine.shape[0])]
        output_refine = [PIL.Image.fromarray(img) for img in output_refine]
        output_refine = [frame.resize(target_size, PIL.Image.BICUBIC) for frame in output_refine]

        output_tensor = torch.from_numpy(np.array(output_refine))
        fps = 15 if spatial_refine_only else 30
        write_video("output_i2v_refine.mp4", output_tensor, fps=fps, video_codec="libx264", options={"crf": f"{10}"})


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