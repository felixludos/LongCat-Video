import argparse
import gc
import os
import resource
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import torch
from transformers import AutoTokenizer, UMT5EncoderModel

from longcat_video.modules.autoencoder_kl_wan import AutoencoderKLWan
from longcat_video.modules.longcat_video_dit import LongCatVideoTransformer3DModel


def _rss_gib():
    # Linux ru_maxrss is in KiB
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 2)


def _param_bytes(model):
    total = 0
    for p in model.parameters():
        total += p.numel() * p.element_size()
    return total


def _fmt_gib(num_bytes):
    return f"{num_bytes / (1024 ** 3):.2f} GiB"


def main():
    parser = argparse.ArgumentParser(description="Load non-avatar models on CPU and report memory stats.")
    parser.add_argument("--checkpoint_dir", type=str, required=True)
    parser.add_argument(
        "--dtype",
        type=str,
        default="bf16",
        choices=["bf16", "fp32"],
        help="Requested load dtype for model weights.",
    )
    args = parser.parse_args()

    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32

    print(f"PID: {os.getpid()}")
    print(f"Initial max RSS: {_rss_gib():.2f} GiB")

    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint_dir, subfolder="tokenizer")
    print(f"After tokenizer max RSS: {_rss_gib():.2f} GiB")

    text_encoder = UMT5EncoderModel.from_pretrained(
        args.checkpoint_dir,
        subfolder="text_encoder",
        torch_dtype=dtype,
        device_map="cpu",
    )
    print(f"After text_encoder max RSS: {_rss_gib():.2f} GiB")

    vae = AutoencoderKLWan.from_pretrained(
        args.checkpoint_dir,
        subfolder="vae",
        torch_dtype=dtype,
    )
    vae = vae.to("cpu")
    print(f"After VAE max RSS: {_rss_gib():.2f} GiB")

    dit = LongCatVideoTransformer3DModel.from_pretrained(
        args.checkpoint_dir,
        subfolder="dit",
        torch_dtype=dtype,
    )
    dit = dit.to("cpu")
    print(f"After DiT max RSS: {_rss_gib():.2f} GiB")

    print("\n=== Parameter Memory (approx) ===")
    print(f"text_encoder: {_fmt_gib(_param_bytes(text_encoder))}")
    print(f"vae: {_fmt_gib(_param_bytes(vae))}")
    print(f"dit: {_fmt_gib(_param_bytes(dit))}")

    # Keep references alive to preserve measurement, then cleanly release.
    del tokenizer, text_encoder, vae, dit
    gc.collect()
    print(f"After cleanup max RSS (peak): {_rss_gib():.2f} GiB")


if __name__ == "__main__":
    main()
