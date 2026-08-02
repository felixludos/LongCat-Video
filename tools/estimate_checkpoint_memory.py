import argparse
import glob
import os


def _sum_file_sizes(paths):
    total = 0
    for path in paths:
        total += os.path.getsize(path)
    return total


def _fmt_gib(num_bytes):
    return f"{num_bytes / (1024 ** 3):.2f} GiB"


def main():
    parser = argparse.ArgumentParser(description="Estimate model memory from checkpoint file sizes.")
    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        required=True,
        help="Checkpoint root (e.g., ./weights/LongCat-Video).",
    )
    parser.add_argument(
        "--dit_subfolder",
        type=str,
        default="dit",
        help="Subfolder to inspect for DiT safetensors.",
    )
    args = parser.parse_args()

    dit_pattern = os.path.join(args.checkpoint_dir, args.dit_subfolder, "*.safetensors")
    dit_files = sorted(glob.glob(dit_pattern))
    if not dit_files:
        raise FileNotFoundError(f"No safetensors found at pattern: {dit_pattern}")

    total_bytes = _sum_file_sizes(dit_files)

    print("=== Checkpoint Size Summary ===")
    print(f"DiT checkpoint files: {len(dit_files)}")
    print(f"On-disk size: {_fmt_gib(total_bytes)} ({total_bytes} bytes)")
    print("")
    print("=== Approx Runtime Weight Footprint ===")
    print(f"FP32  ~ {_fmt_gib(total_bytes * 2)}")
    print(f"BF16/FP16 ~ {_fmt_gib(total_bytes)}")
    print(f"INT8 (weight-only) ~ {_fmt_gib(total_bytes / 2)}")
    print("")
    print("Note: this only estimates model weight storage. Total VRAM during inference is larger due to activations, attention workspaces, temporary tensors, and CUDA allocator overhead.")


if __name__ == "__main__":
    main()
