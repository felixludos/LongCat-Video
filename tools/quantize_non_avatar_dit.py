import argparse
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import torch

from longcat_video.modules.longcat_video_dit import LongCatVideoTransformer3DModel
from longcat_video.modules.quantization import quantize_model, save_quantized_state_dict


def main():
    parser = argparse.ArgumentParser(description="Quantize non-avatar DiT to INT8 weight-only format.")
    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        required=True,
        help="Base checkpoint directory containing the 'dit' subfolder (e.g., weights/LongCat-Video).",
    )
    parser.add_argument(
        "--input_subfolder",
        type=str,
        default="dit",
        help="Subfolder with original non-avatar DiT weights.",
    )
    parser.add_argument(
        "--output_subfolder",
        type=str,
        default="dit_int8",
        help="Subfolder where quantized weights will be written.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite output directory if it already exists.",
    )
    args = parser.parse_args()

    output_dir = os.path.join(args.checkpoint_dir, args.output_subfolder)
    if os.path.exists(output_dir) and os.listdir(output_dir):
        if not args.overwrite:
            raise FileExistsError(
                f"Output directory '{output_dir}' already exists and is not empty. "
                "Use --overwrite to replace it."
            )
        shutil.rmtree(output_dir)

    print("[1/4] Loading non-avatar DiT in bf16...")
    model = LongCatVideoTransformer3DModel.from_pretrained(
        args.checkpoint_dir,
        subfolder=args.input_subfolder,
        torch_dtype=torch.bfloat16,
    )
    model.eval()

    print("[2/4] Quantizing Linear layers to INT8...")
    quantize_model(model)

    print("[3/4] Saving quantized checkpoint...")
    save_quantized_state_dict(
        model,
        save_dir=output_dir,
        config_source_dir=os.path.join(args.checkpoint_dir, args.input_subfolder),
    )

    print("[4/4] Done.")
    print(f"Quantized checkpoint written to: {output_dir}")


if __name__ == "__main__":
    main()
