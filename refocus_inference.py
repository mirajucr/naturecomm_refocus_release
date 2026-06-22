#!/usr/bin/env python3
import argparse
import csv
import json
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio as psnr_metric
from skimage.metrics import structural_similarity as ssim_metric
import torch
import torchvision.transforms.functional as TF
from torchvision.transforms import ToPILImage
from transformers import ViTImageProcessor

from refocus_models import RefocusMAEModel


IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


def parse_args():
    parser = argparse.ArgumentParser(
        description="SEM refocusing inference with optional paired evaluation."
    )
    parser.add_argument("--checkpoint", required=True, help="Path to zero-shot or fine-tuned checkpoint.")
    parser.add_argument("--image_dir", required=True, help="Directory of defocused input images.")
    parser.add_argument("--output_dir", required=True, help="Directory to save refocused outputs.")
    parser.add_argument(
        "--vit_model",
        default="facebook/vit-mae-large",
        help="Hugging Face model id or local ViT-MAE directory.",
    )
    parser.add_argument("--gt_dir", default=None, help="Optional directory of paired focus images.")
    parser.add_argument("--device", default=None, help='Device to use, e.g. "cuda" or "cpu".')
    parser.add_argument(
        "--num_experts",
        type=int,
        default=4,
        help="Number of MoE experts expected by the released checkpoint. Default: 4.",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=1,
        help="Number of experts selected by the MoE router. Default: 1.",
    )
    parser.add_argument("--tile_size", type=int, default=224, help="Sliding-window tile size.")
    parser.add_argument("--overlap", type=int, default=8, help="Sliding-window overlap.")
    parser.add_argument(
        "--pair_mode",
        choices=("index", "name"),
        default="index",
        help="How to pair input and GT images when --gt_dir is provided.",
    )
    parser.add_argument("--save_inputs", action="store_true", help="Copy input images into output_dir/LR.")
    parser.add_argument("--metrics_csv", default="metrics.csv", help="Per-image metrics filename.")
    parser.add_argument("--summary_json", default="summary.json", help="Summary metrics filename.")
    parser.add_argument("--compute_lpips", action="store_true", help="Compute LPIPS in paired evaluation mode.")
    parser.add_argument("--compute_niqe", action="store_true", help="Compute NIQE for inputs and outputs.")
    return parser.parse_args()


def default_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def list_images(folder):
    return sorted(
        [
            path
            for path in Path(folder).iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ]
    )


def pair_image_lists(input_paths, gt_paths, pair_mode):
    if pair_mode == "index":
        if len(input_paths) != len(gt_paths):
            raise ValueError("Input and GT folders must contain the same number of images in index mode.")
        return list(zip(input_paths, gt_paths))

    gt_by_name = {path.name: path for path in gt_paths}
    pairs = [(input_path, gt_by_name[input_path.name]) for input_path in input_paths if input_path.name in gt_by_name]
    if not pairs:
        raise ValueError("No matching filenames found between input and GT folders in name mode.")
    return pairs


def pad_to_multiple(img, multiple):
    width, height = img.size
    pad_w = (multiple - (width % multiple)) % multiple
    pad_h = (multiple - (height % multiple)) % multiple
    return TF.pad(img, (0, 0, pad_w, pad_h)), (width, height)


def tile_sliding(img, tile_size, overlap):
    width, height = img.size
    stride = tile_size - overlap
    nx = math.ceil((width - overlap) / stride)
    ny = math.ceil((height - overlap) / stride)

    for iy in range(ny):
        for ix in range(nx):
            x0 = ix * stride
            y0 = iy * stride
            x1 = min(x0 + tile_size, width)
            y1 = min(y0 + tile_size, height)
            patch = img.crop((x0, y0, x1, y1))
            patch_width, patch_height = patch.size
            if patch_width < tile_size or patch_height < tile_size:
                patch = TF.pad(patch, (0, 0, tile_size - patch_width, tile_size - patch_height))
            yield x0, y0, patch


def stitch_patches_hann(patches, full_size, device, tile_size):
    full_w, full_h = full_size
    accum = torch.zeros(3, full_h, full_w, device=device)
    weight_sum = torch.zeros(1, full_h, full_w, device=device)
    w_1d = torch.hann_window(tile_size, periodic=False, device=device)
    weight_2d = torch.outer(w_1d, w_1d).unsqueeze(0)

    for x0, y0, sr_tile in patches:
        sr_tile = sr_tile.to(device)
        _, patch_h, patch_w = sr_tile.shape
        end_x = min(x0 + patch_w, full_w)
        end_y = min(y0 + patch_h, full_h)
        valid_w = end_x - x0
        valid_h = end_y - y0
        weight_crop = weight_2d[:, :valid_h, :valid_w]
        accum[:, y0:end_y, x0:end_x] += sr_tile[:, :valid_h, :valid_w] * weight_crop
        weight_sum[:, y0:end_y, x0:end_x] += weight_crop

    return accum / weight_sum.clamp(min=1e-6)


class RefocusInferencer:
    def __init__(self, checkpoint_path, vit_model, device, num_experts=4, top_k=1):
        self.device = device
        self.processor = ViTImageProcessor.from_pretrained(vit_model)
        self.model = RefocusMAEModel(vit_model_name_or_path=vit_model, num_experts=num_experts, k=top_k)
        self.model.load_checkpoint(checkpoint_path, map_location=device)
        self.model.to(device).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(3, 1, 1)

    @torch.no_grad()
    def run_full_image(self, image, tile_size=224, overlap=8):
        padded_image, (orig_w, orig_h) = pad_to_multiple(image, tile_size)
        patches = []
        for x0, y0, patch in tile_sliding(padded_image, tile_size, overlap):
            pixel_values = self.processor(patch, return_tensors="pt")["pixel_values"].to(self.device)
            sr_tile = self.model.predict_pixels(pixel_values).squeeze(0).cpu()
            patches.append((x0, y0, sr_tile))

        padded_w = orig_w + ((tile_size - orig_w % tile_size) % tile_size)
        padded_h = orig_h + ((tile_size - orig_h % tile_size) % tile_size)
        sr_padded = stitch_patches_hann(patches, (padded_w, padded_h), self.device, tile_size)
        return sr_padded[:, :orig_h, :orig_w]

    def save_image(self, tensor, save_path):
        image = (tensor * self.std + self.mean).clamp(0.0, 1.0)
        ToPILImage()(image.cpu()).save(save_path)


def maybe_build_lpips(device):
    try:
        import lpips
    except ImportError as exc:
        raise RuntimeError("LPIPS requested but lpips is not installed.") from exc
    return lpips.LPIPS(net="vgg").to(device)


def maybe_build_niqe(device):
    try:
        import pyiqa
    except ImportError as exc:
        raise RuntimeError("NIQE requested but pyiqa is not installed.") from exc
    return pyiqa.create_metric("niqe").to(device)


def compute_reference_metrics(gt_tensor, pred_tensor):
    gt_np = gt_tensor.cpu().numpy()
    pred_np = pred_tensor.cpu().numpy()
    return {
        "psnr": float(psnr_metric(gt_np, pred_np, data_range=1.0)),
        "ssim": float(
            ssim_metric(
                gt_tensor.permute(1, 2, 0).cpu().numpy(),
                pred_tensor.permute(1, 2, 0).cpu().numpy(),
                channel_axis=-1,
                data_range=1.0,
            )
        ),
    }


def append_mean_row(rows):
    metric_keys = [key for key in rows[0].keys() if key not in {"image"}]
    mean_row = {"image": "__mean__"}
    for key in metric_keys:
        values = [row[key] for row in rows if row.get(key) is not None]
        mean_row[key] = float(sum(values) / len(values)) if values else None
    rows.append(mean_row)


def main():
    args = parse_args()
    device = args.device or default_device()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    input_paths = list_images(args.image_dir)
    if not input_paths:
        raise ValueError(f"No images found in {args.image_dir}")

    gt_paths = list_images(args.gt_dir) if args.gt_dir else None
    pairs = pair_image_lists(input_paths, gt_paths, args.pair_mode) if gt_paths else [(path, None) for path in input_paths]

    inferencer = RefocusInferencer(
        args.checkpoint,
        args.vit_model,
        device,
        num_experts=args.num_experts,
        top_k=args.top_k,
    )
    lpips_fn = maybe_build_lpips(device) if args.compute_lpips and gt_paths else None
    niqe_fn = maybe_build_niqe(device) if args.compute_niqe else None

    metrics_rows = []
    lr_output_dir = output_dir / "LR"
    if args.save_inputs:
        lr_output_dir.mkdir(exist_ok=True)

    for input_path, gt_path in pairs:
        input_image = Image.open(input_path).convert("RGB")
        sr_tensor = inferencer.run_full_image(input_image, tile_size=args.tile_size, overlap=args.overlap)
        output_path = output_dir / input_path.name
        inferencer.save_image(sr_tensor, output_path)

        if args.save_inputs:
            input_image.save(lr_output_dir / input_path.name)

        row = {"image": input_path.name}

        input_tensor = TF.to_tensor(input_image).to(device)
        sr_tensor_norm = TF.to_tensor(Image.open(output_path).convert("RGB")).to(device)

        if niqe_fn is not None:
            row["input_niqe"] = float(niqe_fn(input_tensor.unsqueeze(0)).item())
            row["output_niqe"] = float(niqe_fn(sr_tensor_norm.unsqueeze(0)).item())

        if gt_path is not None:
            gt_tensor = TF.to_tensor(Image.open(gt_path).convert("RGB")).to(device)
            if gt_tensor.shape[-2:] != input_tensor.shape[-2:]:
                gt_for_input = torch.nn.functional.interpolate(
                    gt_tensor.unsqueeze(0),
                    size=input_tensor.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                ).squeeze(0)
            else:
                gt_for_input = gt_tensor

            if gt_tensor.shape[-2:] != sr_tensor_norm.shape[-2:]:
                gt_for_output = torch.nn.functional.interpolate(
                    gt_tensor.unsqueeze(0),
                    size=sr_tensor_norm.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                ).squeeze(0)
            else:
                gt_for_output = gt_tensor

            row.update({f"input_{k}": v for k, v in compute_reference_metrics(gt_for_input, input_tensor).items()})
            row.update({f"output_{k}": v for k, v in compute_reference_metrics(gt_for_output, sr_tensor_norm).items()})

            if lpips_fn is not None:
                gt_lp = gt_for_output.unsqueeze(0) * 2 - 1
                input_lp = input_tensor.unsqueeze(0) * 2 - 1
                output_lp = sr_tensor_norm.unsqueeze(0) * 2 - 1
                row["input_lpips"] = float(lpips_fn(gt_lp, input_lp).item())
                row["output_lpips"] = float(lpips_fn(gt_lp, output_lp).item())

        metrics_rows.append(row)
        print(json.dumps(row, sort_keys=True))

    if metrics_rows:
        append_mean_row(metrics_rows)
        metrics_path = output_dir / args.metrics_csv
        summary_path = output_dir / args.summary_json

        fieldnames = []
        for row in metrics_rows:
            for key in row.keys():
                if key not in fieldnames:
                    fieldnames.append(key)

        with metrics_path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(metrics_rows)

        with summary_path.open("w") as handle:
            json.dump(metrics_rows[-1], handle, indent=2)

        print(f"Saved metrics to {metrics_path}")
        print(f"Saved summary to {summary_path}")


if __name__ == "__main__":
    main()
