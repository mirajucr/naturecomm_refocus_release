# SEM Refocusing Inference Release

This folder contains standalone inference code for SEM refocusing, optional paired evaluation, and three reviewer-release checkpoints.

## Reviewer Release Note

The reviewer-release checkpoints in this package use a 4-expert MAE-MoE model and were trained on approximately one third of the non-private data available for the full study.

The full model release is planned separately after the remaining privacy review and approval steps are complete.

## What This Code Does

`refocus_inference.py` runs sliding-window inference on defocused SEM images using the released MAE-MoE refocusing model. It can also evaluate outputs against paired focused ground truth images when `--gt_dir` is provided.

## Environment

Create a Python environment and install:

```bash
pip install torch torchvision
pip install -r requirements.txt
```

If you need a specific CUDA build of PyTorch, install the appropriate `torch` and `torchvision` pair first using the official PyTorch instructions for your system, then install `requirements.txt`.

If you prefer Conda, use:

```bash
conda env create -f environment.yml
conda activate sem-refocus-release
```

If you want to run fully offline, download or copy the Hugging Face ViT-MAE large model into:

```text
checkpoints/vit-mae-large/
```

Then run with:

```bash
TRANSFORMERS_OFFLINE=1 python refocus_inference.py ... --vit_model checkpoints/vit-mae-large
```

## Reviewer Checkpoints

Download the reviewer checkpoints from:

`https://drive.google.com/drive/folders/1V3yzRBqvQicnYk-yjKXr_Cy3moQ9ydqT?usp=share_link`

Place the downloaded files in `checkpoints/` with these filenames:

- `zero_shot_e4_public_review.ckpt`
- `fine_tuned_edge10_e4_public_review.ckpt`
- `fine_tuned_charb_e4_public_review.ckpt`

## Public Eval Subset

The included sample evaluation set contains 3 defocus images and 3 focus images:

- Defocus:
  `Zn-based_24HP_under_00.tif`
- Defocus:
  `Zn-based_30nm HP_under_01.tif`
- Defocus:
  `aligned_20k_on_Focus_Fast__q001.png`
- Focus:
  `Zn-based_24HP_focus_00.tif`
- Focus:
  `Zn-based_30nm HP_focus_01.tif`
- Focus:
  `ref_20k_on_Focus_Slow__q003.jpg`

These files are aligned by position, not by identical filename, so use `--pair_mode index`.

## Example: Zero-Shot Inference

```bash
TRANSFORMERS_OFFLINE=1 python refocus_inference.py \
  --checkpoint checkpoints/zero_shot_e4_public_review.ckpt \
  --vit_model checkpoints/vit-mae-large \
  --num_experts 4 \
  --top_k 1 \
  --image_dir sample_eval_data/defocus \
  --gt_dir sample_eval_data/focus \
  --output_dir outputs/zero_shot_eval \
  --pair_mode index \
  --save_inputs
```

## Example: Fine-Tuned Inference

```bash
TRANSFORMERS_OFFLINE=1 python refocus_inference.py \
  --checkpoint checkpoints/fine_tuned_edge10_e4_public_review.ckpt \
  --vit_model checkpoints/vit-mae-large \
  --num_experts 4 \
  --top_k 1 \
  --image_dir sample_eval_data/defocus \
  --gt_dir sample_eval_data/focus \
  --output_dir outputs/fine_tuned_edge10_eval \
  --pair_mode index \
  --save_inputs \
  --compute_lpips \
  --compute_niqe
```

## Example: Charbonnier-Only Fine-Tuned Inference

```bash
TRANSFORMERS_OFFLINE=1 python refocus_inference.py \
  --checkpoint checkpoints/fine_tuned_charb_e4_public_review.ckpt \
  --vit_model checkpoints/vit-mae-large \
  --num_experts 4 \
  --top_k 1 \
  --image_dir sample_eval_data/defocus \
  --gt_dir sample_eval_data/focus \
  --output_dir outputs/fine_tuned_charb_eval \
  --pair_mode index \
  --save_inputs \
  --compute_lpips \
  --compute_niqe
```

## Important Arguments

- `--checkpoint`: released model checkpoint to run
- `--vit_model`: Hugging Face model id or local ViT-MAE directory
- `--num_experts`: MoE expert count for the checkpoint, default `4`
- `--top_k`: number of routed experts, default `1`
- `--image_dir`: folder containing defocused SEM images
- `--gt_dir`: optional folder containing focused targets
- `--output_dir`: folder to save restored outputs and metrics
- `--pair_mode`: `index` or `name`
- `--tile_size`: default `224`
- `--overlap`: default `8`

## Output Files

When evaluation is enabled, the script writes:

- restored images to `output_dir/`
- optional copied inputs to `output_dir/LR/`
- per-image metrics to `output_dir/metrics.csv`
- averaged summary metrics to `output_dir/summary.json`

## Notes

- The reviewer-release checkpoints use a 4-expert MAE-MoE configuration with `k=1`.
- The loader supports both zero-shot and fine-tuned checkpoint layouts.
