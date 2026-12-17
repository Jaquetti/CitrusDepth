# CitrusDepth: Efficient Monocular Metric Depth Estimation for Citrus Orchards

Code for a lightweight monocular metric depth estimator for citrus orchards, trained in two stages:

1. **Geometric distillation:** a large teacher (Depth Anything 3 Metric Large) is distilled into a small student
   (a [timm](https://github.com/huggingface/pytorch-image-models) encoder such as MobileNetV3/V4 plus a U-Net decoder).
2. **Metric refinement with LiDAR:** the student is fine-tuned with the sparse LiDAR projected into the camera as a
   metric anchor, starting from a teacher cache aligned to the LiDAR scale.

An optional third stage trains a segmentation head on top of the frozen depth backbone. The model can be exported to
ONNX for embedded deployment (Jetson).

![Architecture](arquitetura_citrusdepth.png)

> The data come from the public CitrusFarm dataset (Teng et al., 2023, *Multimodal Dataset for Localization, Mapping
> and Crop Monitoring in Citrus Tree Farms*), which is not redistributed here. No checkpoints are included.

## Repository layout

```
agridepth/                    core package, the single source of truth
  model.py                    architecture and checkpoint loading
  losses.py                   all losses (stages 1 and 2)
  data.py                     RGB + teacher + LiDAR dataset
  splits.py                   leak-free train/val/test splits
  metrics.py, trainer.py, teacher.py, ema.py, train_utils.py, viz.py
data_preparation/
  create_dataset.py           CitrusFarm ROS bags -> RGB, projected LiDAR depth and validity masks
  align_cache_with_lidar.py   aligns the teacher cache to the LiDAR scale
  shrink_teacher_cache.py     resizes an existing teacher cache
stage1_distillation/          stage 1 CLI (teacher cache + student training)
stage2_lidar_finetune/        stage 2 CLI
stage3_seg_head/              segmentation head on the frozen backbone
evaluation/eval_with_gt.py    multi-model evaluation against projected LiDAR
inference/                    inference, ONNX export and a Colab notebook
deployment/                   ONNX export, resolution sweep and TensorRT engine check
tests/                        unit tests for losses, metrics and validation
```

Comments, docstrings and CLI help are in Portuguese.

## Installation

Python 3.11. With [uv](https://docs.astral.sh/uv/):

```bash
uv sync                       # core: torch, timm, numpy, opencv, pillow, matplotlib
uv sync --extra eval          # + transformers, for the HuggingFace baselines in the evaluation
uv sync --extra onnx          # + onnx/onnxsim, for the export
uv sync --extra data-prep     # + rosbags, to build the dataset from the bags
```

or `pip install -e ".[eval,onnx,data-prep]"`. The teacher (Depth Anything 3) is installed from its
[official repository](https://github.com/ByteDance-Seed/Depth-Anything-3).

## Pipeline

Paths below are examples.

### 0. Dataset and splits

```bash
python data_preparation/create_dataset.py \
    --base-bag /data/base_2023-07-18.bag --zed-bag /data/zed_2023-07-18.bag \
    --kalibr-yaml calibration/01-multi-cam-result.yaml \
    --lidar-cam-txt calibration/03-lidar-cam-result.txt \
    --outdir /data/citrus_lidar_dataset --max-frames 20000
# -> rgb/, depth_lidar/, mask_valid_lidar/, overlay_lidar/  ({bag_stem}_frame_{NNNNNN}.png)

python -m agridepth.splits --rgb_dir /data/citrus_lidar_dataset/rgb \
    --out /data/citrus_lidar_dataset/splits.json --mode temporal --ratios 0.7 0.15 0.15 --gap 30
```

Create the splits **before any training**. Consecutive frames are nearly identical, and the LiDAR used as ground
truth in the evaluation is also the stage 2 supervision, so a random per-frame split leaks test data into training.
`temporal` (default) cuts contiguous blocks per sequence with a gap; `group` sends whole sequences to one split;
`random` exists only to measure the effect of the leak.

### 1. Stage 1: distillation

```bash
torchrun --nproc_per_node=2 stage1_distillation/train_stage1.py cache-teacher \
    --rgb_dir /data/citrus_lidar_dataset/rgb --cache_dir /data/da3_cache_720p \
    --h 720 --w 1280 --teacher_variant large_metric --teacher_batch 8

torchrun --nproc_per_node=2 stage1_distillation/train_stage1.py train \
    --rgb_dir /data/citrus_lidar_dataset/rgb --cache_dir /data/da3_cache_720p \
    --split_file /data/citrus_lidar_dataset/splits.json --sky_mask_dir /data/sky_masks \
    --out_dir /data/checkpoints_stage1 --h 480 --w 640 \
    --epochs 100 --batch 16 --lr 3e-4 --fp16 --freeze_bn --encoder_freeze_epochs 10 \
    --encoder mobilenetv3_large_100 --best_by val_loss \
    --w_log_l1 1.0 --w_silog 3.5 --w_grad 0.35 --grad_scales 4
```

Use the same `--encoder` in every later step (stage 2, inference, export and evaluation).

### 2. Align the teacher cache to the LiDAR

```bash
python data_preparation/align_cache_with_lidar.py \
    --cache_dir /data/da3_cache_720p --rgb_dir /data/citrus_lidar_dataset/rgb \
    --lidar_depth_dir /data/citrus_lidar_dataset/depth_lidar \
    --output_cache_dir /data/da3_cache_720p_aligned \
    --split_file /data/citrus_lidar_dataset/splits.json \
    --scope frame --h 720 --w 1280 --min_depth 0.3 --max_depth 80.0
```

`--split_file` makes the global fallback scale use training frames only.

### 3. Stage 2: metric refinement with LiDAR

```bash
torchrun --nproc_per_node=2 stage2_lidar_finetune/train_stage2.py train \
    --rgb_dir /data/citrus_lidar_dataset/rgb --cache_dir /data/da3_cache_720p_aligned \
    --lidar_depth_dir /data/citrus_lidar_dataset/depth_lidar \
    --lidar_mask_dir /data/citrus_lidar_dataset/mask_valid_lidar \
    --split_file /data/citrus_lidar_dataset/splits.json --sky_mask_dir /data/sky_masks \
    --out_dir /data/checkpoints_stage2 --h 720 --w 1280 \
    --epochs 10 --batch 8 --lr 3e-5 --fp16 --freeze_bn --encoder_freeze_epochs 0 \
    --resume /data/checkpoints_stage1/best.pt --encoder mobilenetv3_large_100 --best_by val_AbsRel \
    --w_log_l1 1.0 --w_grad 0.35 --grad_scales 4 --w_lidar 1.0 --w_lidar_scale 0.5
```

### 4. Evaluation

```bash
python evaluation/eval_with_gt.py \
    --dataset_dir /data/citrus_lidar_dataset --depth_subdir depth_lidar --depth_fmt png16 \
    --split_file /data/citrus_lidar_dataset/splits.json --split test \
    --models "student:/data/checkpoints_stage2/best.pt" \
    --models da3_large_metric --models dav2_small_metric --models dav2_large_metric \
    --models zoe_nk --models depth_pro \
    --align none --n_samples 1000 --out_dir /data/eval_none --h 720 --w 1280
```

`--align none` is the absolute metric protocol; `--align median` evaluates normalized geometry. Models:
`student:path[:name[:encoder]]`, `da3_large_metric`, `dav2_small_metric`, `dav2_large_metric`, `zoe_nk`, `depth_pro`,
and relative models (`midas_*`, `dav1_*`, which need `--align median` or `lsq`).

### 5. Inference and ONNX export

```bash
python inference/infer.py --input images/ --checkpoint /data/checkpoints_stage2/best.pt \
    --output_dir predictions/ --h 720 --w 1280 --fp16
# per image: .npy (metres), .png (uint16, mm), _color.jpg

python inference/export_onnx.py --checkpoint /data/checkpoints_stage2/best.pt \
    --out citrusdepth_720p.onnx --h 720 --w 1280            # log-depth output
python inference/export_onnx.py --checkpoint /data/checkpoints_stage2/best.pt \
    --out citrusdepth_720p_metric.onnx --h 720 --w 1280 --metric --simplify
```

Run inference at the training resolution: metric depth depends on the apparent field of view.

## Model

The encoder is any timm backbone with `features_only`; the decoder is fixed: a U-Net with depthwise-separable
convolutions, GroupNorm and SiLU, a light ASPP at 1/32 and a head that predicts log-depth (`depth_m = exp(output)`).
BatchNorm exists only in the encoder and stays frozen during training.

| `--encoder` | encoder | decoder | total |
|---|---|---|---|
| `mobilenetv3_large_100` | 2.97M | 2.69M | 5.66M |
| `mobilenetv4_conv_medium` | 7.20M | 2.71M | 9.91M |

## Tests

Plain scripts, run from the repository root:

```bash
for f in tests/*.py; do python "$f"; done
```

## Citation

The paper is under review; the citation will be added here.

## License

[MIT](LICENSE). Depth Anything 3, the baselines and the CitrusFarm dataset keep their own licenses.

## Acknowledgements

This work was developed at LABIC (UTFPR), whose servers were used for training and evaluation.
