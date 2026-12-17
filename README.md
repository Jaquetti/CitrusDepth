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

## Results

Numbers from the master's dissertation (UTFPR, 2026). All models were evaluated with the same code against the
projected LiDAR, on 1,000 frames of the test partition (Field One of CitrusFarm, the same field as the training
data) and 1,000 frames of out-of-split bags (sequence 06, Field Three, a denser field of the same farm that was not
used in training). The reference models were used as released, without adaptation to the orchard.

**Absolute metric depth** (`--align none`, test partition):

| Model | Params | AbsRel ↓ | SqRel ↓ | RMSE (m) ↓ | RMSElog ↓ | SILog ↓ | δ1 ↑ | δ2 ↑ | δ3 ↑ |
|---|---|---|---|---|---|---|---|---|---|
| **CitrusDepth-S** | 5.66M | 0.2033 | **1.2969** | **6.1534** | **0.3368** | **33.07** | 0.7129 | **0.8955** | **0.9428** |
| **CitrusDepth-M** | 9.91M | **0.2003** | 1.3143 | 6.3085 | 0.3394 | 33.29 | **0.7159** | 0.8943 | 0.9420 |
| DepthPro | | 0.8042 | 73.398 | 10.981 | 1.0684 | 46.41 | 0.0494 | 0.1306 | 0.2900 |
| DA3 Metric Large (teacher) | | 1.3524 | 10.269 | 8.8358 | 0.8609 | 43.95 | 0.0863 | 0.1973 | 0.3498 |
| ZoeDepth-NK | | 6.3048 | 134.52 | 23.277 | 1.9392 | 57.71 | 0.0210 | 0.0456 | 0.0653 |
| DA-V2 Metric Small | | 7.9738 | 238.29 | 32.815 | 2.1427 | 54.14 | 0.0219 | 0.0394 | 0.0535 |
| DA-V2 Metric Large | | 9.3382 | 320.87 | 38.996 | 2.2894 | 50.67 | 0.0129 | 0.0260 | 0.0387 |

**Another field** (`--align none`):

| Model | AbsRel, test partition | AbsRel, other field | δ1, test partition | δ1, other field |
|---|---|---|---|---|
| **CitrusDepth-S** | **0.2033** | **0.2001** | **0.7129** | **0.6375** |
| DepthPro | 0.8042 | 0.6183 | 0.0494 | 0.0075 |
| DA3 Metric Large | 1.3524 | 1.2777 | 0.0863 | 0.0630 |

The metric scale holds in the other field. With per-frame median scale alignment, which leaves only the error in
geometry, CitrusDepth-S beats its teacher on the test partition (AbsRel 0.1912 against 0.2323) but not on the other
field (0.2123 against 0.1895).

**Predictions of the final model** (CitrusDepth-S) on the best, median and worst test frames. Prediction and LiDAR
share the color scale of each row, in metres:

![Qualitative results](docs/images/qualitative_final.jpg)

The LiDAR has no returns from the sky, so the depth model places it at a finite distance (about 8 to 11 m in these
frames); the traversability head below identifies those pixels.

**Point clouds** from the predicted depth and the camera intrinsics, without any alignment (LiDAR in red):

<img src="docs/images/nuvens.jpg" alt="Point clouds" width="70%">

**Traversability head** (sky, ground, canopy) trained on the frozen depth model, in mIoU against the masks of the
labeling model:

| | Validation | Test partition | Other field |
|---|---|---|---|
| Positional prior | 0.7455 | – | 0.6698 |
| ImageNet trunk | 0.6742 | – | 0.6735 |
| Depth encoder, random decoder | 0.8033 | – | 0.7604 |
| **Depth trunk (proposed)** | **0.9751** | **0.9692** | **0.9547** |

![Segmentation](docs/images/qualitative_seg.jpg)

**Embedded inference** on a Jetson AGX Xavier (TensorRT, FP16, one image at a time):

| Configuration | GPU time | FPS | Memory |
|---|---|---|---|
| CitrusDepth-S, 1280×720, depth only | 56.25 ms | 17.57 | 135 MiB |
| CitrusDepth-S, 1280×720, + head without normalization (adopted) | 60.27 ms | 16.38 | 153 MiB |
| CitrusDepth-S, 640×360, + head with normalization | 17.29 ms | 57.76 | 51 MiB |
| CitrusDepth-M, 1280×720, depth only | 61.81 ms | 15.99 | 170 MiB |

Both models run above the ~10 Hz of the dataset cameras at 1280×720. The model is metric only at the training
resolution: at 640×360 the depths are scaled by about 1.64 and, even after correcting that constant, accuracy drops.

Images over the CitrusFarm dataset (Teng et al., 2023).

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

| Model | `--encoder` | encoder | decoder | total |
|---|---|---|---|---|
| CitrusDepth-S | `mobilenetv3_large_100` | 2.97M | 2.69M | 5.66M |
| CitrusDepth-M | `mobilenetv4_conv_medium` | 7.20M | 2.71M | 9.91M |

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
