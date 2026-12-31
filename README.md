# SapFruitNet

Official implementation accompanying the manuscript:

**An efficient framework for Sapindus mukorossi Gaertn. fruit counting across ripening stages in drone imagery using crown detection and density regression**

## Overview

SapFruitNet is a density-regression-based deep learning framework developed for fruit counting in individual *Sapindus mukorossi* trees from UAV RGB imagery under complex field conditions. The workflow covers UAV image preprocessing, training with fruit-point annotations, patch-based inference, quantitative evaluation, and density-map visualization.

[Download the dataset and trained model from Zenodo](#dataset-and-pretrained-model)

## Web Demo

Try SapFruitNet in your browser at <https://yunlongzhang0826-sapfruitnet.static.hf.space/?v=5>. No local installation is required.

Select **Load sample** or choose your own image. Under **Input mode**, choose the option that matches your image.

| Input mode | What the platform does |
| --- | --- |
| **Automatic tree detection (UAV image)** | YOLOv13s detects individual tree crowns in a drone image. SapFruitNet estimates the visible fruit count for each crop and reports the total for the image. |
| **Whole image as one crown (cropped image)** | SapFruitNet counts visible fruits directly in a single crown image, skipping crown detection. |

Run the selected mode, then choose a crown to compare the crop, predicted density map, and overlay. Select **Download results ZIP** to save the images, density maps, and counts.

### Example

- **Top panel.** The detector identified 23 individual tree crowns in a UAV image and automatically extracted 23 single-tree images for subsequent fruit counting.
- **Bottom panel.** One extracted crown image was uploaded for single-tree fruit counting. SapFruitNet estimated **80 visible fruits**. The platform displays the original crown image, the predicted density map, and the corresponding density-map overlay.

![SapFruitNet detects 23 crowns in a UAV image (top) and estimates 80 visible fruits in a single crown (bottom).](docs/images/sapfruitnet-web-demo.png)

### Video Demonstration

Watch the step-by-step demonstration of the SapFruitNet web platform,
covering automatic crown detection, individual crown extraction,
fruit counting, density map visualization, and result export.

[![SapFruitNet web platform video demonstration](https://img.youtube.com/vi/r0NtMPcSfek/hqdefault.jpg)](https://youtu.be/r0NtMPcSfek)

▶ [Watch the full demonstration on YouTube](https://youtu.be/r0NtMPcSfek)

## Main Features

* UAV-based fruit counting under heterogeneous forest-canopy backgrounds.
* Density-regression-based estimation for small, clustered, and partially occluded fruits.
* Patch-based inference for high-resolution UAV images.
* Visualization of predicted density maps and annotated fruit locations.
* Reproducible training and evaluation scripts.

## Environment

Install dependencies with:

```bash
pip install -r requirements.txt
```

## Dataset Preparation

The dataset used in this study consists of UAV RGB images of *S. mukorossi* trees acquired under different phenological stages, imaging scales, fruit densities, illumination conditions, and canopy backgrounds.

### 404-image fruit-counting configuration

The following workflow expects 404 original crown images, partitioned before augmentation. Only the training subset may include additional saved augmentations.

| Subset | Original images | Directory under `dataset/part_A_final/` |
| --- | ---: | --- |
| Training | 282 | `train_data/` |
| Validation | 61 | `val_data/` |
| Test | 61 | `test_data/` |
| **Total** | **404** | |

Each subset needs `images/` (JPG, JPEG or PNG) and `ground_truth/` (a matching MAT file for each image). Keep the assigned subsets and filenames. From the repository root, validate the files and create the three lists in `splits/404/`:

```bash
python prepare_splits_404.py --data-dir dataset/part_A_final --output splits/404
```

The script checks the original counts, exact RGB duplicates and annotation coordinates. It preserves the existing partition and stops if a check fails. Review source-image and tree identities separately to rule out near-duplicates. See [split conventions and the archived experiment lists](splits/README.md).

Training reads fruit-point annotations from the MAT files. It constructs a discrete count map for each training patch in memory. No precomputed ground-truth density maps are required. The model predicts density maps at inference time.

## Training

Download the ImageNet-pretrained `alt_gvt_large.pth` from the [official Twins Model Zoo](https://github.com/Meituan-AutoML/Twins#model-zoo) under Image Classification → ALTGVT-Large. Place it at `Networks/alt_gvt_large.pth`.

From the repository root, run:

```bash
python train.py --arch mlp_lite --data-dir dataset/part_A_final --split-dir splits/404 --ckpt-root ckpts_404_seed0 --batch-size 8 --val-batch 8 --num-workers 0 --seed 0 --max-epoch 2000 --val-epoch 10 --save-ckpt 0
```

The command trains SapFruitNet on 256 × 256 patches with AdamW (learning rate 1e-5, weight decay 1e-4). It selects checkpoints by the lowest MAE on `val_data` every 10 epochs. Reserve `test_data` for final evaluation. For CCTrans, use `--arch full`. For the second run, use `--seed 1` and a separate checkpoint directory such as `--ckpt-root ckpts_404_seed1`.

## Testing

For a new 404-image run, place its validation-selected checkpoint at `best.pth` or specify its path below. Use the same split directory as in training.

```bash
python test_image_patch.py --arch mlp_lite --model-path best.pth --data-path dataset/part_A_final --split-dir splits/404 --batch-size 8 --pred-density-map-path pred_maps
```

To evaluate the archived SapFruitNet seed 0 checkpoint with its original test list, use `--split-dir splits` instead. Omitting `--split-dir` scans all files in the respective image folder.

The script reports fruit-count estimates and saves predicted density maps as `.npy` files under `pred_maps/`.

## Visualization

For each test image, use `pred_maps/<stem>.npy` for the predicted density heatmap and `test_data/ground_truth/<stem>.mat` for the annotated fruit locations. The optional legacy script `visualize_density.py` expects an additional reference heatmap and is not used by the training or evaluation commands above.

## Experimental Results

The CCTrans and SapFruitNet scores below are from the archived seed 0 runs using the [original experiment lists](splits/README.md). The 404-image configuration above requires a separate training and evaluation run.

|Method|MAE|RMSE|
|-|-:|-:|
|CAN|198.75|286.65|
|CSRNet|143.09|215.28|
|DM-Count|97.36|156.42|
|CCTrans|79.21|126.12|
|**SapFruitNet**|**66.18**|**118.99**|

## Dataset and Pretrained Model

### Zenodo downloads (version 1.0.0)

[DOI: 10.5281/zenodo.25822500](https://doi.org/10.5281/zenodo.25822500)

| Download | Contents | Size |
| --- | --- | ---: |
| [Fruit-counting dataset](https://zenodo.org/records/25822500/files/SapFruitNet_counting_data.zip?download=1) | Crown images, point annotations, split lists and file manifest | 465.29 MB |
| [SapFruitNet checkpoint](https://zenodo.org/records/25822500/files/SapFruitNet_counting_checkpoints.zip?download=1) | `best.pth` (seed 0, epoch 1980) | 322.95 MB |

The archive contains **370 original crown images** (248 training, 61 validation and 61 test) and 730 augmented training images. The [archived split lists](splits/README.md) correspond to this dataset. The 404-image configuration described above is separate.

Extract the dataset into `dataset/` and the checkpoint into the repository root. To evaluate the archived checkpoint on the 61 test images, run:

```bash
python test_image_patch.py --arch mlp_lite --model-path best.pth --data-path dataset/part_A_final --split-dir splits --batch-size 8 --pred-density-map-path pred_maps
```

For the Baidu Netdisk downloads below, verify the filenames against the [split lists](splits/README.md) before comparing results.

### Dataset (Baidu Netdisk)

The dataset used for model training and evaluation can be downloaded from:

- **Baidu Netdisk:** https://pan.baidu.com/s/1oql1VqYrflQCrDvv89vvfg
- **Extraction code:** `b241`

### Trained Model Checkpoint (Baidu Netdisk)

The trained SapFruitNet checkpoint (`best.pth`) is available for download.

- **Baidu Netdisk:** [Download the checkpoint](https://pan.baidu.com/s/1kJIGHBi-_H9x5DVTU5Awmw?pwd=f5z8 )
- **Extraction code:** `f5z8`

The checkpoint can be used for model evaluation and fruit density map prediction. See the Testing section for usage.

## Licensing

The [data license](LICENSE) covers the authors’ original fruit-counting images, annotations and split lists under CC BY 4.0. It does not cover software, model weights or third-party material.
