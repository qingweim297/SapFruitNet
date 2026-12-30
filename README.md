# SapFruitNet

Official implementation accompanying the manuscript:

**An efficient framework for Sapindus mukorossi Gaertn. fruit counting across ripening stages in drone imagery using crown detection and density regression**

## Overview

SapFruitNet is a density-regression-based deep learning framework developed for fruit counting in individual *Sapindus mukorossi* trees from UAV RGB imagery under complex field conditions. The workflow covers UAV image preprocessing, density-map generation, model training, patch-based inference, quantitative evaluation, and density-map visualization.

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
* Visualization of predicted and ground-truth density maps.
* Reproducible training and evaluation scripts.

## Environment

Install dependencies with:

```bash
pip install -r requirements.txt
```

## Dataset Preparation

The dataset used in this study consists of UAV RGB images of *S. mukorossi* trees acquired under different phenological stages, imaging scales, fruit densities, illumination conditions, and canopy backgrounds.

Before training:

1. Prepare the original UAV images and point annotations.
2. Generate the corresponding ground-truth density maps.
3. Split the dataset into training, validation, and test subsets at the original-image level.
4. Apply data augmentation only to the training subset.
5. Update dataset paths in the training and testing scripts.

## Training

Download the ImageNet-pretrained `alt_gvt_large.pth` from the [official Twins Model Zoo](https://github.com/Meituan-AutoML/Twins#model-zoo) under Image Classification → ALTGVT-Large. Place it at `Networks/alt_gvt_large.pth`.

From the repository root, run:

```bash
python train.py --arch mlp_lite --data-dir dataset/part_A_final
```

Use the [split lists](splits/README.md) to prepare `train_data`, `val_data`, and `test_data` under `dataset/part_A_final`. Each split needs `images/` (JPG or PNG) and `ground_truth/` (matching MAT files). Training uses `train_data` and selects checkpoints by MAE on `val_data`. Reserve `test_data` for final evaluation.

## Testing

Download `best.pth` from the Trained Model Checkpoint section and place it in the repository root.

```bash
python test_image_patch.py --arch mlp_lite --model-path best.pth --data-path dataset/part_A_final --pred-density-map-path pred_maps
```

The script reports fruit-count estimates and saves predicted density maps as `.npy` files under `pred_maps/`.

## Visualization

Use `visualize_density.py` to generate side-by-side comparison materials for a single image. The script saves the predicted density heatmap (`pred_map.png`) and the ground-truth density heatmap (`gt_dmap.png`) under `vis/`.

The script takes an input image and a trained checkpoint through `--image_path` and `--weight_path`. It also requires the corresponding `.mat` point annotation and a precomputed ground-truth `.npy` density map in `density_maps_constant15/`.

## Experimental Results

|Method|MAE|RMSE|
|-|-:|-:|
|CAN|198.75|286.65|
|CSRNet|143.09|215.28|
|DM-Count|97.36|156.42|
|CCTrans|79.21|126.12|
|**SapFruitNet**|**66.18**|**118.99**|

## Dataset and Pretrained Model

The dataset and the best-performing SapFruitNet model checkpoint used in this study are available at the following links.

### Dataset

The dataset used for model training and evaluation can be downloaded from:

- **Baidu Netdisk:** https://pan.baidu.com/s/1oql1VqYrflQCrDvv89vvfg
- **Extraction code:** `b241`

### Trained Model Checkpoint

The trained SapFruitNet checkpoint (`best.pth`) is available for download.

- **Baidu Netdisk:** [Download the checkpoint](https://pan.baidu.com/s/1OMlHAMsRq6eDXPSNa2EBBw?pwd=aia5)
- **Extraction code:** `aia5`

The checkpoint can be used for model evaluation and fruit density map prediction. See the Testing section for usage.
