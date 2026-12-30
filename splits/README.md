# Fruit-counting splits

## 404-image configuration

Run [prepare_splits_404.py](../prepare_splits_404.py) on the pre-partitioned dataset to generate `404/train.txt`, `404/val.txt` and `404/test.txt`. The original image counts must be 282, 61 and 61, respectively. The training list also includes any validated saved augmentations. The script recognizes the suffixes `_bright`, `_flip`, `_crop`, `_rot<number>` and `_translate`. Use these suffixes only for derived files, with the original stem as the prefix.

## Archived paired runs

The three lists directly in this directory identify the crown images used in the paired CCTrans and
SapFruitNet fruit-counting experiments. They do not describe the separate
crown-detection dataset.

| File | Directory relative to part_A_final | Images |
| --- | --- | ---: |
| [train.txt](train.txt) | `train_data/images/` | 978 |
| [val.txt](val.txt) | `val_data/images/` | 61 |
| [test.txt](test.txt) | `test_data/images/` | 61 |

Each line is one image filename, including its extension. Match each
image to the file with the same stem and a `.mat` extension in the
corresponding subset's `ground_truth/` directory. Keep the subset and
extension when identifying an image. Numeric stems can recur in different
subsets and are not tree identifiers.

The training list contains 248 original files and 730 saved augmentations
(248 brightness adjustments, 248 flips and 234 crops). It excludes 22
candidate training files flagged during checks for possible overlap or
annotation issues. Validation and test lists contain no augmented files.
Use only the listed files for each subset. If any are missing, check the
dataset version before running the experiment.

The [data license](../LICENSE) is CC BY 4.0.
