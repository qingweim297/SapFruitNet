# Fruit-counting splits

These lists identify the crown images used in the paired CCTrans and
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
