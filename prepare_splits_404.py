"""Validate an existing 282/61/61 crown split and export its file lists."""

import argparse
import hashlib
import re
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.io import loadmat


EXPECTED = {"train": 282, "val": 61, "test": 61}
AUGMENTATION = re.compile(r"_(bright|flip|crop|rot[+-]?\d+|translate)$", re.I)


def collect(root, split, expected):
    folder = root / (split + "_data") / "images"
    images = sorted(p for p in folder.iterdir()
                    if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    stems = {p.stem.casefold() for p in images}
    if len(images) != len(stems):
        raise ValueError(f"{split}: duplicate image stems would share a MAT file")
    originals = {stem for stem in stems if not AUGMENTATION.search(stem)}
    if split != "train" and len(stems) != len(originals):
        raise ValueError(f"{split}: saved augmentations are not allowed")
    if len(originals) != expected:
        raise ValueError(f"{split}: expected {expected} originals, found {len(originals)} "
                         f"among {len(images)} files. Check the dataset version.")
    for stem in stems - originals:
        if AUGMENTATION.sub("", stem) not in originals:
            raise ValueError(f"{split}: missing training original for {stem}")
    return images


def validate_image(image, seen):
    label = image.parent.parent / "ground_truth" / (image.stem + ".mat")
    if not label.is_file():
        raise FileNotFoundError(label)
    with Image.open(image) as im:
        width, height = im.size
        digest = hashlib.sha256(im.convert("RGB").tobytes()).digest()
    if digest in seen:
        raise ValueError(f"Duplicate RGB image: {seen[digest]} and {image}")
    seen[digest] = image
    mat = loadmat(str(label))
    if np.any(mat.get("is_pseudo_label", 0)):
        raise ValueError(f"Pseudo-label found: {label}")
    record = mat["image_info"][0, 0][0, 0]
    points = np.asarray(record[0], dtype=float)
    if (points.ndim != 2 or points.shape[1] != 2
            or len(points) != record[1].item()
            or not np.all((points >= 0) & (points < [width, height]))):
        raise ValueError(f"Invalid fruit points or count: {label}")


def prepare(root, output):
    lists = {s: collect(root, s, n) for s, n in EXPECTED.items()}
    seen = {}
    for images in lists.values():
        for image in images:
            validate_image(image, seen)
    contents = {output / (s + ".txt"): "".join(p.name + "\n" for p in images)
                for s, images in lists.items()}
    for path, text in contents.items():
        if path.exists() and path.read_text(encoding="utf-8-sig") != text:
            raise FileExistsError(f"Refusing to replace {path}. Choose a new --output.")
    output.mkdir(parents=True, exist_ok=True)
    for path, text in contents.items():
        if not path.exists():
            with path.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(text)
        print(f"{path}: {EXPECTED[path.stem]} original images, {len(lists[path.stem])} files")
    print(f"Verified {sum(EXPECTED.values())} original crown images.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("dataset/part_A_final"))
    parser.add_argument("--output", type=Path, default=Path("splits/404"))
    args = parser.parse_args()
    try:
        prepare(args.data_dir, args.output)
    except (ValueError, OSError, KeyError, IndexError) as exc:
        parser.error(str(exc))
