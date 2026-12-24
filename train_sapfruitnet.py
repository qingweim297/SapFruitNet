"""Run the three-module SapFruitNet variant. Use --check-only for a CPU smoke test."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "dataset" / "part_A_final"


def main():
    os.chdir(ROOT)
    check = "--check-only" in sys.argv
    if check:
        sys.argv.remove("--check-only")
    import train
    args = train.parse_args()
    args.arch = "mlp_lite"
    args.run_name = "SapFruitNet"
    if args.data_dir == "dataset/part_A_final":
        args.data_dir = str(DATA_DIR)
    os.environ["CUDA_VISIBLE_DEVICES"] = args.device.strip()
    args.num_workers = max(0, min(args.num_workers, 2))
    train.torch.backends.cudnn.benchmark = False
    train.install_efficient_factory(args.arch)
    print("SapFruitNet | arch=mlp_lite | data:", args.data_dir)

    def verify(model):
        config = (model.stem_type, tuple(model.global_attention_anchors),
                  type(model.regression).__name__, tuple(model.head_width))
        print("Stem, anchors, head, channels:", config)
        print("Parameters:", sum(p.numel() for p in model.parameters()))
        if config != ("conv", (3, 9, 15), "CompactRegression", (96, 48)):
            raise RuntimeError("Unexpected architecture")

    if check:
        train.torch.set_num_threads(3)
        model = train.ALTGVT.alt_gvt_large_eff(pretrained=True).eval()
        verify(model)
        with train.torch.no_grad():
            print("Output:", model(train.torch.zeros(1, 3, 256, 256))[0].shape)
        return
    if args.dataset.lower() in ("sha", "shb"):
        for split in ("train_data", "test_data"):
            folder = Path(args.data_dir) / split
            images = list((folder / "images").glob("*.jpg"))
            if not images:
                sys.exit(f"未找到训练或验证图像，请修改 DATA_DIR 或 --data-dir。当前检查目录 {folder / 'images'}")
            for image in images:
                label = folder / "ground_truth" / (image.name.split(".")[0] + ".mat")
                if not label.is_file():
                    sys.exit(f"缺少标注 {label}")
    trainer = train.Trainer(args)
    trainer.setup()
    verify(trainer.model)
    trainer.train()


if __name__ == "__main__":
    main()
