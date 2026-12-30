import argparse
import os

import torch

from Networks import ALTGVT, SapFruitNetEfficient
from train_helper_ALTGVT import Trainer


def str2bool(v):
    return v.lower() in ("yes", "true", "t", "1")


def parse_args():
    parser = argparse.ArgumentParser(description='Train')
    parser.add_argument('--data-dir', default='dataset/part_A_final', help='data path')
    parser.add_argument('--split-dir', help='Directory with split lists for sha/shb. Omit to scan all images.')
    parser.add_argument('--dataset', default='sha', help='dataset name: qnrf, nwpu, sha, shb, custom')
    parser.add_argument('--lr', type=float, default=1e-5, help='the initial learning rate')
    parser.add_argument('--weight-decay', type=float, default=1e-4, help='the weight decay')
    parser.add_argument('--resume', default='', type=str, help='the path of resume training model')
    parser.add_argument('--max-epoch', type=int, default=2000, help='max training epoch')
    parser.add_argument('--val-epoch', type=int, default=10, help='validation interval')
    parser.add_argument('--val-start', type=int, default=0, help='the epoch start to val')
    parser.add_argument('--batch-size', type=int, default=8,
                        help='train batch size (8G GPU usually uses 8)')
    parser.add_argument('--device', default='0', help='assign device')
    parser.add_argument('--num-workers', type=int, default=8, help='dataloader workers')
    parser.add_argument('--crop-size', type=int, default=256, help='training crop size')
    parser.add_argument('--wot', type=float, default=0.1, help='weight on OT loss')
    parser.add_argument('--wtv', type=float, default=0.01, help='weight on TV loss')
    parser.add_argument('--reg', type=float, default=10.0,
                        help='entropy regularization in sinkhorn')
    parser.add_argument('--num-of-iter-in-ot', type=int, default=100,
                        help='sinkhorn iterations')
    parser.add_argument('--norm-cood', type=int, default=0,
                        help='whether to normalize coordinates in OT distance')
    parser.add_argument('--run-name', default='SapFruitNet', help='run name for logging')
    parser.add_argument('--wandb', default=0, type=int, help='enable wandb')
    parser.add_argument('--arch', default='full', type=str,
                        choices=['full', 'stem', 'head', 'light', 'hybrid',
                                 'pconv', 'mlp', 'mlp_lite'],
                        help='full: original; light: CTS+DDH; hybrid/pconv: PConv variants; '
                             'mlp: attention-anchor + full head; mlp_lite: compact head')
    parser.add_argument('--tf32', default=1, type=int,
                        help='allow TF32 matmul on Ampere/Ada GPUs')
    parser.add_argument('--val-batch', default=16, type=int,
                        help='number of validation crops per batch')
    parser.add_argument('--lr-sched', default='none', type=str, choices=['none', 'cos'],
                        help='cos enables warmup + cosine decay')
    parser.add_argument('--warmup-epochs', default=0, type=int,
                        help='warmup epochs for cosine schedule')
    parser.add_argument('--patience', default=0, type=int,
                        help='early-stop patience; 0 disables it')
    parser.add_argument('--seed', default=0, type=int, help='random seed')
    parser.add_argument('--save-ckpt', default=1, type=int,
                        help='save one full checkpoint per epoch')
    parser.add_argument('--ckpt-root', default='ckpts', type=str, help='checkpoint root')

    args = parser.parse_args()

    if args.dataset.lower() == 'qnrf':
        args.crop_size = 512
    elif args.dataset.lower() == 'nwpu':
        args.crop_size = 384
        args.val_epoch = 50
    elif args.dataset.lower() == 'sha':
        args.crop_size = 256
    elif args.dataset.lower() == 'shb':
        args.crop_size = 512
    elif args.dataset.lower() == 'custom':
        args.crop_size = 256
    else:
        raise NotImplementedError
    return args


def install_efficient_factory(arch):
    """Route Trainer's non-full branch to the new architecture factory."""
    if arch not in ('hybrid', 'pconv', 'mlp', 'mlp_lite'):
        return
    original = ALTGVT.alt_gvt_large_eff

    def factory(pretrained=False, stem='conv', head='light', **kwargs):
        del stem, head, kwargs
        token = 'mlp' if arch in ('mlp', 'mlp_lite') else arch
        # The regression head converges much faster in short runs. The lite
        # variant keeps its topology but reduces activation-heavy widths.
        head_name = 'full' if arch in ('mlp', 'mlp_lite') else 'light'
        head_mid = 96 if arch == 'mlp_lite' else 256
        head_branch = 48 if arch == 'mlp_lite' else 128
        return SapFruitNetEfficient.build_efficient_model(
            pretrained=pretrained, token=token, head=head_name,
            head_mid=head_mid, head_branch=head_branch)
    ALTGVT.alt_gvt_large_eff = factory
    return original


if __name__ == '__main__':
    args = parse_args()

    # Windows DataLoader workers each reload the CUDA runtime.
    MAX_WORKERS_ON_WINDOWS = 2
    if os.name == 'nt' and args.num_workers > MAX_WORKERS_ON_WINDOWS:
        print('[warn] num_workers={} is too high on Windows; using {}'.format(
            args.num_workers, MAX_WORKERS_ON_WINDOWS))
        args.num_workers = MAX_WORKERS_ON_WINDOWS
    args.num_workers = max(0, args.num_workers)
    print('[info] num_workers = {}'.format(args.num_workers))

    torch.backends.cudnn.benchmark = False
    os.environ['CUDA_VISIBLE_DEVICES'] = args.device.strip()
    install_efficient_factory(args.arch)
    trainer = Trainer(args)
    trainer.setup()
    trainer.train()
