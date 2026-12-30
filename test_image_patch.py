import argparse
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import datasets.crowd as crowd
from Networks import ALTGVT, SapFruitNetEfficient


def tensor_divideByfactor(img_tensor, factor=32):
    _, _, h, w = img_tensor.size()
    h, w = int(h // factor * factor), int(w // factor * factor)
    return F.interpolate(img_tensor, (h, w), mode='bilinear', align_corners=True)


def cal_new_tensor(img_tensor, min_size=256):
    _, _, h, w = img_tensor.size()
    if min(h, w) < min_size:
        ratio_h, ratio_w = min_size / h, min_size / w
        if ratio_h >= ratio_w:
            return F.interpolate(
                img_tensor, (min_size, int(min_size / h * w)),
                mode='bilinear', align_corners=True)
        return F.interpolate(
            img_tensor, (int(min_size / w * h), min_size),
            mode='bilinear', align_corners=True)
    return img_tensor


parser = argparse.ArgumentParser(description='Evaluate SapFruitNet and export density maps')
parser.add_argument('--device', default='0', help='assign device')
parser.add_argument('--batch-size', type=int, default=8, help='crop batch size')
parser.add_argument('--crop-size', type=int, default=256, help='test crop size')
parser.add_argument('--model-path', type=str,
                    default='best_model_mae-46.64_epoch-172.pth')
parser.add_argument('--data-path', type=str, default='dataset/part_A_final')
parser.add_argument('--split-dir', help='Directory with split lists for sha/shb. Omit to scan all images.')
parser.add_argument('--dataset', type=str, default='sha',
                    help='dataset name: qnrf, nwpu, sha, shb, custom')
parser.add_argument('--arch', type=str, default='full',
                    choices=['full', 'stem', 'head', 'light',
                             'hybrid', 'pconv', 'mlp', 'mlp_lite'])
parser.add_argument('--pred-density-map-path', type=str, default='')


def build_model(arch):
    if arch == 'full':
        return ALTGVT.alt_gvt_large(pretrained=False)
    if arch in ('hybrid', 'pconv', 'mlp', 'mlp_lite'):
        token = 'mlp' if arch in ('mlp', 'mlp_lite') else arch
        head = 'full' if arch in ('mlp', 'mlp_lite') else 'light'
        return SapFruitNetEfficient.build_efficient_model(
            pretrained=False, token=token, head=head,
            head_mid=96 if arch == 'mlp_lite' else 256,
            head_branch=48 if arch == 'mlp_lite' else 128)
    return ALTGVT.alt_gvt_large_eff(
        pretrained=True,
        stem='conv' if arch in ('stem', 'light') else 'attn',
        head='light' if arch in ('head', 'light') else 'full',
    )


def test(args, isSave=True):
    os.environ['CUDA_VISIBLE_DEVICES'] = args.device
    device = torch.device('cuda')

    if args.dataset.lower() == 'qnrf':
        dataset = crowd.Crowd_qnrf(
            os.path.join(args.data_path, 'test'), args.crop_size, 8, method='val')
    elif args.dataset.lower() == 'nwpu':
        dataset = crowd.Crowd_nwpu(
            os.path.join(args.data_path, 'val'), args.crop_size, 8, method='val')
    elif args.dataset.lower() in ('sha', 'shb'):
        dataset = crowd.Crowd_sh(
            os.path.join(args.data_path, 'test_data'), args.crop_size, 8, method='val',
            split_dir=getattr(args, 'split_dir', None))
    elif args.dataset.lower() == 'custom':
        dataset = crowd.CustomDataset(
            args.data_path, args.crop_size, downsample_ratio=8, method='test')
    else:
        raise NotImplementedError

    dataloader = torch.utils.data.DataLoader(
        dataset, 1, shuffle=False, num_workers=0, pin_memory=True)

    model = build_model(args.arch).to(device)
    state = torch.load(args.model_path, map_location='cpu', weights_only=True)
    # Paired runs save the state dictionary alongside the epoch and validation MAE.
    model.load_state_dict(state.get('model', state))
    del state
    model.eval()

    latency = None
    if torch.cuda.is_available():
        dummy = torch.randn(1, 3, args.crop_size, args.crop_size, device=device)
        with torch.no_grad():
            for _ in range(2):
                model(dummy)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(5):
                model(dummy)
            torch.cuda.synchronize()
            latency = (time.perf_counter() - t0) / 5 * 1e3
        del dummy
        torch.cuda.empty_cache()
        print('Single-crop latency: {:.2f} ms'.format(latency))

    image_errs = []
    result = []
    for inputs, count, name in dataloader:
        with torch.no_grad():
            inputs = inputs.to(device)
            crop_imgs, crop_masks = [], []
            b, c, h, w = inputs.size()
            rh, rw = args.crop_size, args.crop_size

            for i in range(0, h, rh):
                gis = max(min(h - rh, i), 0)
                gie = min(h, i + rh)
                for j in range(0, w, rw):
                    gjs = max(min(w - rw, j), 0)
                    gje = min(w, j + rw)
                    crop_imgs.append(inputs[:, :, gis:gie, gjs:gje])
                    mask = torch.zeros([b, 1, h, w], device=device)
                    mask[:, :, gis:gie, gjs:gje].fill_(1.0)
                    crop_masks.append(mask)

            crop_imgs = torch.cat(crop_imgs, dim=0)
            crop_masks = torch.cat(crop_masks, dim=0)
            crop_preds = []
            nz = crop_imgs.size(0)
            for i in range(0, nz, args.batch_size):
                crop_pred, _ = model(crop_imgs[i:min(nz, i + args.batch_size)])
                _, _, h1, w1 = crop_pred.size()
                crop_pred = F.interpolate(
                    crop_pred, size=(h1 * 8, w1 * 8),
                    mode='bilinear', align_corners=True) / 64
                crop_preds.append(crop_pred)
            crop_preds = torch.cat(crop_preds, dim=0)

            idx = 0
            pred_map = torch.zeros([b, 1, h, w], device=device)
            for i in range(0, h, rh):
                gis = max(min(h - rh, i), 0)
                gie = min(h, i + rh)
                for j in range(0, w, rw):
                    gjs = max(min(w - rw, j), 0)
                    gje = min(w, j + rw)
                    pred_map[:, :, gis:gie, gjs:gje] += crop_preds[idx]
                    idx += 1

            mask = crop_masks.sum(dim=0).unsqueeze(0)
            outputs = pred_map / mask
            err = count[0].item() - torch.sum(outputs).item()
            print('Img name: {} Error: {:.4f} GT: {} Pred: {:.4f}'.format(
                name, err, count[0].item(), torch.sum(outputs).item()))
            image_errs.append(err)
            result.append([name, count[0].item(), torch.sum(outputs).item(), err])

            if args.pred_density_map_path:
                os.makedirs(args.pred_density_map_path, exist_ok=True)
                np.save(os.path.join(args.pred_density_map_path, name[0] + '.npy'),
                        outputs.squeeze().cpu().numpy())

    image_errs = np.asarray(image_errs)
    mae = np.mean(np.abs(image_errs))
    mse = np.sqrt(np.mean(np.square(image_errs)))
    print('{}: mae {}, rmse {}\n'.format(args.model_path, mae, mse))
    if latency is not None:
        print('latency_ms {:.3f}'.format(latency))

    if isSave:
        with open('ALGVT_sha_test.txt', 'w') as f:
            for row in result:
                f.write(' '.join(map(str, row)) + '\n')
    return mae, mse


if __name__ == '__main__':
    test(parser.parse_args(), isSave=True)
