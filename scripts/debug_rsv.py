import argparse
import os
import sys
import warnings

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from data.const import NUM_CLASSES
from data.dataset import semantic_dataset
from loss import SimpleLoss
from model import get_model
from model.rsv import (
    compute_warped_bounds_np,
    make_orig_to_warp_grid,
    rsv_forward_warp_xy_torch,
    rsv_inverse_warp_xy_torch,
)


def build_rsv_cfg(args):
    return {
        'enable': True,
        'profile': args.rsv_profile,
        'smax': args.rsv_smax,
        'beta': args.rsv_beta,
        'rfar': args.rsv_rfar,
        'eps': 1e-6,
    }


def build_data_conf(args):
    data_conf = {
        'num_channels': NUM_CLASSES + 1,
        'image_size': args.image_size,
        'xbound': args.xbound,
        'ybound': args.ybound,
        'zbound': args.zbound,
        'dbound': args.dbound,
        'thickness': args.thickness,
        'angle_class': args.angle_class,
    }
    data_conf['rsv'] = build_rsv_cfg(args)
    data_conf['rsv_xbound'], data_conf['rsv_ybound'] = compute_warped_bounds_np(
        args.xbound, args.ybound, data_conf['rsv']
    )
    return data_conf


def unpack_batch(batch):
    if len(batch) == 14:
        return batch
    if len(batch) == 13:
        return (*batch, None)
    raise ValueError(f'Unexpected batch size: {len(batch)}')


def resolve_version(dataroot, version):
    if os.path.exists(os.path.join(dataroot, version)):
        return version
    if version == 'v1.0-mini':
        fallback = 'v1.0-trainval'
        if os.path.exists(os.path.join(dataroot, fallback)):
            warnings.warn(
                f'{version} not found under {dataroot}; falling back to {fallback} for smoke testing.',
                stacklevel=2,
            )
            return fallback
    raise FileNotFoundError(f'Dataset version {version} not found under {dataroot}.')


def check_inverse(cfg, xbound, ybound, device):
    pts = torch.empty(4096, 2, device=device).uniform_(0.0, 1.0)
    pts[:, 0] = pts[:, 0] * (xbound[1] - xbound[0]) + xbound[0]
    pts[:, 1] = pts[:, 1] * (ybound[1] - ybound[0]) + ybound[0]
    warped = rsv_forward_warp_xy_torch(pts, cfg)
    restored = rsv_inverse_warp_xy_torch(warped, cfg)
    err = (restored - pts).abs().max().item()
    print(f'inverse check max error: {err:.6e}')
    assert err < 1e-4, f'warp/inverse mismatch: {err}'


def check_bounds(cfg, xbound, ybound, warped_xbound, warped_ybound, device):
    xs = torch.linspace(xbound[0], xbound[1], 512, device=device)
    ys = torch.linspace(ybound[0], ybound[1], 512, device=device)
    boundary = torch.cat([
        torch.stack([xs, torch.full_like(xs, ybound[0])], dim=1),
        torch.stack([xs, torch.full_like(xs, ybound[1])], dim=1),
        torch.stack([torch.full_like(ys, xbound[0]), ys], dim=1),
        torch.stack([torch.full_like(ys, xbound[1]), ys], dim=1),
    ], dim=0)
    warped = rsv_forward_warp_xy_torch(boundary, cfg)
    eps = 1e-4
    assert warped[:, 0].min().item() >= warped_xbound[0] - eps
    assert warped[:, 0].max().item() <= warped_xbound[1] + eps
    assert warped[:, 1].min().item() >= warped_ybound[0] - eps
    assert warped[:, 1].max().item() <= warped_ybound[1] + eps
    print('warped bounds coverage check: ok')


def check_dataset_and_model(args, data_conf, version, device):
    train_loader, _ = semantic_dataset(version, args.dataroot, data_conf, 1, 0)
    batch = next(iter(train_loader))
    imgs, trans, rots, intrins, post_trans, post_rots, lidar_data, lidar_mask, car_trans, yaw_pitch_roll, semantic_gt, instance_gt, direction_gt, semantic_gt_orig = unpack_batch(batch)

    model = get_model('HDMapNet_lidar_rsv', data_conf, False, args.embedding_dim, False, args.angle_class).to(device).train()
    loss_fn = SimpleLoss(args.pos_weight).to(device)

    semantic, embedding, direction = model(
        imgs.to(device),
        trans.to(device),
        rots.to(device),
        intrins.to(device),
        post_trans.to(device),
        post_rots.to(device),
        lidar_data.to(device),
        lidar_mask.to(device),
        car_trans.to(device),
        yaw_pitch_roll.to(device),
    )

    print(f'semantic.shape={tuple(semantic.shape)}')
    print(f'semantic_gt.shape={tuple(semantic_gt.shape)}')
    assert semantic.shape[-2:] == semantic_gt.shape[-2:], 'warped semantic GT shape must match model output shape'

    if semantic_gt_orig is not None:
        orig_to_warp = make_orig_to_warp_grid(
            data_conf['xbound'],
            data_conf['ybound'],
            data_conf['rsv_xbound'],
            data_conf['rsv_ybound'],
            data_conf['rsv'],
            device=device,
            dtype=semantic.dtype,
            batch_size=semantic.shape[0],
        )
        semantic_orig = F.grid_sample(semantic, orig_to_warp, mode='bilinear', padding_mode='zeros', align_corners=False)
        print(f'semantic_orig.shape={tuple(semantic_orig.shape)}')
        assert semantic_orig.shape[-2:] == semantic_gt_orig.shape[-2:], 'original-grid logits must match original semantic GT shape'

    loss = loss_fn(semantic, semantic_gt.to(device).float())
    loss.backward()
    print(f'forward/backward smoke test ok, loss={float(loss):.6f}')
    if semantic_gt_orig is not None:
        print(f'original semantic gt shape={tuple(semantic_gt_orig.shape)}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataroot', type=str, default='dataset/nuScenes')
    parser.add_argument('--version', type=str, default='v1.0-mini')
    parser.add_argument('--image_size', nargs=2, type=int, default=[128, 352])
    parser.add_argument('--xbound', nargs=3, type=float, default=[-30.0, 30.0, 0.15])
    parser.add_argument('--ybound', nargs=3, type=float, default=[-15.0, 15.0, 0.15])
    parser.add_argument('--zbound', nargs=3, type=float, default=[-10.0, 10.0, 20.0])
    parser.add_argument('--dbound', nargs=3, type=float, default=[4.0, 45.0, 1.0])
    parser.add_argument('--thickness', type=int, default=5)
    parser.add_argument('--angle_class', type=int, default=36)
    parser.add_argument('--embedding_dim', type=int, default=16)
    parser.add_argument('--pos_weight', type=float, default=2.13)
    parser.add_argument('--rsv_profile', type=str, default='exp', choices=['exp', 'linear'])
    parser.add_argument('--rsv_smax', type=float, default=2.0)
    parser.add_argument('--rsv_beta', type=float, default=1.5)
    parser.add_argument('--rsv_rfar', type=float, default=50.0)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data_conf = build_data_conf(args)
    version = resolve_version(args.dataroot, args.version)

    check_inverse(data_conf['rsv'], args.xbound, args.ybound, device)
    check_bounds(data_conf['rsv'], args.xbound, args.ybound, data_conf['rsv_xbound'], data_conf['rsv_ybound'], device)
    check_dataset_and_model(args, data_conf, version, device)


if __name__ == '__main__':
    main()
