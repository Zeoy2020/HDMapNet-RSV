import argparse
import os

import tqdm

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.cuda.amp import autocast

from data.dataset import semantic_dataset
from data.const import NUM_CLASSES
from evaluation.iou import get_batch_iou
from model import get_model
from model.rsv import compute_warped_bounds_np, make_orig_to_warp_grid


def onehot_encoding(logits, dim=1):
    max_idx = torch.argmax(logits, dim, keepdim=True)
    one_hot = logits.new_full(logits.shape, 0)
    one_hot.scatter_(dim, max_idx, 1)
    return one_hot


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
    if args.rsv:
        data_conf['rsv'] = build_rsv_cfg(args)
        data_conf['rsv_xbound'], data_conf['rsv_ybound'] = compute_warped_bounds_np(
            args.xbound, args.ybound, data_conf['rsv']
        )
    return data_conf


def unpack_batch(batch):
    if len(batch) == 13:
        imgs, trans, rots, intrins, post_trans, post_rots, lidar_data, lidar_mask, car_trans, yaw_pitch_roll, semantic_gt, instance_gt, direction_gt = batch
        semantic_gt_orig = None
    elif len(batch) == 14:
        imgs, trans, rots, intrins, post_trans, post_rots, lidar_data, lidar_mask, car_trans, yaw_pitch_roll, semantic_gt, instance_gt, direction_gt, semantic_gt_orig = batch
    else:
        raise ValueError(f'Unexpected batch size: {len(batch)}')
    return imgs, trans, rots, intrins, post_trans, post_rots, lidar_data, lidar_mask, car_trans, yaw_pitch_roll, semantic_gt, instance_gt, direction_gt, semantic_gt_orig


def is_distributed():
    return dist.is_available() and dist.is_initialized()


def unwrap_model(model):
    return model.module if hasattr(model, 'module') else model


def init_distributed_mode(args):
    args.local_rank = int(os.environ.get('LOCAL_RANK', args.local_rank))
    args.world_size = int(os.environ.get('WORLD_SIZE', '1'))
    args.distributed = args.world_size > 1

    if not args.distributed:
        args.rank = 0
        return torch.device('cuda')

    torch.cuda.set_device(args.local_rank)
    dist.init_process_group(backend='nccl', init_method='env://')
    args.rank = dist.get_rank()
    return torch.device('cuda', args.local_rank)


def cleanup_distributed():
    if is_distributed():
        dist.barrier()
        dist.destroy_process_group()


def eval_iou(model, val_loader, device=None, amp=False, reduce_across_processes=True):
    model.eval()
    base_model = unwrap_model(model)
    total_intersects = None
    total_union = None
    grid_cache = {}
    printed_shapes = False
    autocast_enabled = amp and device is not None and device.type == 'cuda'

    with torch.no_grad():
        for batch in tqdm.tqdm(val_loader, disable=is_distributed() and dist.get_rank() != 0):
            imgs, trans, rots, intrins, post_trans, post_rots, lidar_data, lidar_mask, car_trans, yaw_pitch_roll, semantic_gt, instance_gt, direction_gt, semantic_gt_orig = unpack_batch(batch)

            imgs = imgs.to(device, non_blocking=True)
            trans = trans.to(device, non_blocking=True)
            rots = rots.to(device, non_blocking=True)
            intrins = intrins.to(device, non_blocking=True)
            post_trans = post_trans.to(device, non_blocking=True)
            post_rots = post_rots.to(device, non_blocking=True)
            lidar_data = lidar_data.to(device, non_blocking=True)
            lidar_mask = lidar_mask.to(device, non_blocking=True)
            car_trans = car_trans.to(device, non_blocking=True)
            yaw_pitch_roll = yaw_pitch_roll.to(device, non_blocking=True)

            with autocast(enabled=autocast_enabled):
                semantic, embedding, direction = model(
                    imgs, trans, rots, intrins, post_trans, post_rots,
                    lidar_data, lidar_mask, car_trans, yaw_pitch_roll,
                )

            if getattr(base_model, 'rsv_enabled', False):
                if semantic_gt_orig is None:
                    raise ValueError('RSV evaluation requires original-grid semantic ground truth.')
                batch_size = semantic.shape[0]
                if batch_size not in grid_cache:
                    grid_cache[batch_size] = make_orig_to_warp_grid(
                        val_loader.dataset.orig_xbound,
                        val_loader.dataset.orig_ybound,
                        val_loader.dataset.rsv_xbound,
                        val_loader.dataset.rsv_ybound,
                        val_loader.dataset.rsv_cfg,
                        device=semantic.device,
                        dtype=semantic.dtype,
                        batch_size=batch_size,
                    )
                semantic = F.grid_sample(semantic, grid_cache[batch_size], mode='bilinear', padding_mode='zeros', align_corners=False)
                semantic_gt = semantic_gt_orig.to(device, non_blocking=True).float()
                if not printed_shapes and (not is_distributed() or dist.get_rank() == 0):
                    print(f'RSV eval shapes: semantic_orig={tuple(semantic.shape)} semantic_gt_orig={tuple(semantic_gt.shape)}')
                    printed_shapes = True
            else:
                semantic_gt = semantic_gt.to(device, non_blocking=True).float()

            intersects, union = get_batch_iou(onehot_encoding(semantic), semantic_gt)
            intersects = intersects.to(device)
            union = union.to(device)

            if reduce_across_processes and is_distributed():
                dist.all_reduce(intersects, op=dist.ReduceOp.SUM)
                dist.all_reduce(union, op=dist.ReduceOp.SUM)

            if total_intersects is None:
                total_intersects = intersects
                total_union = union
            else:
                total_intersects += intersects
                total_union += union

    if total_intersects is None:
        total_intersects = torch.zeros(NUM_CLASSES + 1, device=device)
        total_union = torch.zeros(NUM_CLASSES + 1, device=device)
    return (total_intersects / (total_union + 1e-7)).cpu()


def main(args):
    device = init_distributed_mode(args)

    if args.rsv:
        if args.model not in ('HDMapNet_lidar', 'HDMapNet_lidar_rsv') and args.rank == 0:
            print(f'RSV semantic-only evaluation: overriding model {args.model} -> HDMapNet_lidar_rsv.')
        args.instance_seg = False
        args.direction_pred = False
        args.model = 'HDMapNet_lidar_rsv'

    data_conf = build_data_conf(args)
    _, val_loader = semantic_dataset(
        args.version,
        args.dataroot,
        data_conf,
        args.bsz,
        args.nworkers,
        distributed_val=args.distributed,
    )

    model = get_model(args.model, data_conf, args.instance_seg, args.embedding_dim, args.direction_pred, args.angle_class)
    state_dict = torch.load(args.modelf, map_location=device)
    model.load_state_dict(state_dict, strict=False)
    model.to(device)
    iou = eval_iou(model, val_loader, device=device, amp=args.amp, reduce_across_processes=args.distributed)
    if args.rank == 0:
        print(iou)

    cleanup_distributed()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--local_rank', type=int, default=-1)

    # logging config
    parser.add_argument("--logdir", type=str, default='./runs')

    # nuScenes config
    parser.add_argument('--dataroot', type=str, default='dataset/nuScenes/')
    parser.add_argument('--version', type=str, default='v1.0-mini', choices=['v1.0-trainval', 'v1.0-mini'])

    # model config
    parser.add_argument("--model", type=str, default='HDMapNet_cam')
    parser.add_argument("--rsv", action='store_true')
    parser.add_argument("--rsv_profile", type=str, default='exp', choices=['exp', 'linear'])
    parser.add_argument("--rsv_smax", type=float, default=2.0)
    parser.add_argument("--rsv_beta", type=float, default=1.5)
    parser.add_argument("--rsv_rfar", type=float, default=50.0)
    parser.add_argument('--amp', action='store_true')

    # training config
    parser.add_argument("--nepochs", type=int, default=30)
    parser.add_argument("--max_grad_norm", type=float, default=5.0)
    parser.add_argument("--pos_weight", type=float, default=2.13)
    parser.add_argument("--bsz", type=int, default=4)
    parser.add_argument("--nworkers", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-7)

    # finetune config
    parser.add_argument('--finetune', action='store_true')
    parser.add_argument('--modelf', type=str, default=None)

    # data config
    parser.add_argument("--thickness", type=int, default=5)
    parser.add_argument("--image_size", nargs=2, type=int, default=[128, 352])
    parser.add_argument("--xbound", nargs=3, type=float, default=[-30.0, 30.0, 0.15])
    parser.add_argument("--ybound", nargs=3, type=float, default=[-15.0, 15.0, 0.15])
    parser.add_argument("--zbound", nargs=3, type=float, default=[-10.0, 10.0, 20.0])
    parser.add_argument("--dbound", nargs=3, type=float, default=[4.0, 45.0, 1.0])

    # embedding config
    parser.add_argument('--instance_seg', action='store_true')
    parser.add_argument("--embedding_dim", type=int, default=16)
    parser.add_argument("--delta_v", type=float, default=0.5)
    parser.add_argument("--delta_d", type=float, default=3.0)

    # direction config
    parser.add_argument('--direction_pred', action='store_true')
    parser.add_argument('--angle_class', type=int, default=36)

    # loss config
    parser.add_argument("--scale_seg", type=float, default=1.0)
    parser.add_argument("--scale_var", type=float, default=1.0)
    parser.add_argument("--scale_dist", type=float, default=1.0)
    parser.add_argument("--scale_direction", type=float, default=0.2)

    args = parser.parse_args()
    main(args)
