import argparse
import logging
import os
import sys
from time import time

import numpy as np
from tensorboardX import SummaryWriter

import torch
import torch.distributed as dist
from torch.cuda.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.lr_scheduler import StepLR

from loss import DiscriminativeLoss, SimpleLoss
from data.dataset import semantic_dataset
from data.const import NUM_CLASSES
from evaluation.angle_diff import calc_angle_diff
from evaluation.iou import get_batch_iou
from evaluate import eval_iou, onehot_encoding
from model import get_model
from model.rsv import compute_warped_bounds_np


def write_log(writer, ious, title, counter):
    if writer is None:
        return
    writer.add_scalar(f'{title}/iou', torch.mean(ious[1:]), counter)
    for i, iou in enumerate(ious):
        writer.add_scalar(f'{title}/class_{i}/iou', iou, counter)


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


def is_main_process():
    return (not is_distributed()) or dist.get_rank() == 0


def unwrap_model(model):
    return model.module if hasattr(model, 'module') else model


def maybe_all_reduce(tensor):
    if not is_distributed():
        return tensor
    reduced = tensor.detach().clone()
    dist.all_reduce(reduced, op=dist.ReduceOp.SUM)
    reduced /= dist.get_world_size()
    return reduced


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


def setup_logger(logdir):
    logger = logging.getLogger('hdmapnet.train')
    logger.handlers = []
    logger.setLevel(logging.INFO)
    logger.propagate = False

    formatter = logging.Formatter('%(asctime)s: %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    stream_handler.setLevel(logging.INFO if is_main_process() else logging.ERROR)
    logger.addHandler(stream_handler)

    if is_main_process():
        file_handler = logging.FileHandler(os.path.join(logdir, 'results.log'), mode='w')
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    logging.getLogger('shapely.geos').setLevel(logging.CRITICAL)
    return logger


def train(args):
    device = init_distributed_mode(args)
    torch.backends.cudnn.benchmark = True

    if args.rsv:
        if args.model not in ('HDMapNet_lidar', 'HDMapNet_lidar_rsv') and is_main_process():
            print(f'RSV semantic-only mode: overriding model {args.model} -> HDMapNet_lidar_rsv.')
        if args.instance_seg and is_main_process():
            print('RSV semantic-only mode: disabling instance segmentation loss.')
        if args.direction_pred and is_main_process():
            print('RSV semantic-only mode: disabling direction prediction loss.')
        args.instance_seg = False
        args.direction_pred = False
        args.model = 'HDMapNet_lidar_rsv'

    os.makedirs(args.logdir, exist_ok=True)
    logger = setup_logger(args.logdir)
    logger.info(
        'Launch config: world_size=%d rank=%d local_rank=%d bsz_per_gpu=%d global_bsz=%d amp=%s',
        args.world_size,
        args.rank,
        args.local_rank,
        args.bsz,
        args.bsz * args.world_size,
        args.amp,
    )

    data_conf = build_data_conf(args)
    train_loader, val_loader = semantic_dataset(
        args.version,
        args.dataroot,
        data_conf,
        args.bsz,
        args.nworkers,
        distributed_train=args.distributed,
    )

    model = get_model(args.model, data_conf, args.instance_seg, args.embedding_dim, args.direction_pred, args.angle_class)
    if args.finetune:
        state_dict = torch.load(args.modelf, map_location=device)
        model.load_state_dict(state_dict, strict=False)
        for name, param in model.named_parameters():
            if 'bevencode.up' in name or 'bevencode.layer3' in name:
                param.requires_grad = True
            else:
                param.requires_grad = False
    model.to(device)

    if args.distributed:
        find_unused_parameters = (not args.instance_seg) or (not args.direction_pred)
        model = DDP(
            model,
            device_ids=[args.local_rank],
            output_device=args.local_rank,
            find_unused_parameters=find_unused_parameters,
        )

    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = StepLR(opt, 10, 0.1)
    scaler = GradScaler(enabled=args.amp)
    writer = SummaryWriter(logdir=args.logdir) if is_main_process() else None

    loss_fn = SimpleLoss(args.pos_weight).to(device)
    embedded_loss_fn = DiscriminativeLoss(args.embedding_dim, args.delta_v, args.delta_d).to(device)
    direction_loss_fn = torch.nn.BCELoss(reduction='none')

    counter = 0
    last_idx = len(train_loader) - 1
    printed_shapes = False

    for epoch in range(args.nepochs):
        if args.distributed and hasattr(train_loader.sampler, 'set_epoch'):
            train_loader.sampler.set_epoch(epoch)

        model.train()
        for batchi, batch in enumerate(train_loader):
            t0 = time()
            opt.zero_grad(set_to_none=True)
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
            semantic_gt = semantic_gt.to(device, non_blocking=True).float()
            instance_gt = instance_gt.to(device, non_blocking=True)

            with autocast(enabled=args.amp):
                semantic, embedding, direction = model(
                    imgs, trans, rots, intrins, post_trans, post_rots,
                    lidar_data, lidar_mask, car_trans, yaw_pitch_roll,
                )

                if args.rsv and not printed_shapes and is_main_process():
                    logger.info(f'RSV shapes: semantic={tuple(semantic.shape)} semantic_gt={tuple(semantic_gt.shape)}')
                    logger.info(f"RSV bounds: xbound={data_conf['rsv_xbound']} ybound={data_conf['rsv_ybound']}")
                    printed_shapes = True

                seg_loss = loss_fn(semantic, semantic_gt)
                zero = seg_loss.new_zeros(())
                if args.instance_seg:
                    var_loss, dist_loss, reg_loss = embedded_loss_fn(embedding, instance_gt)
                else:
                    var_loss, dist_loss, reg_loss = zero, zero, zero

                if args.direction_pred:
                    direction_gt = direction_gt.to(device, non_blocking=True)
                    lane_mask = (1 - direction_gt[:, 0]).unsqueeze(1)
                    direction_loss = direction_loss_fn(torch.softmax(direction, 1), direction_gt)
                    direction_loss = (direction_loss * lane_mask).sum() / (lane_mask.sum() * direction_loss.shape[1] + 1e-6)
                    angle_diff = calc_angle_diff(direction, direction_gt, args.angle_class)
                else:
                    direction_loss = zero
                    angle_diff = 0.0

                final_loss = (
                    seg_loss * args.scale_seg +
                    var_loss * args.scale_var +
                    dist_loss * args.scale_dist +
                    direction_loss * args.scale_direction
                )

            if scaler.is_enabled():
                scaler.scale(final_loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                scaler.step(opt)
                scaler.update()
            else:
                final_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                opt.step()

            counter += 1
            t1 = time()

            if counter % 10 == 0:
                intersects, union = get_batch_iou(onehot_encoding(semantic), semantic_gt)
                intersects = intersects.to(device)
                union = union.to(device)
                if args.distributed:
                    dist.all_reduce(intersects, op=dist.ReduceOp.SUM)
                    dist.all_reduce(union, op=dist.ReduceOp.SUM)
                iou = (intersects / (union + 1e-7)).cpu()

                seg_loss_log = maybe_all_reduce(seg_loss).item()
                var_loss_log = maybe_all_reduce(var_loss).item()
                dist_loss_log = maybe_all_reduce(dist_loss).item()
                reg_loss_log = maybe_all_reduce(reg_loss).item()
                direction_loss_log = maybe_all_reduce(direction_loss).item()
                final_loss_log = maybe_all_reduce(final_loss).item()

                if is_main_process():
                    logger.info(
                        f"TRAIN[{epoch:>3d}]: [{batchi:>4d}/{last_idx}]    "
                        f"Time: {t1-t0:>7.4f}    "
                        f"Loss: {final_loss_log:>7.4f}    "
                        f"IOU: {np.array2string(iou[1:].numpy(), precision=3, floatmode='fixed')}"
                    )

                    write_log(writer, iou, 'train', counter)
                    writer.add_scalar('train/step_time', t1 - t0, counter)
                    writer.add_scalar('train/seg_loss', seg_loss_log, counter)
                    writer.add_scalar('train/var_loss', var_loss_log, counter)
                    writer.add_scalar('train/dist_loss', dist_loss_log, counter)
                    writer.add_scalar('train/reg_loss', reg_loss_log, counter)
                    writer.add_scalar('train/direction_loss', direction_loss_log, counter)
                    writer.add_scalar('train/final_loss', final_loss_log, counter)
                    writer.add_scalar('train/angle_diff', angle_diff, counter)

        if args.distributed:
            dist.barrier()
        if is_main_process():
            iou = eval_iou(unwrap_model(model), val_loader, device=device, amp=args.amp, reduce_across_processes=False)
            logger.info(f"EVAL[{epoch:>2d}]:    IOU: {np.array2string(iou[1:].numpy(), precision=3, floatmode='fixed')}")
            write_log(writer, iou, 'eval', counter)
            model_name = os.path.join(args.logdir, f'model{epoch}.pt')
            torch.save(unwrap_model(model).state_dict(), model_name)
            logger.info(f'{model_name} saved')
        if args.distributed:
            dist.barrier()

        sched.step()

    if writer is not None:
        writer.close()
    cleanup_distributed()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='HDMapNet training.')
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
    train(args)
