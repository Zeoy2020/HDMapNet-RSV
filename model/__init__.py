from .hdmapnet import HDMapNet
from .ipm_net import IPMNet
from .lift_splat import LiftSplat
from .pointpillar import PointPillar

def get_model(method, data_conf, instance_seg=True, embedded_dim=16, direction_pred=True, angle_class=36):
    if method == 'lift_splat':
        model = LiftSplat(data_conf, instance_seg=instance_seg, embedded_dim=embedded_dim)
    elif method == 'HDMapNet_cam':
        model = HDMapNet(data_conf, instance_seg=instance_seg, embedded_dim=embedded_dim, direction_pred=direction_pred, direction_dim=angle_class, lidar=False)
    elif method == 'HDMapNet_lidar':
        model = PointPillar(
            data_conf['num_channels'],
            data_conf['xbound'],
            data_conf['ybound'],
            data_conf['zbound'],
            embedded_dim=embedded_dim,
            direction_dim=angle_class + 1,
        )
    elif method == 'HDMapNet_lidar_rsv':
        model = PointPillar(
            data_conf['num_channels'],
            data_conf['xbound'],
            data_conf['ybound'],
            data_conf['zbound'],
            embedded_dim=embedded_dim,
            direction_dim=angle_class + 1,
            rsv_cfg=data_conf.get('rsv'),
            rsv_xbound=data_conf.get('rsv_xbound'),
            rsv_ybound=data_conf.get('rsv_ybound'),
        )
    elif method == 'HDMapNet_fusion':
        model = HDMapNet(data_conf, instance_seg=instance_seg, embedded_dim=embedded_dim, direction_pred=direction_pred, direction_dim=angle_class, lidar=True)
    else:
        raise NotImplementedError

    return model
