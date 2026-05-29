import math
import warnings

import numpy as np
import torch


def _normalize_profile(cfg):
    profile = str(cfg.get('profile', 'exp')).lower()
    if profile in ('exp', 'exponential'):
        return 'exp'
    if profile in ('linear', 'lin'):
        return 'linear'
    raise ValueError(f'Unsupported RSV profile: {profile}')


def _validate_linear_cfg(cfg):
    if _normalize_profile(cfg) == 'linear' and float(cfg.get('smax', 2.0)) > 2.0:
        raise AssertionError('linear RSV requires smax <= 2.0 for a monotonic inverse warp.')


def _grid_size(bound):
    return int(round((bound[1] - bound[0]) / bound[2]))


def _cell_centers(bound, device=None, dtype=torch.float32):
    size = _grid_size(bound)
    coords = torch.arange(size, device=device, dtype=dtype)
    return bound[0] + (coords + 0.5) * bound[2]


def _metric_to_grid_norm(coords, bound, size):
    if size <= 0:
        raise ValueError('Grid size must be positive.')
    if size == 1:
        return torch.zeros_like(coords)
    return 2.0 * ((coords - bound[0]) / bound[2]) / size - 1.0


def rsv_scale_torch(r, cfg):
    profile = _normalize_profile(cfg)
    smax = float(cfg.get('smax', 2.0))
    rfar = max(float(cfg.get('rfar', 50.0)), 1e-6)
    beta = float(cfg.get('beta', 1.5))
    delta = smax - 1.0

    if profile == 'linear':
        if smax > 2.0:
            warnings.warn('linear RSV with smax > 2.0 is not monotonic; inverse warp is unsupported.', stacklevel=2)
        linear_s = smax - delta * (r / rfar)
        return torch.where(r < rfar, linear_s, torch.ones_like(r))

    return 1.0 + delta * torch.exp(-beta * (r / rfar))


def rsv_forward_warp_xy_torch(xy, cfg):
    r = torch.linalg.norm(xy, dim=-1)
    scale = rsv_scale_torch(r, cfg)
    return xy * scale.unsqueeze(-1)


def rsv_warp_xyz_torch(points_xyz, cfg):
    warped_xy = rsv_forward_warp_xy_torch(points_xyz[..., :2], cfg)
    return torch.cat([warped_xy, points_xyz[..., 2:3]], dim=-1)


def _linear_inverse_radius_torch(rho, cfg):
    _validate_linear_cfg(cfg)
    smax = float(cfg.get('smax', 2.0))
    rfar = max(float(cfg.get('rfar', 50.0)), 1e-6)
    delta = smax - 1.0
    if delta <= 1e-6:
        return rho

    r = rho.clone()
    linear_mask = rho <= rfar
    if torch.any(linear_mask):
        rho_linear = rho[linear_mask]
        discr = smax * smax - 4.0 * delta * rho_linear / rfar
        discr = torch.clamp(discr, min=0.0)
        r_linear = rfar * (smax - torch.sqrt(discr)) / (2.0 * delta)
        r[linear_mask] = torch.clamp(r_linear, min=0.0, max=rfar)
    return r


def rsv_inverse_warp_xy_torch(uv, cfg, max_iters=20, tol=1e-6):
    profile = _normalize_profile(cfg)
    dtype = uv.dtype
    device = uv.device

    uv64 = uv.to(torch.float64)
    u = uv64[..., 0]
    v = uv64[..., 1]
    rho = torch.sqrt(u * u + v * v)
    zero_mask = rho == 0.0

    if profile == 'linear':
        r = _linear_inverse_radius_torch(rho, cfg)
    else:
        smax = float(cfg.get('smax', 2.0))
        rfar = max(float(cfg.get('rfar', 50.0)), 1e-6)
        beta = float(cfg.get('beta', 1.5))
        eps = float(cfg.get('eps', 1e-6))
        delta = smax - 1.0

        r_min = rho / max(smax, 1.0)
        r_max = rho
        init_scale = 1.0 + delta * torch.exp(-beta * r_min / rfar)
        r = torch.clamp(rho / (init_scale + eps), min=r_min, max=r_max)
        for _ in range(max(max_iters, 1)):
            exp_term = torch.exp(-beta * r / rfar)
            s = 1.0 + delta * exp_term
            s_prime = -delta * beta / rfar * exp_term
            f = s * r - rho
            fp = s + r * s_prime
            r_new = torch.clamp(r - f / (fp + eps), min=r_min, max=r_max)
            if torch.all(torch.abs(r_new - r) < tol):
                r = r_new
                break
            r = r_new

    scale = torch.zeros_like(rho)
    nonzero = ~zero_mask
    scale[nonzero] = r[nonzero] / rho[nonzero]

    x = torch.zeros_like(u)
    y = torch.zeros_like(v)
    x[nonzero] = u[nonzero] * scale[nonzero]
    y[nonzero] = v[nonzero] * scale[nonzero]

    return torch.stack([x, y], dim=-1).to(device=device, dtype=dtype)


def compute_warped_bounds_np(xbound, ybound, cfg, num_samples=4097, divisible=4):
    xmin, xmax, dx = xbound
    ymin, ymax, dy = ybound

    xs = np.linspace(xmin, xmax, num_samples, dtype=np.float32)
    ys = np.linspace(ymin, ymax, num_samples, dtype=np.float32)
    boundary = np.concatenate([
        np.stack([xs, np.full_like(xs, ymin)], axis=1),
        np.stack([xs, np.full_like(xs, ymax)], axis=1),
        np.stack([np.full_like(ys, xmin), ys], axis=1),
        np.stack([np.full_like(ys, xmax), ys], axis=1),
    ], axis=0)

    boundary_t = torch.from_numpy(boundary)
    warped = rsv_forward_warp_xy_torch(boundary_t, cfg).cpu().numpy()

    margin = max(float(cfg.get('eps', 1e-6)), 1e-4)

    def align_axis(values, step):
        lower = math.floor((float(values.min()) - margin) / step) * step
        upper = math.ceil((float(values.max()) + margin) / step) * step
        cells = int(round((upper - lower) / step))
        if cells <= 0:
            cells = divisible
            upper = lower + cells * step
        if divisible and cells % divisible != 0:
            extra = divisible - (cells % divisible)
            lower -= 0.5 * extra * step
            upper += 0.5 * extra * step
            cells += extra
            lower = math.floor(lower / step) * step
            upper = lower + cells * step
        return [lower, upper, step]

    return align_axis(warped[:, 0], dx), align_axis(warped[:, 1], dy)


def make_warp_to_orig_grid(orig_xbound, orig_ybound, warped_xbound, warped_ybound, cfg,
                           device=None, dtype=torch.float32, batch_size=1):
    u_centers = _cell_centers(warped_xbound, device=device, dtype=dtype)
    v_centers = _cell_centers(warped_ybound, device=device, dtype=dtype)
    vv, uu = torch.meshgrid(v_centers, u_centers)
    uv = torch.stack([uu, vv], dim=-1)
    xy = rsv_inverse_warp_xy_torch(uv.reshape(-1, 2), cfg).reshape(uv.shape)

    x_norm = _metric_to_grid_norm(xy[..., 0], orig_xbound, _grid_size(orig_xbound))
    y_norm = _metric_to_grid_norm(xy[..., 1], orig_ybound, _grid_size(orig_ybound))
    grid = torch.stack([x_norm, y_norm], dim=-1).unsqueeze(0)
    if batch_size > 1:
        grid = grid.repeat(batch_size, 1, 1, 1)
    return grid


def make_orig_to_warp_grid(orig_xbound, orig_ybound, warped_xbound, warped_ybound, cfg,
                           device=None, dtype=torch.float32, batch_size=1):
    x_centers = _cell_centers(orig_xbound, device=device, dtype=dtype)
    y_centers = _cell_centers(orig_ybound, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(y_centers, x_centers)
    xy = torch.stack([xx, yy], dim=-1)
    uv = rsv_forward_warp_xy_torch(xy.reshape(-1, 2), cfg).reshape(xy.shape)

    u_norm = _metric_to_grid_norm(uv[..., 0], warped_xbound, _grid_size(warped_xbound))
    v_norm = _metric_to_grid_norm(uv[..., 1], warped_ybound, _grid_size(warped_ybound))
    grid = torch.stack([u_norm, v_norm], dim=-1).unsqueeze(0)
    if batch_size > 1:
        grid = grid.repeat(batch_size, 1, 1, 1)
    return grid
