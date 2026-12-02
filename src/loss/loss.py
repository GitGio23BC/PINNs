import torch


def mse(
    x_pred: torch.Tensor,
    x_gt: torch.Tensor,
    scale: torch.Tensor | float = 1.0,
    dim: int | tuple[int, ...] | None = None,
    mean: bool = True,
) -> torch.Tensor:
    diff_sq = ((x_pred - x_gt) / scale) ** 2
    return torch.mean(diff_sq, dim=dim) if mean else torch.sum(diff_sq, dim=dim)


def data_loss(
    u_pred: torch.Tensor,
    u_exact: torch.Tensor,
    psi_pred: torch.Tensor,
    psi_exact: torch.Tensor,
    u_scale: torch.Tensor | float,
    psi_scale: torch.Tensor | float,
) -> torch.Tensor:
    l_u = mse(u_pred, u_exact, u_scale)
    l_psi = mse(psi_pred, psi_exact, psi_scale)
    return l_u + l_psi


def dirichlet_loss(
    u_fixed_pred: torch.Tensor,
    u_fixed_gt: torch.Tensor,
    u_scale: torch.Tensor | float = 1.0,
) -> torch.Tensor:
    return mse(u_fixed_pred, u_fixed_gt, u_scale)


def neumann_loss(
    P_boundary: torch.Tensor,
    n_normal: torch.Tensor,
    trac_ext: torch.Tensor,
    trac_scale: torch.Tensor | float,
    area_weights: torch.Tensor,
) -> torch.Tensor:
    trac_pred = torch.einsum("fij,fj->fi", P_boundary, n_normal)
    error_per_face = mse(trac_pred, trac_ext, trac_scale, dim=-1)
    return torch.sum(area_weights * error_per_face)


def pako_loss(
    residual: torch.Tensor,
    force_scale: torch.Tensor | float,
    free_dofs: torch.Tensor,
) -> torch.Tensor:
    residual_free = residual.flatten()[free_dofs]
    return mse(residual_free, torch.zeros_like(residual_free), force_scale)


def rl2e(x_pred: torch.Tensor, x_gt: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    error_norm = torch.linalg.norm((x_pred - x_gt).flatten(), ord=2)
    gt_norm = torch.linalg.norm(x_gt.flatten(), ord=2) + eps
    return error_norm / gt_norm
