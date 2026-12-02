from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from src.geometry import create_graph, create_mesh_3D
from src.loader import LossScales, MGNData
from src.models import MeshGraphNet
from src.physics import (
    Kinematics,
    Ogden,
    compute_nodal_masses,
    pako_residual,
    rayleigh_coefficients,
)
from src.utils import stencil_grad, tetrahedral_shape_gradients


@dataclass
class RolloutResult:
    time: torch.Tensor
    nodes: torch.Tensor
    boundary_faces: torch.Tensor
    right_nodes: torch.Tensor
    traction: torch.Tensor
    predictions: torch.Tensor
    reference: torch.Tensor
    momentum_residual: torch.Tensor
    e11_pred: list[float]
    s11_pred: list[float]
    e11_gt: list[float]
    s11_gt: list[float]
    l2_err_traj: list[float]
    metrics: dict[str, float]


def run_rollout(
    model_path: Path,
    cfg: dict,
    dataset_path: Path,
    dtype: torch.dtype = torch.float32,
    compute_stress_strain: bool = True,
) -> RolloutResult:
    device = torch.device(cfg["training"].get("device", "cuda"))

    # Mesh
    dm = cfg["domain"]
    mesh = create_mesh_3D(
        width=float(dm["x_range"][1] - dm["x_range"][0]),
        height=float(dm["y_range"][1] - dm["y_range"][0]),
        depth=float(dm["z_range"][1] - dm["z_range"][0]),
        nx=int(dm["nx"]),
        ny=int(dm["ny"]),
        nz=int(dm["nz"]),
        device=device,
        dtype=dtype,
    )
    dN_dX = tetrahedral_shape_gradients(nodes=mesh.nodes, elements=mesh.elements)

    directions = ("left", "right", "bottom", "top", "back", "front")
    node_type = torch.zeros((mesh.n_nodes, len(directions)), dtype=dtype, device=device)
    for i, direction in enumerate(directions):
        node_type[mesh.get_boundary(mesh.boundary_nodes, direction), i] = 1.0

    # Dataset & Checkpoint
    dataset = torch.load(dataset_path, map_location=device, weights_only=False)
    data_loader = MGNData(dataset=dataset, mesh=mesh, device=device, dtype=dtype)

    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    saved_scales = checkpoint.get("loss_scales")
    if isinstance(saved_scales, dict):
        scales = LossScales(
            **{k: v.to(device=device, dtype=dtype) for k, v in saved_scales.items()}
        )
    else:
        scales = data_loader.get_scales()

    model_cfg = cfg["model"]
    model = MeshGraphNet(
        node_in_dim=int(model_cfg["node_in_dim"]),
        edge_in_dim=int(model_cfg["edge_in_dim"]),
        latent_dim=int(model_cfg["latent_dim"]),
        hidden_dim=int(model_cfg["hidden_dim"]),
        num_layers=int(model_cfg["num_layers"]),
        output_dim=int(model_cfg["output_dim"]),
    ).to(device=device, dtype=dtype)
    model.load_state_dict(checkpoint.get("model_state_dict", checkpoint))
    model.eval()

    # Physics
    p_cfg = cfg["physics"]
    tissue = p_cfg["tissue"]
    alphas = torch.tensor(p_cfg["alphas"][tissue], device=device, dtype=dtype)
    mus = torch.tensor([float(m) for m in p_cfg["mus"][tissue]], device=device, dtype=dtype)
    lam, beta = float(p_cfg["lam"]), float(p_cfg["beta"])
    b = torch.tensor(p_cfg["body_force"], device=device, dtype=dtype)
    rho = torch.tensor(p_cfg["rho_0"], device=device, dtype=dtype)
    M_a = compute_nodal_masses(mesh, rho)
    alpha_rayleigh, beta_rayleigh = rayleigh_coefficients(
        float(p_cfg["zeta"]), [float(f) for f in p_cfg["f"]]
    )

    # Rollout
    u_prev = torch.zeros((mesh.n_nodes, 3), dtype=dtype, device=device)
    velocity_prev = torch.zeros_like(u_prev)
    acceleration_prev = torch.zeros_like(u_prev)
    world_pos = mesh.nodes.clone()
    right_nodes = data_loader.right_nodes
    dt = data_loader.dt

    all_u_pred: list[torch.Tensor] = []
    all_pako_res: list[torch.Tensor] = []
    e11_pred_traj, s11_pred_traj, e11_gt_traj, s11_gt_traj = [], [], [], []

    for t_step in range(data_loader.num_steps):
        batch = data_loader.get_batch(t_step)
        trac_feat = torch.zeros((mesh.n_nodes, 3), device=device, dtype=dtype)
        trac_feat[right_nodes] = batch.trac_ext / scales.trac_scale

        graph = create_graph(
            mesh=mesh,
            world_pos=world_pos,
            node_type=node_type,
            velocity=velocity_prev / scales.velocity_scale,
            acceleration=acceleration_prev / scales.acceleration_scale,
            boundary_traction=trac_feat,
            device=device,
            dtype=dtype,
        )

        with torch.enable_grad():
            u_tt = model(graph).to(dtype=dtype) * scales.acceleration_scale
            u_t = velocity_prev + (dt / 2.0) * (acceleration_prev + u_tt)
            u = u_prev + dt * velocity_prev + (dt**2 / 4.0) * (acceleration_prev + u_tt)
            u = u.detach().requires_grad_(True)

            kin = Kinematics(stencil_grad(u, mesh.elements, dN_dX))
            invalid_j = (~torch.isfinite(kin.J)) | (kin.J <= 0.0)
            if invalid_j.any():
                raise RuntimeError(
                    f"Invalid predicted Jacobian at step {t_step}: "
                    f"min(J)={kin.J.min().item():.6g}"
                )
            ogden = Ogden(mus=mus, alphas=alphas, beta=beta, lam=lam, kin=kin)
            P = ogden.get_P()

            R_pako = pako_residual(
                P=P,
                mesh=mesh,
                dN_dX=dN_dX,
                b=b,
                rho=rho,
                u=u,
                u_t=u_t.detach(),
                u_tt=u_tt.detach(),
                alpha_rayleigh=alpha_rayleigh,
                beta_rayleigh=beta_rayleigh,
                F_ext=batch.F_ext,
                M_a=M_a,
            )

            if compute_stress_strain:
                S = torch.linalg.solve(kin.F, P)
                u_exact = batch.u_exact.detach().clone().requires_grad_(True)
                kin_exact = Kinematics(stencil_grad(u_exact, mesh.elements, dN_dX))
                S_exact = Ogden(mus=mus, alphas=alphas, beta=beta, lam=lam, kin=kin_exact).get_S()
                e11_pred_traj.append(kin.E[:, 0, 0].mean().item())
                s11_pred_traj.append(S[:, 0, 0].mean().item())
                e11_gt_traj.append(kin_exact.E[:, 0, 0].mean().item())
                s11_gt_traj.append(S_exact[:, 0, 0].mean().item())

        all_u_pred.append(u.detach().cpu())
        all_pako_res.append(R_pako.reshape(-1)[mesh.free_dofs].detach().cpu())

        u_prev = u.detach().clone()
        velocity_prev = u_t.detach()
        acceleration_prev = u_tt.detach()
        world_pos = (mesh.nodes + u_prev).detach()

    predictions = torch.stack(all_u_pred, dim=0)
    reference = data_loader.dataset["u"].detach().cpu()
    ref_norm = torch.linalg.norm(reference.flatten()).clamp_min(1e-8)
    l2_err_traj = [
        (torch.linalg.norm(predictions[t] - reference[t]) / ref_norm).item()
        for t in range(data_loader.num_steps)
    ]
    residual_free = torch.cat(all_pako_res)

    return RolloutResult(
        time=data_loader.time.detach().cpu(),
        nodes=mesh.nodes.detach().cpu(),
        boundary_faces=mesh.get_boundary(mesh.boundary_faces).detach().cpu(),
        right_nodes=right_nodes.detach().cpu(),
        traction=data_loader.dataset["trac_ext"].detach().cpu(),
        predictions=predictions,
        reference=reference,
        momentum_residual=residual_free,
        e11_pred=e11_pred_traj,
        s11_pred=s11_pred_traj,
        e11_gt=e11_gt_traj,
        s11_gt=s11_gt_traj,
        l2_err_traj=l2_err_traj,
        metrics={
            "mean_l2": float(np.mean(l2_err_traj)),
            "final_l2": l2_err_traj[-1],
            "mean_momentum_residual": residual_free.abs().mean().item(),
        },
    )