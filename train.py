import logging
import random
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import torch
from torch.optim import Adam
from tqdm import tqdm

from src.geometry import Mesh, create_graph, create_mesh_3D
from src.loader import (
    BodyState,
    LossScales,
    MeshPhysics,
    MGNBatch,
    MGNData,
    generate_inertial_dataset,
)
from src.loss import data_loss, dirichlet_loss, neumann_loss, pako_loss
from src.models import MeshGraphNet
from src.physics import (
    Kinematics,
    Ogden,
    compute_nodal_masses,
    pako_residual,
    rayleigh_coefficients,
)
from src.utils import (
    CSVLogger,
    deep_merge,
    init_logging,
    load_config,
    set_seed,
    stencil_grad,
    tetrahedral_shape_gradients,
)


def _checkpoint_payload(
    model: MeshGraphNet,
    cfg: dict,
    scales: LossScales,
) -> dict:
    return {
        "model_state_dict": model.state_dict(),
        "config": cfg,
        "loss_scales": {
            name: torch.as_tensor(value).detach().cpu()
            for name, value in asdict(scales).items()
        },
    }


def compute_step_loss(
    mesh: Mesh,
    mesh_phys: MeshPhysics,
    batch: MGNBatch,
    ogden: Ogden,
    state: BodyState,
    alpha_rayleigh: float,
    beta_rayleigh: float,
    weights: dict,
    scales: LossScales,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    lambda_data = weights["lambda_data"]
    lambda_dirichlet = weights["lambda_dirichlet"]
    lambda_neumann = weights["lambda_neumann"]
    lambda_pako = weights["lambda_pako"]

    # Data loss
    psi_pred = torch.sum(ogden.psi * mesh.elements_volume)  # type: ignore
    l_data = data_loss(
        u_pred=state.u,
        u_exact=batch.u_exact,
        u_scale=scales.u_scale,
        psi_pred=psi_pred,
        psi_exact=batch.psi_exact,
        psi_scale=scales.psi_scale,
    )

    # Dirichlet loss
    l_dirichlet = dirichlet_loss(
        u_fixed_pred=state.u.reshape(-1)[mesh.fixed_dofs],
        u_fixed_gt=batch.u_fixed_exact,
        u_scale=scales.u_scale,
    )

    # Neumann loss

    trac_right_faces = batch.trac_ext.unsqueeze(0).expand(mesh_phys.num_right_faces, -1)

    l_neumann = neumann_loss(
        P_boundary=state.P[mesh_phys.right_elements],
        n_normal=mesh_phys.n_right,
        trac_ext=trac_right_faces,
        face_areas=mesh_phys.right_areas,
        trac_scale=scales.trac_scale,
    )

    # Pako loss
    R = pako_residual(
        P=state.P,
        mesh=mesh,
        dN_dX=mesh_phys.dN_dX,
        b=state.b,
        rho=state.rho,
        u=state.u,
        u_t=state.u_t,
        u_tt=state.u_tt,
        alpha_rayleigh=alpha_rayleigh,
        beta_rayleigh=beta_rayleigh,
        F_ext=batch.F_ext,
        M_a=mesh_phys.M_a,
    )
    l_pako = pako_loss(
        residual=R, force_scale=scales.force_scale, free_dofs=mesh.free_dofs
    )

    # Unweighted step loss sum
    l_step = (
        lambda_data * l_data
        + lambda_dirichlet * l_dirichlet
        + lambda_neumann * l_neumann
        + lambda_pako * l_pako
    )

    metrics = {
        "l_step": l_step.detach(),
        "l_data": l_data.detach(),
        "l_dirichlet": l_dirichlet.detach(),
        "l_neumann": l_neumann.detach(),
        "l_pako": l_pako.detach(),
    }

    return l_step, metrics


def train(
    cfg: dict | None = None,
    overrides: dict | None = None,
    dtype: torch.dtype = torch.float32,
    checkpoint_callback: Callable[[Path, int, dict], None] | None = None,
) -> Path:
    # Logging and set-up
    if cfg is None:
        cfg = load_config("config.yaml")
    cfg = deep_merge(cfg, overrides)
    set_seed(int(cfg.get("seed", 42)))

    requested_device = cfg["training"].get("device", "cuda")
    device = torch.device(requested_device)

    init_logging()
    logger = logging.getLogger(__name__)
    logger.info("Training device: %s", device)

    if device.type == "cuda":
        logger.info("GPU: %s", torch.cuda.get_device_name(device))

    t_cfg = cfg["training"]
    epochs = int(t_cfg["epochs"])
    curriculum_cfg = t_cfg["curriculum"]
    curriculum_enabled = curriculum_cfg["enabled"]

    model_name = cfg["model"]["model_name"]

    output_dir = Path(cfg["output_dir"]) / model_name
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_dir = Path(output_dir / "checkpoints")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    metrics_logger = CSVLogger(
        output_dir / f"metrics_{model_name}.csv",
        fieldnames=[
            "epoch",
            "step",
            "trajectory",
            "window_steps",
            "l_step",
            "l_data",
            "l_dirichlet",
            "l_neumann",
            "l_pako",
            "||u||",
            "||u_t||",
            "||u_tt||",
            "causal_w",
            "eps",
        ],
    )

    # Mesh
    x_min, x_max = cfg["domain"]["x_range"]
    y_min, y_max = cfg["domain"]["y_range"]
    z_min, z_max = cfg["domain"]["z_range"]
    nx, ny, nz = (
        int(cfg["domain"]["nx"]),
        int(cfg["domain"]["ny"]),
        int(cfg["domain"]["nz"]),
    )

    mesh = create_mesh_3D(
        width=float(x_max - x_min),
        height=float(y_max - y_min),
        depth=float(z_max - z_min),
        nx=nx,
        ny=ny,
        nz=nz,
        device=device,
        dtype=dtype,
    )

    # Stencil derivative
    dN_dX = tetrahedral_shape_gradients(mesh.nodes, mesh.elements)

    # Data
    data_dir = Path(cfg["data"]["data_dir"])
    if curriculum_enabled:
        dataset_specs = curriculum_cfg["datasets"]
    else:
        dataset_specs = {
            "default": {
                "name": str(cfg["data"]["dataset_name"]),
                "traction_type": str(cfg["data"]["traction_type"]),
            }
        }

    data_loaders: dict[str, MGNData] = {}
    for key, spec in dataset_specs.items():
        dataset_name = str(spec["name"])
        dataset_path = data_dir / dataset_name
        dataset_cfg = deep_merge(
            cfg,
            {
                "data": {
                    "dataset_name": dataset_name,
                    "traction_type": str(spec["traction_type"]),
                }
            },
        )
        if not dataset_path.exists():
            dataset = generate_inertial_dataset(
                dataset_cfg,
                device=device,
                trac_type=str(spec["traction_type"]),
            )
        else:
            dataset = torch.load(
                dataset_path,
                map_location=device,
                weights_only=False,
            )
        data_loaders[key] = MGNData(
            dataset=dataset,
            mesh=mesh,
            device=device,
            dtype=dtype,
        )

    # Model
    model_cfg = cfg["model"]
    mgn = MeshGraphNet(
        node_in_dim=int(model_cfg["node_in_dim"]),
        edge_in_dim=int(model_cfg["edge_in_dim"]),
        latent_dim=int(model_cfg["latent_dim"]),
        hidden_dim=int(model_cfg["hidden_dim"]),
        num_layers=int(model_cfg["num_layers"]),
        output_dim=int(model_cfg["output_dim"]),
    ).to(device=device, dtype=dtype)

    optimizer = Adam(
        mgn.parameters(),
        lr=float(cfg["optimizer"]["lr"]),
        weight_decay=float(cfg["optimizer"].get("weight_decay", 0.0)),
    )

    # Physics Constants
    p_cfg = cfg["physics"]
    tissue = p_cfg["tissue"]
    alphas = torch.tensor(p_cfg["alphas"][tissue], device=device, dtype=dtype)
    mus_list = [float(mu) for mu in p_cfg["mus"][tissue]]
    mus = torch.tensor(mus_list, device=device, dtype=dtype)
    lam = float(p_cfg["lam"])  # TO SEARCH
    beta = float(p_cfg["beta"])  # TO SEARCH
    b = torch.tensor(p_cfg["body_force"], device=device, dtype=dtype)
    rho = torch.tensor(p_cfg["rho_0"], device=device, dtype=dtype)
    # We should take the odgen coefficient from the model, but who cares ¯\_(ツ)_/¯

    zeta = float(p_cfg["zeta"])
    alpha_rayleigh, beta_rayleigh = rayleigh_coefficients(
        zeta,
        [float(frequency) for frequency in p_cfg["f"]],
    )

    right_nodes = mesh.get_boundary(mesh.boundary_nodes, "right")
    right_faces = mesh.get_boundary(mesh.boundary_faces, "right")
    right_elements = mesh.get_boundary(mesh.boundary_elements, "right")
    right_areas = mesh.get_boundary(mesh.boundary_areas, "right")
    n_right = torch.tensor([1.0, 0.0, 0.0], dtype=dtype, device=device).expand(
        right_faces.shape[0], -1
    )

    mesh_phys = MeshPhysics(
        dN_dX=dN_dX,
        M_a=compute_nodal_masses(mesh, rho),
        right_nodes=right_nodes,
        right_elements=right_elements,
        right_areas=right_areas,
        n_right=n_right,
        num_right_faces=right_faces.shape[0],
    )

    u_scales = []
    psi_scales = []
    trac_scales = []
    force_scales = []
    velocity_scales = []
    acceleration_scales = []

    for loader in data_loaders.values():
        s = loader.get_scales()
        u_scales.append(s.u_scale)
        psi_scales.append(s.psi_scale)
        trac_scales.append(s.trac_scale)
        force_scales.append(s.force_scale)
        velocity_scales.append(s.velocity_scale)
        acceleration_scales.append(s.acceleration_scale)

    scales = LossScales(
        u_scale=torch.stack(u_scales).mean(),
        psi_scale=torch.stack(psi_scales).mean(),
        trac_scale=torch.stack(trac_scales).max(),
        force_scale=torch.stack(force_scales).mean(),
        velocity_scale=torch.stack(velocity_scales).mean(),
        acceleration_scale=torch.stack(acceleration_scales).mean(),
    )

    # Training Parameters
    ## Annealing
    causal_cfg = t_cfg["causal_annealing"]
    eps_init = float(causal_cfg["eps_init"])
    eps_final = float(causal_cfg["eps_final"])
    causal_annealing_enabled = bool(causal_cfg.get("enabled", True))

    configured_loss_weights = t_cfg.get("loss_weights", {})
    loss_enable = {
        "lambda_data": float(configured_loss_weights.get("lambda_data", 1.0)),
        "lambda_dirichlet": float(configured_loss_weights.get("lambda_dirichlet", 0.0)),
        "lambda_neumann": float(configured_loss_weights.get("lambda_neumann", 0.0)),
        "lambda_pako": float(configured_loss_weights.get("lambda_pako", 0.0)),
    }

    loss_weights = {
        "lambda_data": 1.0,
        "lambda_dirichlet": 0.0,
        "lambda_neumann": 0.0,
        "lambda_pako": 0.0,
    }

    warming_epochs = int(t_cfg["warming_epochs"])
    checkpoint_every = int(t_cfg.get("checkpoint_every", 500))
    if warming_epochs == 0:
        loss_weights = loss_enable.copy()

    directions = ("left", "right", "bottom", "top", "back", "front")
    node_type = torch.zeros((mesh.n_nodes, len(directions)), dtype=dtype, device=device)
    for i, direction in enumerate(directions):
        node_type[mesh.get_boundary(mesh.boundary_nodes, direction), i] = 1.0

    # Training Loop
    logger.info("Start Hybrid MSG training...")
    print(f"Training {model_name}")
    for epoch in tqdm(range(1, epochs + 1), desc="Epochs"):
        if curriculum_enabled:
            stage_idx, stage = next(
                (i, s)
                for i, s in enumerate(curriculum_cfg["stages"])
                if epoch <= s["end_epoch"]
            )
            window_steps = stage["window_steps"]
            trajectory_key = random.choice(list(window_steps))
            data_loader = data_loaders[trajectory_key]
            time_steps = window_steps[trajectory_key]

            stage_start = (
                1
                if stage_idx == 0
                else curriculum_cfg["stages"][stage_idx - 1]["end_epoch"] + 1
            )
            stage_end = stage["end_epoch"]
            stage_progress = (epoch - stage_start) / max(stage_end - stage_start, 1)
        else:
            trajectory_key = "default"
            data_loader = data_loaders[trajectory_key]
            time_steps = data_loader.num_steps
            stage_progress = (epoch - 1) / max(epochs - 1, 1)

        # Initialisation
        u_prev = torch.zeros((mesh.n_nodes, 3), dtype=dtype, device=device)
        velocity_prev = torch.zeros_like(u_prev)
        acceleration_prev = torch.zeros_like(u_prev)

        world_pos = mesh.nodes.clone()

        cumulative_previous_loss = torch.zeros((), dtype=dtype, device=device)
        total_epoch_loss = torch.zeros((), dtype=dtype, device=device)
        epoch_metrics = []

        # Causal annealing
        if not causal_annealing_enabled:
            eps = 0.0
        elif epoch > warming_epochs:
            eps = eps_init * ((eps_final / eps_init) ** stage_progress)
        else:
            eps = eps_init

        dt = data_loader.dt

        optimizer.zero_grad()
        for t_step in range(time_steps):
            batch = data_loader.get_batch(t_step)
            velocity_feat = velocity_prev / scales.velocity_scale
            acceleration_feat = acceleration_prev / scales.acceleration_scale

            trac_feat = torch.zeros((mesh.n_nodes, 3), device=device, dtype=dtype)
            trac_feat[mesh_phys.right_nodes] = batch.trac_ext / scales.trac_scale

            graph = create_graph(
                mesh=mesh,
                world_pos=world_pos,
                node_type=node_type,
                velocity=velocity_feat,
                acceleration=acceleration_feat,
                boundary_traction=trac_feat,
                device=device,
                dtype=dtype,
            )

            # Get the prediction
            u_tt = mgn(graph).to(dtype=dtype) * scales.acceleration_scale

            # Get dynamics
            u_t = velocity_prev + (dt / 2.0) * (acceleration_prev + u_tt)
            u = u_prev + dt * velocity_prev + (dt**2 / 4.0) * (acceleration_prev + u_tt)

            # Get kinematics
            grad_u = stencil_grad(u, mesh.elements, dN_dX)
            kin = Kinematics(grad_u)
            ogden = Ogden(mus=mus, alphas=alphas, beta=beta, lam=lam, kin=kin)
            psi = ogden.get_psi()
            P = ogden.get_P()

            state = BodyState(
                u=u,
                u_t=u_t,
                u_tt=u_tt,
                P=P,
                b=b,
                rho=rho,
                psi=psi,
            )

            # Loss compute
            l_step, metrics = compute_step_loss(
                alpha_rayleigh=alpha_rayleigh,
                beta_rayleigh=beta_rayleigh,
                weights=loss_weights,
                mesh=mesh,
                mesh_phys=mesh_phys,
                batch=batch,
                ogden=ogden,
                state=state,
                scales=scales,
            )

            causal_w = torch.exp(-eps * (cumulative_previous_loss / time_steps))

            weighted_loss = causal_w * l_step
            total_epoch_loss = total_epoch_loss + weighted_loss.detach()
            (weighted_loss / time_steps).backward()

            # Update rollout prediction terms
            cumulative_previous_loss += l_step.detach().to(dtype=dtype)
            u_prev = u.detach().clone()
            velocity_prev = u_t.detach()
            acceleration_prev = u_tt.detach()
            world_pos = (mesh.nodes + u_prev).detach()

            epoch_metrics.append(
                {
                    **metrics,
                    "causal_w": causal_w.detach(),
                    "||u||": u.abs().mean().detach(),
                    "||u_t||": u_t.abs().mean().detach(),
                    "||u_tt||": u_tt.abs().mean().detach(),
                }
            )

        if epoch == warming_epochs and epoch_metrics:
            temp_metric = {
                name: torch.stack(
                    [
                        step_metrics[name].detach().to(device=device)
                        for step_metrics in epoch_metrics
                    ]
                )
                .mean()
                .clamp_min(1e-8)
                for name in ("l_data", "l_dirichlet", "l_neumann", "l_pako")
            }
            neumann_norm = (temp_metric["l_data"] / temp_metric["l_neumann"]).clamp(
                max=1.0
            )
            dirichlet_norm = (temp_metric["l_data"] / temp_metric["l_dirichlet"]).clamp(
                max=1.0
            )
            pako_norm = (temp_metric["l_data"] / temp_metric["l_pako"]).clamp(max=1.0)

            loss_weights = {
                "lambda_data": loss_enable["lambda_data"],
                "lambda_dirichlet": loss_enable["lambda_dirichlet"],
                #* dirichlet_norm.item(),
                "lambda_neumann": loss_enable["lambda_neumann"], #* neumann_norm.item(),
                "lambda_pako": loss_enable["lambda_pako"],# * pako_norm.item(),
            }
            logger.info("Post-warmup loss weights: %s", loss_weights)

        # Weight optimisation
        torch.nn.utils.clip_grad_norm_(
            mgn.parameters(),
            max_norm=1.0,
            error_if_nonfinite=True,
        )
        optimizer.step()

        metric_names = (
            "causal_w",
            "l_step",
            "l_data",
            "l_dirichlet",
            "l_neumann",
            "l_pako",
            "||u||",
            "||u_t||",
            "||u_tt||",
        )
        logged_metrics = torch.stack(
            [
                torch.stack([step_data[name] for step_data in epoch_metrics])
                for name in metric_names
            ]
        ).cpu()

        log_entries = []
        for t_step in range(time_steps):
            log_entry = {
                "epoch": epoch,
                "step": t_step,
                "trajectory": trajectory_key,
                "window_steps": time_steps,
                "causal_w": logged_metrics[0, t_step].item(),
                "eps": eps,
                **{
                    name: logged_metrics[index, t_step].item()
                    for index, name in enumerate(metric_names[1:], start=1)
                },
            }
            log_entries.append(log_entry)
        metrics_logger.log_many(log_entries)

        avg_epoch_loss = total_epoch_loss.detach().item() / time_steps
        logger.info(
            f"Epoch {epoch}/{epochs} Complete | Avg Step Loss: {avg_epoch_loss:.6f}"
        )

        if checkpoint_every and epoch % checkpoint_every == 0:
            checkpoint_path = checkpoint_dir / f"{model_name}_{epoch}.pt"
            torch.save(
                _checkpoint_payload(mgn, cfg, scales),
                checkpoint_path,
            )
            if checkpoint_callback is not None:
                checkpoint_callback(checkpoint_path, epoch, cfg)

    # Final Save
    torch.save(
        _checkpoint_payload(mgn, cfg, scales),
        output_dir / f"{model_name}.pt",
    )
    logger.info("Training Completed Successfully!")
    logger.info("-----------------------------Train Ended-----------------------------")

    return output_dir / f"{model_name}.pt"


if __name__ == "__main__":
    cfg = load_config("config.yaml")
    callback = None
    train(cfg=cfg, checkpoint_callback=callback)
