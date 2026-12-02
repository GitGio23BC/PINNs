from dataclasses import dataclass

import torch

from ..geometry import Mesh


@dataclass
class MeshPhysics:
    dN_dX: torch.Tensor
    M_a: torch.Tensor
    right_nodes: torch.Tensor
    right_elements: torch.Tensor
    right_areas: torch.Tensor
    n_right: torch.Tensor
    area_weights:torch.Tensor
    num_right_faces: int


@dataclass
class LossScales:
    u_scale: torch.Tensor | float
    trac_scale: torch.Tensor | float
    force_scale: torch.Tensor | float
    psi_scale: torch.Tensor | float
    velocity_scale: torch.Tensor | float = 1.0
    acceleration_scale: torch.Tensor | float = 1.0


@dataclass
class BodyState:
    b: torch.Tensor
    rho: torch.Tensor
    u: torch.Tensor
    u_t: torch.Tensor
    u_tt: torch.Tensor
    P: torch.Tensor
    psi: torch.Tensor


@dataclass
class MGNBatch:
    t: torch.Tensor
    dt: float
    X_ref: torch.Tensor
    u_exact: torch.Tensor
    psi_exact: torch.Tensor
    u_fixed_exact: torch.Tensor
    trac_ext: torch.Tensor
    F_ext: torch.Tensor


class MGNData:
    def __init__(
        self,
        dataset: dict[str, torch.Tensor],
        mesh: Mesh,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.dataset = {
            key: value.to(device=device, dtype=dtype)
            if isinstance(value, torch.Tensor) and value.is_floating_point()
            else value.to(device=device)
            if isinstance(value, torch.Tensor)
            else value
            for key, value in dataset.items()
        }

        self.time = self.dataset["time"]
        self.num_steps = len(self.time)
        self.dt = float((self.time[-1] - self.time[0]) / max(self.num_steps - 1, 1))
        self.mesh = mesh
        self.device = device
        self.dtype = dtype

        trac_ext = self.dataset["trac_ext"]

        self.right_nodes = mesh.get_boundary(self.mesh.boundary_nodes, "right")
        self.right_nodal_areas = mesh.get_boundary_nodal_areas("right")[
            self.right_nodes
        ]

        F_ext = torch.zeros(
            (trac_ext.shape[0], mesh.n_nodes, 3),
            dtype=dtype,
            device=device,
        )
        F_ext[:, self.right_nodes, :] = (
            trac_ext[:, None, :] * self.right_nodal_areas[None, :, None]
        )
        self.dataset["F_ext"] = F_ext

    def get_trajectory(self) -> MGNBatch:

        return MGNBatch(
            t=self.time.detach(),
            dt=self.dt,
            X_ref=self.dataset["nodes"].detach(),
            u_exact=self.dataset["u"].detach(),
            psi_exact=self.dataset["psi"].detach(),
            u_fixed_exact=self.dataset["u_fixed"].detach(),
            trac_ext=self.dataset["trac_ext"].detach(),
            F_ext=self.dataset["F_ext"].detach(),
        )

    def get_batch(self, step: int) -> MGNBatch:

        return MGNBatch(
            t=self.time[step].detach(),
            dt=self.dt,
            X_ref=self.dataset["nodes"].detach(),
            u_exact=self.dataset["u"][step].detach(),
            psi_exact=self.dataset["psi"][step].detach(),
            u_fixed_exact=self.dataset["u_fixed"][step].detach(),
            trac_ext=self.dataset["trac_ext"][step].detach(),
            F_ext=self.dataset["F_ext"][step].detach(),
        )

    def get_scales(self) -> LossScales:
        u_traj = self.dataset["u"]

        u_scale = u_traj.square().mean().sqrt().clamp_min(1e-8).detach()
        psi_scale = self.dataset["psi"].square().mean().sqrt().clamp_min(1e-8).detach()
        trac_scale = self.dataset["trac_ext"].abs().max().clamp_min(1e-8).detach()

        velocity_scale = (
            self.dataset["u_t"].square().mean().sqrt().clamp_min(1e-8).detach()
        )
        acceleration_scale = (
            self.dataset["u_tt"].square().mean().sqrt().clamp_min(1e-8).detach()
        )

        force_scale = (
            (trac_scale * self.right_nodal_areas)
            .square()
            .mean()
            .sqrt()
            .clamp_min(1e-8)
            .detach()
        )

        return LossScales(
            u_scale=u_scale,
            psi_scale=psi_scale,
            trac_scale=trac_scale,
            force_scale=force_scale,
            velocity_scale=velocity_scale,
            acceleration_scale=acceleration_scale,
        )
