import torch

from src.geometry.mesh import Mesh


def rayleigh_coefficients(
    zeta: float,
    frequencies_hz: list[float] | tuple[float, float],
) -> tuple[float, float]:

    omega_min, omega_max = sorted(
        2.0 * torch.pi * frequency for frequency in frequencies_hz
    )
    omega_sum = omega_min + omega_max
    alpha_mass = 2.0 * zeta * omega_min * omega_max / omega_sum
    beta_stiffness = 2.0 * zeta / omega_sum
    return alpha_mass, beta_stiffness


def compute_nodal_masses(mesh: Mesh, rho: torch.Tensor) -> torch.Tensor:
    nodal_masses = torch.zeros(
        mesh.n_nodes,
        dtype=mesh.nodes.dtype,
        device=mesh.nodes.device,
    )
    element_masses = rho * mesh.elements_volume
    mass_per_corner = element_masses / 4.0

    for i in range(4):
        nodal_masses.scatter_add_(0, mesh.elements[:, i], mass_per_corner)

    return nodal_masses.unsqueeze(-1)


def compute_internal_nodal_forces(
    P: torch.Tensor,
    mesh: Mesh,
    dN_dX: torch.Tensor,
) -> torch.Tensor:
    f_int_local = torch.einsum("eij, eaj, e -> eai", P, dN_dX, mesh.elements_volume)

    F_int = torch.zeros(
        (mesh.n_nodes, 3),
        dtype=P.dtype,
        device=P.device,
    )
    for i in range(4):
        F_int.scatter_add_(
            0,
            mesh.elements[:, i].unsqueeze(-1).expand(-1, 3),
            f_int_local[:, i, :],
        )

    return F_int


def pako_residual(
    P: torch.Tensor,
    mesh: Mesh,
    dN_dX: torch.Tensor,
    b: torch.Tensor,
    rho: torch.Tensor,
    u: torch.Tensor,
    u_t: torch.Tensor,
    u_tt: torch.Tensor,
    alpha_rayleigh: float = 0.0,
    beta_rayleigh: float = 0.0,
    F_ext: torch.Tensor | None = None,
    M_a : torch.Tensor | None = None,
) -> torch.Tensor:
    if M_a is None:
        M_a = compute_nodal_masses(mesh, rho)
    F_int = compute_internal_nodal_forces(P, mesh, dN_dX)

    F_body = M_a * b.unsqueeze(0)
    F_inertia = M_a * u_tt

    F_damp = alpha_rayleigh * M_a * u_t
    if beta_rayleigh != 0.0:
        K_u_t = torch.autograd.grad(
            outputs=F_int,
            inputs=u,
            grad_outputs=u_t,
            create_graph=True,
            retain_graph=True,
        )[0]
        F_damp = F_damp + beta_rayleigh * K_u_t

    R = F_int + F_inertia + F_damp - F_body

    if F_ext is not None:
        R = R - F_ext

    return R
