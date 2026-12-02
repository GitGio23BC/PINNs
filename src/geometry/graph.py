from dataclasses import dataclass

import torch

from .mesh import Mesh


@dataclass
class Graph:
    mesh_nodes: torch.Tensor
    senders: torch.Tensor
    receivers: torch.Tensor
    node_features: torch.Tensor
    edge_features: torch.Tensor

    @property
    def n_nodes(self) -> int:
        return self.mesh_nodes.shape[0]

    @property
    def n_edges(self) -> int:
        return self.senders.shape[0]


def create_graph(
    mesh: Mesh,
    node_type: torch.Tensor,
    world_pos: torch.Tensor,
    velocity: torch.Tensor,
    acceleration: torch.Tensor,
    boundary_traction: torch.Tensor,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> Graph:

    u = mesh.nodes.clone().to(device=device, dtype=dtype)
    x = world_pos.clone().to(device=device, dtype=dtype)

    senders = torch.cat([mesh.edges[:, 0], mesh.edges[:, 1]], dim=0).to(
        device=device, dtype=torch.long
    )
    receivers = torch.cat([mesh.edges[:, 1], mesh.edges[:, 0]], dim=0).to(
        device=device, dtype=torch.long
    )

    u_rel = u[senders] - u[receivers]
    u_dist = torch.linalg.vector_norm(u_rel, dim=-1, keepdim=True)

    x_rel = x[senders] - x[receivers]
    x_dist = torch.linalg.vector_norm(x_rel, dim=-1, keepdim=True)

    node_type = node_type.to(device=device, dtype=dtype)

    velocity_feature = torch.as_tensor(velocity, device=device, dtype=dtype)
    acceleration_feature = torch.as_tensor(acceleration, device=device, dtype=dtype)

    traction_feature = torch.as_tensor(boundary_traction, device=device, dtype=dtype)
    node_features = torch.cat(
        [node_type, velocity_feature, traction_feature, acceleration_feature], dim=-1
    )

    edge_features = torch.cat([u_rel, u_dist, x_rel, x_dist], dim=-1)

    return Graph(
        mesh_nodes=u,
        senders=senders,
        receivers=receivers,
        node_features=node_features,
        edge_features=edge_features,
    )
