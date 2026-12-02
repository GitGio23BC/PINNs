import torch


def tetrahedral_shape_gradients(
    nodes: torch.Tensor, elements: torch.Tensor
) -> torch.Tensor:
    p0 = nodes[elements[:, 0]]
    p1 = nodes[elements[:, 1]]
    p2 = nodes[elements[:, 2]]
    p3 = nodes[elements[:, 3]]

    e1 = p1 - p0
    e2 = p2 - p0
    e3 = p3 - p0

    J = torch.stack((e1, e2, e3), dim=-1)
    invJ = torch.linalg.inv(J)

    grad0 = -invJ.sum(dim=1, keepdim=True)
    dN_dX = torch.cat((grad0, invJ), dim=1)

    return dN_dX


def stencil_grad(
    y: torch.Tensor, elements: torch.Tensor, dN_dX: torch.Tensor
) -> torch.Tensor:

    # Get each element value
    y_elem = y[elements]

    # grad_y = u_elem^T @ dN_dX for each node a
    grad_u = torch.einsum("eai, eaj -> eij", y_elem, dN_dX)
    return grad_u
