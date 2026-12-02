from pathlib import Path

import matplotlib.pyplot as plt
import torch

from ..geometry import create_mesh_3D
from ..loader import generate_inertial_dataset
from ..utils import deep_merge, load_config
from .animate_dataset import animate_ground_truth


def show_dataset(
    trac_type: str | None = None,
    dtype: torch.dtype = torch.float32,
    dataset_name: str | None = None,
    cfg: dict | None = None,
) -> None:
    if cfg is None:
        cfg = load_config()
    device = torch.device("cpu")
    output_dir = Path(cfg.get("output_dir", "./output"))
    output_dir.mkdir(parents=True, exist_ok=True)

    if dataset_name is None:
        dataset_name = str(cfg["data"]["dataset_name"]) if trac_type is None else f"F_{trac_type}_3D.pt"
    trac_type = str(trac_type or cfg["data"]["traction_type"])
    dataset_path = Path(cfg["data"]["data_dir"]) / dataset_name

    if not dataset_path.exists():
        dataset_cfg = deep_merge(cfg, {"data": {"dataset_name": dataset_name, "traction_type": trac_type}})
        dataset = generate_inertial_dataset(dataset_cfg, device=device, trac_type=trac_type)
    else:
        dataset = torch.load(dataset_path, map_location=device, weights_only=False)

    dm = cfg["domain"]
    mesh = create_mesh_3D(
        width=float(dm["x_range"][1] - dm["x_range"][0]),
        height=float(dm["y_range"][1] - dm["y_range"][0]),
        depth=float(dm["z_range"][1] - dm["z_range"][0]),
        nx=int(dm["nx"]),
        ny=int(dm["ny"]),
        nz=int(dm["nz"]),
        device=device,
    )

    time_axis = dataset["time"].to(dtype=dtype)
    displacement = dataset["u"].to(dtype=dtype)

    vol_weights = torch.zeros(mesh.n_nodes, dtype=dtype, device=device)
    vol_weights.index_add_(
        0, mesh.elements.reshape(-1), (mesh.elements_volume.to(dtype=dtype) / 4).repeat_interleave(4)
    )
    avg_disp = (displacement * vol_weights[None, :, None]).sum(dim=1) / vol_weights.sum()

    left_nodes = mesh.get_boundary(mesh.boundary_nodes, "left")
    left_weights = mesh.get_boundary_nodal_areas("left").to(dtype=dtype)[left_nodes]
    avg_clamp_disp = (displacement[:, left_nodes, :] * left_weights[None, :, None]).sum(dim=1) / left_weights.sum()

    right_nodes = mesh.get_boundary(mesh.boundary_nodes, "right")
    right_weights = mesh.get_boundary_nodal_areas("right").to(dtype=dtype)[right_nodes]
    traction = dataset["trac_ext"].to(dtype=dtype)
    if traction.ndim == 2:
        traction = traction[:, None, :].expand(-1, len(right_nodes), -1)

    weighted_traction = traction * right_weights[None, :, None]
    avg_traction = weighted_traction.sum(dim=1) / right_weights.sum()
    resultant_force = weighted_traction.sum(dim=1)

    fig, axes = plt.subplots(2, 3, figsize=(20, 10))
    axs = axes.flat

    def plot_components(ax, values: torch.Tensor, title: str, ylabel: str):
        values = values.detach().cpu()
        for comp, label in enumerate((r"$x$", r"$y$", r"$z$")):
            ax.plot(time_axis.cpu(), values[:, comp], label=label)
        ax.set_title(title)
        ax.set_xlabel("Time [s]")
        ax.set_ylabel(ylabel)
        ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useMathText=True)
        ax.legend(title="Component")
        ax.grid(True, which="both", ls="--", alpha=0.3)

    plot_components(axs[0], avg_disp, "Average Displacement", "Displacement [m]")
    axs[1].plot(time_axis.cpu(), dataset["psi"].to(dtype=dtype).cpu(), label="Internal energy")
    axs[1].set_title("Internal Energy")
    axs[1].set_xlabel("Time [s]")
    axs[1].set_ylabel("Energy [J]")
    axs[1].ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useMathText=True)
    axs[1].legend()
    axs[1].grid(True, which="both", ls="--", alpha=0.3)
    plot_components(axs[2], avg_clamp_disp, "Average Clamp Displacement", "Displacement [m]")
    plot_components(axs[3], avg_traction, "Average Right Traction", "Traction [Pa]")
    plot_components(axs[4], resultant_force, "Resultant Load", "Force [N]")
    axs[5].set_visible(False)

    fig.tight_layout()
    out_path = output_dir / f"{Path(dataset_name).stem}.png"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Dataset plot saved to: {out_path}")


if __name__ == "__main__":
    cfg = load_config()
    show_dataset(cfg=cfg)
    animate_ground_truth(cfg=cfg)