# animate_dataset.py
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.geometry import create_mesh_3D
from src.loader import generate_inertial_dataset
from src.utils import deep_merge, load_config

from .render_3d import compute_bounds, draw_deformed_mesh, export_animation


def animate_ground_truth(
    data_name: str | None = None,
    fps: int = 20,
    traction_type: str | None = None,
    output_filename: str | None = None,
    cfg: dict | None = None,
) -> None:
    if cfg is None:
        cfg = load_config()
    device = torch.device("cpu")
    output_dir = Path(cfg.get("output_dir", "./output"))
    output_dir.mkdir(parents=True, exist_ok=True)

    data_name = data_name or str(cfg["data"]["dataset_name"])
    traction_type = traction_type or str(cfg["data"]["traction_type"])
    dataset_path = Path(cfg["data"]["data_dir"]) / data_name

    if not dataset_path.exists():
        dataset_cfg = deep_merge(
            cfg, {"data": {"dataset_name": data_name, "traction_type": traction_type}}
        )
        dataset = generate_inertial_dataset(dataset_cfg, device=device, trac_type=traction_type)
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

    time_grid = dataset["time"].cpu().numpy()
    u_exact = dataset["u"].cpu().numpy()
    nodes_ref = mesh.nodes.cpu().numpy()
    boundary_faces = mesh.get_boundary(mesh.boundary_faces).cpu().numpy()
    right_nodes = mesh.get_boundary(mesh.boundary_nodes, "right").cpu().numpy()

    traction = dataset["trac_ext"].cpu().numpy()
    if traction.ndim == 2:
        traction = np.broadcast_to(traction[:, None, :], (len(time_grid), len(right_nodes), 3))

    positions = nodes_ref[None, :, :] + u_exact
    spans = np.array([mesh.width, mesh.height, mesh.depth])
    bounds = compute_bounds([positions], spans)
    mag_exact = np.linalg.norm(u_exact, axis=-1)
    color_norm = plt.Normalize(vmin=0.0, vmax=max(float(mag_exact.max()), 1e-4))  # type: ignore

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")
    fig.colorbar(
        plt.cm.ScalarMappable(cmap="viridis", norm=color_norm),
        ax=ax,
        shrink=0.7,
        pad=0.1,
        label="Displacement Magnitude ||u|| [m]",
    )

    def update(frame: int):
        draw_deformed_mesh(
            ax, positions[frame], mag_exact[frame], boundary_faces, color_norm,
            right_nodes, traction[frame], float(spans.max()), bounds, spans,
            title=f"Dataset Ground Truth (t = {float(time_grid[frame]):.3f} s)",
            show_legend_note=True,
        )
        return []

    stem = Path(output_filename or data_name).stem
    export_animation(fig, update, len(time_grid), output_dir / stem, fps=fps)


if __name__ == "__main__":
    animate_ground_truth()