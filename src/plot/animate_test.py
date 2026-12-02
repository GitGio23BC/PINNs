# animate_test.py
from pathlib import Path
from tkinter import Tk
from tkinter.filedialog import askopenfilename

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.loader import generate_inertial_dataset
from src.utils import deep_merge, load_config

from .evaluation import run_rollout
from .render_3d import compute_bounds, draw_deformed_mesh, export_animation


def animate_deformation(
    model_path: Path | None = None,
    output_filename: str | None = None,
    fps: int = 20,
    cfg: dict | None = None,
) -> None:
    if cfg is None:
        cfg = load_config()

    device = torch.device(cfg["training"].get("device", "cpu"))
    model_name = str(cfg["model"]["model_name"])
    default_dir = Path(cfg.get("output_dir", "./output")) / model_name
    model_file = model_path or default_dir / f"{model_name}.pt"
    if not model_file.exists():
        raise FileNotFoundError(f"Missing model file: {model_file}")

    data_dir = Path(cfg["data"]["data_dir"])
    dataset_name = str(cfg["data"]["dataset_name"])
    dataset_path = data_dir / dataset_name
    if not dataset_path.exists():
        generate_inertial_dataset(
            cfg=cfg,
            device=device,
            trac_type=str(cfg["data"]["traction_type"]),
        )

    result = run_rollout(model_file, cfg, dataset_path, compute_stress_strain=False)
    time_grid = result.time.numpy()
    nodes_ref = result.nodes.numpy()
    boundary_faces = result.boundary_faces.numpy()
    right_nodes = result.right_nodes.numpy()
    u_exact = result.reference.numpy()
    u_pred = result.predictions.numpy()

    traction = result.traction.numpy()
    if traction.ndim == 2:
        traction = np.broadcast_to(
            traction[:, None, :], (len(time_grid), len(right_nodes), 3)
        )

    pos_exact = nodes_ref[None, :, :] + u_exact
    pos_pred = nodes_ref[None, :, :] + u_pred
    spans = nodes_ref.max(axis=0) - nodes_ref.min(axis=0)
    bounds = compute_bounds([pos_exact, pos_pred], spans)

    mag_exact = np.linalg.norm(u_exact, axis=-1)
    mag_pred = np.linalg.norm(u_pred, axis=-1)
    color_norm = plt.Normalize(  # type:ignore
        vmin=0.0, vmax=max(float(mag_exact.max()), float(mag_pred.max()), 1e-4)
    )  # type: ignore

    fig = plt.figure(figsize=(18, 8))
    ax_gt = fig.add_subplot(121, projection="3d")
    ax_pred = fig.add_subplot(122, projection="3d")
    fig.colorbar(
        plt.cm.ScalarMappable(cmap="viridis", norm=color_norm),
        ax=[ax_gt, ax_pred],
        shrink=0.7,
        pad=0.05,
        orientation="horizontal",
        fraction=0.04,
        label="Displacement Magnitude ||u|| [m]",
    )

    def update(frame: int):
        t_val = float(time_grid[frame])
        draw_deformed_mesh(
            ax_gt,
            pos_exact[frame],
            mag_exact[frame],
            boundary_faces,
            color_norm,
            right_nodes,
            traction[frame],
            float(spans.max()),
            bounds,
            spans,
            title=f"Ground Truth (t = {t_val:.3f} s)",
        )
        draw_deformed_mesh(
            ax_pred,
            pos_pred[frame],
            mag_pred[frame],
            boundary_faces,
            color_norm,
            right_nodes,
            traction[frame],
            float(spans.max()),
            bounds,
            spans,
            title=f"MeshGraphNet PINN (t = {t_val:.3f} s)",
            show_legend_note=True,
        )
        return []

    out_name = output_filename or f"{model_file.stem}_deformation.mp4"
    export_animation(fig, update, len(time_grid), model_file.parent / out_name, fps=fps)


if __name__ == "__main__":
    cfg = load_config()
    out_dir = Path(cfg["output_dir"])
    if cfg.get("bulk", False):
        for model_file in out_dir.glob("*/*.pt"):
            if "checkpoints" not in model_file.parts:
                animate_deformation(model_file, cfg=cfg)
    else:
        Tk().withdraw()
        selected = askopenfilename(
            initialdir=out_dir, filetypes=[("PyTorch Models", "*.pt")]
        )
        if selected:
            animate_deformation(model_path=Path(selected), cfg=cfg)
