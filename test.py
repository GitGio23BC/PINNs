from pathlib import Path
from tkinter import Tk
from tkinter.filedialog import askopenfilename

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.loader import generate_inertial_dataset
from src.plot import animate_deformation, run_rollout
from src.utils import deep_merge, load_config


def _load_runtime_config(
    base_cfg: dict, model_file: Path, device: torch.device
) -> dict:
    checkpoint = torch.load(model_file, map_location=device, weights_only=False)
    checkpoint_cfg = checkpoint.get("config")
    runtime_cfg = (
        deep_merge(base_cfg, checkpoint_cfg)
        if isinstance(checkpoint_cfg, dict)
        else dict(base_cfg)
    )
    runtime_cfg["training"]["device"] = str(device)
    return runtime_cfg


def test(
    model_path: Path | None = None,
    dataset_path: Path | None = None,
    cfg: dict | None = None,
) -> None:
    if cfg is None:
        cfg = load_config("config.yaml")

    device = torch.device(cfg["training"].get("device", "cuda"))
    model_name = str(cfg["model"]["model_name"])
    base_output_dir = Path(cfg.get("output_dir", "./output")) / model_name
    model_file = model_path or base_output_dir / f"{model_name}.pt"

    data_dir = Path(cfg["data"]["data_dir"])
    dataset_name = str(cfg["data"]["dataset_name"])
    dataset_path = data_dir / dataset_name
    if not dataset_path.exists():
        generate_inertial_dataset(
            cfg=cfg,
            device=device,
            trac_type=str(cfg["data"]["traction_type"]),
        )

    result = run_rollout(model_file, cfg, dataset_path)
    scores = result.metrics

    output_dir = model_file.parent
    fig, axes = plt.subplots(nrows=2, ncols=3, figsize=(18, 9))
    fig.suptitle(
        f"Model Evaluation: {model_file.name} on {dataset_path.name} "
        f"| Relative L2 Error: {scores['final_l2']:.2%}",
        fontsize=13,
        fontweight="bold",
    )

    # 1. Training Convergence
    metrics_path = output_dir / f"metrics_{model_file.stem}.csv"
    losses = {
        "l_data": "red",
        "l_pako": "blue",
        "l_dirichlet": "green",
        "l_neumann": "magenta",
    }
    if metrics_path.exists():
        df = pd.read_csv(metrics_path)
        loss_cols = [c for c in ("l_step", *losses.keys()) if c in df.columns]
        epoch_df = (
            df.groupby("epoch")[loss_cols].mean() if "epoch" in df.columns else df
        )
        axes[0, 0].plot(
            epoch_df.index,
            epoch_df["l_step"],
            color="black",
            label="Total Loss",
            linewidth=1.5,
        )
        for name, color in losses.items():
            if name in epoch_df.columns:
                axes[0, 0].plot(
                    epoch_df.index,
                    epoch_df[name],
                    color=color,
                    linestyle="--",
                    label=name,
                    alpha=0.7,
                )
        axes[0, 0].set_yscale("log")
        axes[0, 0].set_title("Training Loss Convergence")
        axes[0, 0].set_xlabel("Epoch")
        axes[0, 0].set_ylabel("Mean Loss")
        axes[0, 0].legend()
        axes[0, 0].grid(True, which="both", ls="--", alpha=0.3)
    else:
        axes[0, 0].text(0.5, 0.5, "metrics.csv not found", ha="center", va="center")

    # 2. Final Deformed State
    axes[0, 1].remove()
    ax3d = fig.add_subplot(2, 3, 2, projection="3d")
    nodes = result.nodes.numpy()
    u_final = result.predictions[-1].numpy()
    sc = ax3d.scatter(
        nodes[:, 0] + u_final[:, 0],
        nodes[:, 1] + u_final[:, 1],
        nodes[:, 2] + u_final[:, 2],  # type: ignore
        c=np.linalg.norm(u_final, axis=-1),
        cmap="viridis",
        s=15,
        alpha=0.8,
    )
    plt.colorbar(sc, ax=ax3d, label=r"$\|\mathbf{u}\|$ Magnitude [m]", pad=0.1)
    ax3d.scatter(
        nodes[:, 0],
        nodes[:, 1],
        nodes[:, 2],  # type: ignore
        c="gray",
        alpha=0.1,
        s=5,
        label="Reference",
    )  # type: ignore
    ax3d.set_title("Final Deformed State 3D ($t = T$)")
    ax3d.set_xlabel("X [m]")
    ax3d.set_ylabel("Y [m]")
    ax3d.set_zlabel("Z [m]")
    ax3d.legend()

    # 3. Momentum Residual
    axes[0, 2].hist(
        result.momentum_residual.abs().numpy(),
        bins=30,
        color="crimson",
        alpha=0.7,
        edgecolor="black",
    )
    axes[0, 2].set_yscale("log")
    axes[0, 2].set_title("Momentum Balance Residual Norm")
    axes[0, 2].set_xlabel(r"$|R_{\mathrm{mom,free}}|$")
    axes[0, 2].set_ylabel("Count")
    axes[0, 2].grid(True, alpha=0.3)

    # 4. Constitutive Response
    axes[1, 0].plot(
        result.e11_gt, result.s11_gt, "k--", linewidth=2.0, label="Ground Truth"
    )
    axes[1, 0].plot(
        result.e11_pred,
        result.s11_pred,
        "r-o",
        linewidth=1.5,
        markersize=4,
        label="Prediction",
    )
    axes[1, 0].set_title("Constitutive Response ($S_{11}$ vs $E_{11}$)")
    axes[1, 0].set_xlabel(r"Green-Lagrange Strain $E_{11}$ [-]")
    axes[1, 0].set_ylabel(r"2nd Piola-Kirchhoff Stress $S_{11}$ [Pa]")
    axes[1, 0].legend()
    axes[1, 0].grid(True, linestyle="--", alpha=0.3)

    # 5. Mean Stress Trajectory
    t_plot = result.time.numpy()
    axes[1, 1].plot(
        t_plot, result.s11_gt, "k--", linewidth=1.8, label=r"Ground Truth $S_{11}$"
    )
    axes[1, 1].plot(
        t_plot, result.s11_pred, "r-", linewidth=1.8, label=r"Predicted $S_{11}$"
    )
    axes[1, 1].set_title("Mean Stress Trajectory")
    axes[1, 1].set_xlabel("Time $t$ [s]")
    axes[1, 1].set_ylabel("Stress $S_{11}$ [Pa]")
    axes[1, 1].legend()
    axes[1, 1].grid(True, linestyle="--", alpha=0.3)

    # 6. Relative L2 Error
    axes[1, 2].plot(
        t_plot,
        result.l2_err_traj,
        color="green",
        linewidth=1.8,
        label=r"Relative $L_2$ Error",
    )
    axes[1, 2].set_title("Displacement Error Trajectory")
    axes[1, 2].set_xlabel("Time $t$ [s]")
    axes[1, 2].set_ylabel("Relative $L_2$ Error")
    axes[1, 2].legend()
    axes[1, 2].grid(True, linestyle="--", alpha=0.3)

    plt.tight_layout()
    plot_path = output_dir / f"{model_file.stem}_{dataset_path.stem}_evaluation.png"
    plt.savefig(plot_path, dpi=300)
    plt.close(fig)
    print(f"Saved evaluation plot to {plot_path}")


if __name__ == "__main__":
    cfg = load_config("config.yaml")
    out_dir = Path(cfg["output_dir"])
    if cfg.get("bulk"):
        for model_file in out_dir.glob("*/*.pt"):
            if "checkpoints" not in model_file.parts:
                test(model_path=model_file, cfg=cfg)
    else:
        Tk().withdraw()
        selected = askopenfilename(
            initialdir=out_dir, filetypes=[("PyTorch Models", "*.pt")]
        )
        if selected:
            selected_path = Path(selected)
            test(model_path=selected_path, cfg=cfg)
            animate_deformation(model_path=selected_path, cfg=cfg)
