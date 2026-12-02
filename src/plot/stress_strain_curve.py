from pathlib import Path

import matplotlib.pyplot as plt
import torch

from ..loader import generate_inertial_dataset
from ..physics import Kinematics, Ogden
from ..utils import load_config


def stress_strain_curve(
    output_filename: str = "stress_strain_curve.png",
    cfg: dict | None = None,
) -> None:
    if cfg is None:
        cfg = load_config()
    device = torch.device(cfg["training"].get("device", "cpu"))
    dataset_path = Path(cfg["data"]["data_dir"]) / cfg["data"]["dataset_name"]
    output_dir = Path(cfg.get("output_dir", "./output"))
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = (
        generate_inertial_dataset(cfg, device=device)
        if not dataset_path.exists()
        else torch.load(dataset_path, map_location=device, weights_only=False)
    )

    t = dataset["time"]
    time_mask = t <= (t[-1].item() / 2.0)

    grad_u = dataset["grad_u"].to(device=device, dtype=torch.float32).detach().clone().requires_grad_(True)
    kin = Kinematics(grad_u)

    p_cfg = cfg["physics"]
    tissue = p_cfg["tissue"]
    ogden = Ogden(
        mus=torch.tensor([float(m) for m in p_cfg["mus"][tissue]], device=device, dtype=torch.float32),
        alphas=torch.tensor(p_cfg["alphas"][tissue], device=device, dtype=torch.float32),
        beta=float(p_cfg["beta"]),
        lam=float(p_cfg["lam"]),
        kin=kin,
    )
    S = ogden.get_S()

    E_avg = kin.E.mean(dim=1).detach().cpu()
    S_avg = S.mean(dim=1).detach().cpu()

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    components = [
        (0, 0, "$xx$ (Tension)", "11"),
        (1, 1, "$yy$ (Transverse)", "22"),
        (0, 1, "$xy$ (Shear)", "12"),
    ]

    for ax, (i, j, label_suffix, sub_idx) in zip(axes, components):
        ax.plot(E_avg[time_mask, i, j], S_avg[time_mask, i, j], color="navy", linewidth=2, label="Loading ($t < T/2$)")
        ax.set_title(f"PK2 Stress vs Green Strain ({label_suffix})", fontsize=11, fontweight="bold")
        ax.set_xlabel(f"Green-Lagrange Strain $E_{{{sub_idx}}}$", fontsize=10)
        ax.set_ylabel(f"2nd Piola-Kirchhoff Stress $S_{{{sub_idx}}}$ [Pa]", fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.axhline(0, color="black", linewidth=0.8, linestyle=":", alpha=0.7)
        ax.axvline(0, color="black", linewidth=0.8, linestyle=":", alpha=0.7)
        ax.legend()
        ax.margins(0.05)

    fig.tight_layout()
    save_target = output_dir / output_filename
    plt.savefig(save_target, dpi=300)
    plt.close(fig)
    print(f"Stress-strain curve saved to: {save_target}")


if __name__ == "__main__":
    stress_strain_curve()