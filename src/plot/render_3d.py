from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation
from matplotlib.animation import FFMpegWriter, PillowWriter
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


def compute_bounds(
    trajectories: list[np.ndarray], span_ref: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    all_pos = np.concatenate(trajectories, axis=0)
    b_min = all_pos.reshape(-1, 3).min(axis=0)
    b_max = all_pos.reshape(-1, 3).max(axis=0)
    margin = np.maximum((b_max - b_min) * 0.1, float(span_ref.max()) * 0.02)
    return b_min - margin, b_max + margin


def draw_deformed_mesh(
    ax,
    pos: np.ndarray,
    mag: np.ndarray,
    boundary_faces: np.ndarray,
    color_norm: plt.Normalize, #type: ignore
    right_nodes: np.ndarray,
    traction: np.ndarray,
    max_span: float,
    bounds: tuple[np.ndarray, np.ndarray],
    box_aspect: np.ndarray,
    title: str,
    show_legend_note: bool = False,
) -> None:
    ax.clear()
    face_mag = mag[boundary_faces].mean(axis=1)
    surface = Poly3DCollection(
        pos[boundary_faces],
        facecolors=plt.cm.viridis(color_norm(face_mag)),
        edgecolors=(0.1, 0.1, 0.1, 0.35),
        linewidths=0.25,
    )
    ax.add_collection3d(surface)

    t_norm = np.linalg.norm(traction, axis=-1)
    max_t = float(t_norm.max()) if t_norm.size else 0.0
    active = t_norm > max(max_t * 1e-6, 1e-8)
    if np.any(active):
        arrows = traction[active] * (0.18 * max_span / max_t)
        origins = pos[right_nodes[active]]
        ax.quiver(
            origins[:, 0], origins[:, 1], origins[:, 2],
            arrows[:, 0], arrows[:, 1], arrows[:, 2],
            color="red", arrow_length_ratio=0.2,
        )
        if show_legend_note:
            ax.text2D(0.02, 0.96, "Red arrows: applied traction", transform=ax.transAxes)

    b_min, b_max = bounds
    ax.set_title(title)
    ax.set_xlim(b_min[0], b_max[0])
    ax.set_ylim(b_min[1], b_max[1])
    ax.set_zlim(b_min[2], b_max[2])
    ax.set_box_aspect(box_aspect)
    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.set_zlabel("Z [m]")
    ax.view_init(elev=25, azim=-55)
    ax.grid(True, linestyle="--", alpha=0.3)


def export_animation(
    fig: plt.Figure, #type: ignore
    update_fn,
    num_frames: int,
    save_path: Path,
    fps: int = 20,
) -> Path:
    anim = animation.FuncAnimation(
        fig, update_fn, frames=num_frames, interval=1000 // fps, blit=False
    )
    if FFMpegWriter.isAvailable():
        writer = FFMpegWriter(fps=fps)
        target = save_path.with_suffix(".mp4")
    else:
        print("FFmpeg not found. Falling back to PillowWriter (.gif)...")
        writer = PillowWriter(fps=fps)
        target = save_path.with_suffix(".gif")

    anim.save(target, writer=writer)
    plt.close(fig)
    print(f"Animation saved to: {target}")
    return target