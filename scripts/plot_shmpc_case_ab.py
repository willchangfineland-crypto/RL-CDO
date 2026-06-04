from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


CONTROL_LIMITS_DEG = {
    "theta_c_deg": 10.3,
    "theta_s_deg": 10.3,
    "theta_0_deg": 20.1,
    "theta_T_deg": 28.6,
}


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    default_input = root / "outputs" / "shmpc_case_ab"
    parser = argparse.ArgumentParser(description="Plot SHMPC Case A/B reproduction figures.")
    parser.add_argument("--input-dir", type=Path, default=default_input)
    parser.add_argument("--output-dir", type=Path, default=default_input / "figures")
    return parser.parse_args()


def load_case_csv(path: Path) -> np.ndarray:
    return np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")


def save_figure(fig: plt.Figure, stem: str, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f"{stem}.png", dpi=180, bbox_inches="tight")
    fig.savefig(output_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_cartesian(data: np.ndarray, case_label: str, fig_no: int, output_dir: Path) -> None:
    t = data["time_s"]
    fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True)
    rows = [
        ("X", "m"),
        ("Y", "m"),
        ("Z", "m"),
    ]
    for ax, (name, unit) in zip(axes, rows):
        ax.plot(t, data[f"heli_{name}_m"], label="Helicopter", linewidth=1.6)
        ax.plot(t, data[f"target_{name}_m"], label="Landing target", linestyle="--", linewidth=1.4)
        if name == "Z" and "deck_plane_upper_z_m" in data.dtype.names and case_label == "B":
            ax.plot(t, data["deck_plane_upper_z_m"], label="Touchdown plane", linestyle=":", linewidth=1.2)
        ax.set_ylabel(f"{name} ({unit})")
        ax.grid(True, alpha=0.3)
    axes[0].legend(loc="best")
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle(f"Fig. {fig_no} Case {case_label}: Cartesian coordinates")
    fig.tight_layout()
    save_figure(fig, f"fig{fig_no:02d}_case_{case_label.lower()}_cartesian", output_dir)


def plot_controls(data: np.ndarray, case_label: str, fig_no: int, output_dir: Path) -> None:
    t = data["time_s"]
    fig, axes = plt.subplots(4, 1, figsize=(8, 10), sharex=True)
    order = [
        ("theta_0_deg", r"$\theta_0$"),
        ("theta_c_deg", r"$\theta_c$"),
        ("theta_s_deg", r"$\theta_s$"),
        ("theta_T_deg", r"$\theta_T$"),
    ]
    for ax, (col, label) in zip(axes, order):
        ax.step(t, data[col], where="post", linewidth=1.5, label=label)
        limit = CONTROL_LIMITS_DEG[col]
        ax.axhline(limit, color="tab:red", linestyle="--", linewidth=1.0)
        ax.axhline(-limit, color="tab:red", linestyle="--", linewidth=1.0)
        ax.set_ylabel("deg")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best")
    axes[-1].set_xlabel("Time (s)")
    suffix = "with constraints" if case_label == "B" else "without constraints"
    fig.suptitle(f"Fig. {fig_no} Case {case_label}: controls {suffix}")
    fig.tight_layout()
    save_figure(fig, f"fig{fig_no:02d}_case_{case_label.lower()}_controls", output_dir)


def plot_linear_velocities(data: np.ndarray, case_label: str, fig_no: int, output_dir: Path) -> None:
    t = data["time_s"]
    fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True)
    for ax, name in zip(axes, ("U", "V", "W")):
        ax.plot(t, data[f"heli_{name}_mps"], linewidth=1.6, label="Helicopter")
        ax.plot(t, data[f"target_{name}_mps"], linestyle="--", linewidth=1.4, label="Landing target")
        ax.set_ylabel(f"{name} (m/s)")
        ax.grid(True, alpha=0.3)
    axes[0].legend(loc="best")
    axes[-1].set_xlabel("Time (s)")
    suffix = "with constraints" if case_label == "B" else "without constraints"
    fig.suptitle(f"Fig. {fig_no} Case {case_label}: velocities {suffix}")
    fig.tight_layout()
    save_figure(fig, f"fig{fig_no:02d}_case_{case_label.lower()}_velocities", output_dir)


def plot_angular_rates(data: np.ndarray, case_label: str, fig_no: int, output_dir: Path) -> None:
    t = data["time_s"]
    fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True)
    for ax, name in zip(axes, ("P", "Q", "R")):
        ax.plot(t, np.rad2deg(data[f"heli_{name}_radps"]), linewidth=1.6, label="Helicopter")
        ax.plot(t, np.rad2deg(data[f"target_{name}_radps"]), linestyle="--", linewidth=1.4, label="Landing target")
        ax.set_ylabel(f"{name} (deg/s)")
        ax.grid(True, alpha=0.3)
    axes[0].legend(loc="best")
    axes[-1].set_xlabel("Time (s)")
    suffix = "with constraints" if case_label == "B" else "without constraints"
    fig.suptitle(f"Fig. {fig_no} Case {case_label}: angular velocities {suffix}")
    fig.tight_layout()
    save_figure(fig, f"fig{fig_no:02d}_case_{case_label.lower()}_angular_rates", output_dir)


def plot_euler_angles(data: np.ndarray, case_label: str, fig_no: int, output_dir: Path) -> None:
    t = data["time_s"]
    fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True)
    for ax, name in zip(axes, ("phi", "theta", "psi")):
        ax.plot(t, np.rad2deg(data[f"heli_{name}_rad"]), linewidth=1.6, label="Helicopter")
        ax.plot(t, np.rad2deg(data[f"target_{name}_rad"]), linestyle="--", linewidth=1.4, label="Landing target")
        ax.set_ylabel(f"{name} (deg)")
        ax.grid(True, alpha=0.3)
    axes[0].legend(loc="best")
    axes[-1].set_xlabel("Time (s)")
    suffix = "with constraints" if case_label == "B" else "without constraints"
    fig.suptitle(f"Fig. {fig_no} Case {case_label}: Euler angles {suffix}")
    fig.tight_layout()
    save_figure(fig, f"fig{fig_no:02d}_case_{case_label.lower()}_euler", output_dir)


def plot_rotor_modal(data: np.ndarray, case_label: str, fig_no: int, output_dir: Path, prefix: str, title: str) -> None:
    t = data["time_s"]
    fig, axes = plt.subplots(4, 1, figsize=(8, 10), sharex=True)
    symbol = {"beta": r"\beta", "zeta": r"\zeta"}[prefix]
    labels = [
        (f"{prefix}0_deg", rf"${symbol}_0$"),
        (f"{prefix}c_deg", rf"${symbol}_c$"),
        (f"{prefix}s_deg", rf"${symbol}_s$"),
        (f"{prefix}d_deg", rf"${symbol}_d$"),
    ]
    for ax, (col, label) in zip(axes, labels):
        ax.plot(t, data[col], linewidth=1.4, label=label)
        ax.set_ylabel("deg")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best")
    axes[-1].set_xlabel("Time (s)")
    suffix = "with constraints" if case_label == "B" else "without constraints"
    fig.suptitle(f"Fig. {fig_no} Case {case_label}: {title} {suffix}")
    fig.tight_layout()
    save_figure(fig, f"fig{fig_no:02d}_case_{case_label.lower()}_{prefix}_modal", output_dir)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    case_specs = [
        ("A", 3, args.input_dir / "case_a_timeseries.csv"),
        ("B", 10, args.input_dir / "case_b_timeseries.csv"),
    ]
    for case_label, start_fig, path in case_specs:
        if not path.exists():
            print(f"missing_csv={path}")
            continue
        data = load_case_csv(path)
        plot_cartesian(data, case_label, start_fig, args.output_dir)
        plot_controls(data, case_label, start_fig + 1, args.output_dir)
        plot_linear_velocities(data, case_label, start_fig + 2, args.output_dir)
        plot_angular_rates(data, case_label, start_fig + 3, args.output_dir)
        plot_euler_angles(data, case_label, start_fig + 4, args.output_dir)
        plot_rotor_modal(data, case_label, start_fig + 5, args.output_dir, "beta", "blade tip flapping angles")
        plot_rotor_modal(data, case_label, start_fig + 6, args.output_dir, "zeta", "blade lagging angles")
        print(f"plotted_case={case_label} output_dir={args.output_dir}")


if __name__ == "__main__":
    main()
