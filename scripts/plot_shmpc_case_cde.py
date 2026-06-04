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
    default_input = root / "outputs" / "shmpc_case_cde_tuned_final"
    parser = argparse.ArgumentParser(description="Plot tuned SHMPC Case C/D/E surrogate figures.")
    parser.add_argument("--input-dir", type=Path, default=default_input)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def load_csv(path: Path) -> np.ndarray:
    return np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")


def save(fig: plt.Figure, output_dir: Path, stem: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f"{stem}.png", dpi=180, bbox_inches="tight")
    fig.savefig(output_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def finite_rows(data: np.ndarray) -> np.ndarray:
    if "solver_feasible" not in data.dtype.names:
        return data
    nonzero_state = np.abs(data["heli_U_mps"]) + np.abs(data["heli_X_m"]) + np.abs(data["heli_Z_m"])
    return data[(nonzero_state > 0.0) | (data["time_s"] == 0.0)]


def plot_positions(data: np.ndarray, label: str, output_dir: Path) -> None:
    t = data["time_s"]
    fig, axes = plt.subplots(3, 1, figsize=(8.5, 8.5), sharex=True)
    for ax, name in zip(axes, ("X", "Y", "Z")):
        ax.plot(t, data[f"heli_{name}_m"], label="Helicopter", linewidth=1.5)
        ax.plot(t, data[f"target_{name}_m"], label="Touchdown target", linestyle="--", linewidth=1.25)
        if name == "Z" and "deck_plane_upper_z_m" in data.dtype.names:
            ax.plot(t, data["deck_plane_upper_z_m"], label="Touchdown plane limit", linestyle=":", linewidth=1.2)
        ax.set_ylabel(f"{name} (m)")
        ax.grid(True, alpha=0.3)
    axes[0].legend(loc="best")
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle(f"SHMPC Case {label}: position tracking")
    fig.tight_layout()
    save(fig, output_dir, f"case_{label.lower()}_positions")


def plot_velocities(data: np.ndarray, label: str, output_dir: Path) -> None:
    t = data["time_s"]
    fig, axes = plt.subplots(3, 1, figsize=(8.5, 8.5), sharex=True)
    for ax, name in zip(axes, ("U", "V", "W")):
        ax.plot(t, data[f"heli_{name}_mps"], label="Helicopter", linewidth=1.5)
        ax.plot(t, data[f"target_{name}_mps"], label="Touchdown target", linestyle="--", linewidth=1.25)
        ax.set_ylabel(f"{name} (m/s)")
        ax.grid(True, alpha=0.3)
    axes[0].legend(loc="best")
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle(f"SHMPC Case {label}: body velocities")
    fig.tight_layout()
    save(fig, output_dir, f"case_{label.lower()}_velocities")


def plot_attitude(data: np.ndarray, label: str, output_dir: Path) -> None:
    t = data["time_s"]
    fig, axes = plt.subplots(3, 1, figsize=(8.5, 8.5), sharex=True)
    for ax, name in zip(axes, ("phi", "theta", "psi")):
        ax.plot(t, np.rad2deg(data[f"heli_{name}_rad"]), label="Helicopter", linewidth=1.5)
        ax.plot(t, np.rad2deg(data[f"target_{name}_rad"]), label="Touchdown target", linestyle="--", linewidth=1.25)
        ax.set_ylabel(f"{name} (deg)")
        ax.grid(True, alpha=0.3)
    axes[0].legend(loc="best")
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle(f"SHMPC Case {label}: Euler angles")
    fig.tight_layout()
    save(fig, output_dir, f"case_{label.lower()}_attitude")


def plot_controls(data: np.ndarray, label: str, output_dir: Path) -> None:
    t = data["time_s"]
    fig, axes = plt.subplots(4, 1, figsize=(8.5, 10.0), sharex=True)
    rows = [
        ("theta_0_deg", r"$\theta_0$"),
        ("theta_c_deg", r"$\theta_c$"),
        ("theta_s_deg", r"$\theta_s$"),
        ("theta_T_deg", r"$\theta_T$"),
    ]
    for ax, (col, text) in zip(axes, rows):
        ax.step(t, data[col], where="post", label=text, linewidth=1.4)
        lim = CONTROL_LIMITS_DEG[col]
        ax.axhline(lim, color="tab:red", linestyle="--", linewidth=0.9)
        ax.axhline(-lim, color="tab:red", linestyle="--", linewidth=0.9)
        ax.set_ylabel("deg")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best")
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle(f"SHMPC Case {label}: constrained controls")
    fig.tight_layout()
    save(fig, output_dir, f"case_{label.lower()}_controls")


def plot_constraints(data: np.ndarray, label: str, output_dir: Path) -> None:
    t = data["time_s"]
    margin = data["deck_plane_upper_z_m"] - data["heli_Z_m"]
    feasible = np.array([str(x).lower() == "true" for x in data["solver_feasible"]], dtype=float)

    fig, axes = plt.subplots(2, 1, figsize=(8.5, 6.0), sharex=True)
    axes[0].plot(t, margin, linewidth=1.5)
    axes[0].axhline(0.0, color="tab:red", linestyle="--", linewidth=1.0)
    axes[0].set_ylabel("deck margin (m)")
    axes[0].grid(True, alpha=0.3)

    axes[1].step(t, feasible, where="post", linewidth=1.4)
    axes[1].set_ylim(-0.1, 1.1)
    axes[1].set_ylabel("QP feasible")
    axes[1].set_xlabel("Time (s)")
    axes[1].grid(True, alpha=0.3)

    fig.suptitle(f"SHMPC Case {label}: constraints and solver feasibility")
    fig.tight_layout()
    save(fig, output_dir, f"case_{label.lower()}_constraints")


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir or args.input_dir / "figures"
    for label in ("C", "D", "E"):
        path = args.input_dir / f"case_{label.lower()}_timeseries.csv"
        if not path.exists():
            print(f"missing_csv={path}")
            continue
        data = finite_rows(load_csv(path))
        plot_positions(data, label, output_dir)
        plot_velocities(data, label, output_dir)
        plot_attitude(data, label, output_dir)
        plot_controls(data, label, output_dir)
        plot_constraints(data, label, output_dir)
        print(f"plotted_case={label} output_dir={output_dir}")


if __name__ == "__main__":
    main()
