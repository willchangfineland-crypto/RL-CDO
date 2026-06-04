from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from predictor.deck_lstm.dataset import (  # noqa: E402
    DECK_INPUT_NAMES,
    DECK_TARGET_NAMES,
    RESIDUAL_INPUT_NAMES,
    RESIDUAL_TARGET_NAMES,
    build_dataset_from_manifest,
)
from predictor.deck_lstm.infer import DeckResidualPredictorBridge, create_dummy_checkpoint  # noqa: E402
from predictor.deck_lstm.model import DualHeadDirectLSTM  # noqa: E402


def np_to_torch(arr: np.ndarray):
    import torch

    return torch.from_numpy(arr)


def _make_rollout_csv(path: Path, n: int = 12) -> None:
    time = np.linspace(0.0, 0.55, n, dtype=np.float32)
    frame = pd.DataFrame(
        {
            "time_s": time,
            "heli_U_mps": np.linspace(1.0, 1.2, n),
            "heli_V_mps": np.linspace(0.1, 0.2, n),
            "heli_W_mps": np.linspace(-0.2, -0.1, n),
            "heli_X_m": np.linspace(-2.0, 0.0, n),
            "heli_Y_m": np.linspace(1.0, 0.0, n),
            "heli_Z_m": np.linspace(-8.0, -1.0, n),
            "target_U_mps": np.full(n, 1.1),
            "target_V_mps": np.full(n, 0.0),
            "target_W_mps": np.full(n, -0.15),
            "target_X_m": np.linspace(-2.1, -0.1, n),
            "target_Y_m": np.zeros(n),
            "target_Z_m": np.linspace(-8.2, -1.2, n),
            "theta_c_deg": np.zeros(n),
            "theta_s_deg": np.zeros(n),
            "theta_0_deg": np.zeros(n),
            "theta_T_deg": np.zeros(n),
        }
    )
    frame.to_csv(path, index=False)


def _make_metadata(path: Path, case_name: str, constrained: bool, split_seed: int) -> None:
    path.write_text(
        "\n".join(
            [
                f"LSTM-SHMPC Case {case_name} reproduction",
                "target_vx_ms = 2.48",
                "deck_motion_scale = 1.0",
                f"constrained = {str(constrained)}",
                "enable_ceti = false",
                "ceti_sigma_w_ms = 0.0",
                f"ceti_seed = {split_seed}",
                "terminal_errors:",
                "  X_m = 0.0",
                "  Y_m = 0.0",
                "  Z_m = 0.0",
            ]
        ),
        encoding="utf-8",
    )


def _make_manifest(tmp_path: Path) -> Path:
    entries = []
    for idx, (case_name, split) in enumerate((("A", "train"), ("C", "test"))):
        csv_path = tmp_path / f"case_{case_name.lower()}_timeseries.csv"
        meta_path = tmp_path / f"case_{case_name.lower()}_metadata.txt"
        _make_rollout_csv(csv_path)
        _make_metadata(meta_path, case_name, case_name != "A", idx)
        entries.append(
            {
                "scenario_id": f"scenario_{case_name}",
                "csv_path": str(csv_path),
                "metadata_path": str(meta_path),
                "split": split,
                "case_name": case_name,
                "approach_type": "straight" if case_name == "A" else "lateral",
                "controller_family": "baseline_shmpc",
                "target_vx_ms": 2.48,
                "deck_motion_scale": 1.0,
                "constrained": case_name != "A",
                "enable_ceti": False,
                "ceti_sigma_w_ms": 0.0,
                "seed": idx,
            }
        )
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps({"entries": entries}, indent=2), encoding="utf-8")
    return manifest_path


def test_dataset_shapes_and_split_isolation(tmp_path: Path) -> None:
    manifest_path = _make_manifest(tmp_path)
    train = build_dataset_from_manifest(manifest_path, history_steps=3, horizon_steps=2, split="train")
    test = build_dataset_from_manifest(manifest_path, history_steps=3, horizon_steps=2, split="test")
    assert train["deck_x"].shape[1:] == (3, len(DECK_INPUT_NAMES))
    assert train["residual_x"].shape[1:] == (3, len(RESIDUAL_INPUT_NAMES))
    assert train["deck_y"].shape[1:] == (2, len(DECK_TARGET_NAMES))
    assert train["residual_y"].shape[1:] == (2, len(RESIDUAL_TARGET_NAMES))
    assert set(train["scenario_ids"]) == {"scenario_A"}
    assert set(test["scenario_ids"]) == {"scenario_C"}


def test_model_forward_shape() -> None:
    model = DualHeadDirectLSTM(
        deck_input_dim=len(DECK_INPUT_NAMES),
        residual_input_dim=len(RESIDUAL_INPUT_NAMES),
        hidden_size=16,
        num_layers=2,
        dropout=0.1,
        horizon_steps=5,
        deck_dim=len(DECK_TARGET_NAMES),
        residual_dim=len(RESIDUAL_TARGET_NAMES),
    )
    deck_x = np.zeros((4, 6, len(DECK_INPUT_NAMES)), dtype=np.float32)
    residual_x = np.zeros((4, 6, len(RESIDUAL_INPUT_NAMES)), dtype=np.float32)
    deck_y, residual_y = model(np_to_torch(deck_x), np_to_torch(residual_x))
    assert tuple(deck_y.shape) == (4, 5, len(DECK_TARGET_NAMES))
    assert tuple(residual_y.shape) == (4, 5, len(RESIDUAL_TARGET_NAMES))


def test_dummy_checkpoint_roundtrip(tmp_path: Path) -> None:
    checkpoint = create_dummy_checkpoint(tmp_path / "dummy.pt")
    bridge = DeckResidualPredictorBridge(checkpoint)
    deck_features = np.zeros((bridge.history_steps, len(DECK_INPUT_NAMES)), dtype=np.float32)
    residual_features = np.zeros((bridge.history_steps, len(RESIDUAL_INPUT_NAMES)), dtype=np.float32)
    preview = bridge.predict(deck_features, residual_features, mc_samples=4)
    assert preview["deck_mean"].shape == (bridge.horizon_steps, len(DECK_TARGET_NAMES))
    assert preview["deck_std"].shape == (bridge.horizon_steps, len(DECK_TARGET_NAMES))
    assert preview["residual_mean"].shape == (bridge.horizon_steps, len(RESIDUAL_TARGET_NAMES))
    assert preview["residual_std"].shape == (bridge.horizon_steps, len(RESIDUAL_TARGET_NAMES))
