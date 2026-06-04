"""utils.py — shared infrastructure for the VF/VT eCBM pipeline.

This is the leaf-level utility layer imported by every other core module
(train.py, evaluate.py, analysis.py). It contains NO domain logic and NO
training/evaluation logic — only generic helpers:

  • Config        : load_config, resolve   (YAML → hyper-parameter namespace)
  • Paths         : canonical project directory layout
  • Reproducibility: seed_everything
  • Checkpoint I/O : load_weights, load_latest_checkpoint
  • Data loading   : load_vf_dataset, batch_embed
  • Model helper   : model_forward_logits

Keeping these dependency-free avoids the circular imports that arise when
training/evaluation/analysis need the same primitives.
"""
import copy
import glob
import os
import types
from dataclasses import dataclass

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, TensorDataset


# =============================================================================
# Configuration (formerly config_util.py)
# =============================================================================

# hyper-parameter keys that demo-mode is allowed to override
_DEMO_HPARAM_KEYS = (
    "indicator_epochs", "warning_epochs", "kfold_splits",
    "batch_train", "warning_batch_size", "num_workers",
)


def load_config(config_path: str) -> dict:
    """Load a YAML config and apply demo-mode overrides if demo.enabled is set."""
    with open(config_path) as config_file:
        config = yaml.safe_load(config_file)

    demo_settings = config.get("demo", {}) or {}
    if demo_settings.get("enabled", False):
        config = _apply_demo_overrides(config, demo_settings)
    return config


def resolve(config: dict):
    """Unpack a loaded config into (base_dir, model_list, seeds, hyperparams).

    hyperparams is a SimpleNamespace built from the ``hparams`` block, so any
    key added to config.yaml is accessible as ``hyperparams.<key>``.
    """
    base_dir = os.path.abspath(
        os.environ.get("VF_CBM_BASE_DIR", config.get("base_dir", "."))
    )
    model_list  = config["models"]
    seeds       = config.get("seeds", [7])
    hyperparams = types.SimpleNamespace(**config["hparams"])
    return base_dir, model_list, seeds, hyperparams


def _apply_demo_overrides(config: dict, demo_settings: dict) -> dict:
    """Return a copy of config with demo-mode overrides applied."""
    config = copy.deepcopy(config)

    for key in _DEMO_HPARAM_KEYS:
        if key in demo_settings:
            config["hparams"][key] = demo_settings[key]

    if demo_settings.get("models"):
        config["models"] = demo_settings["models"]
    if demo_settings.get("seeds"):
        config["seeds"] = demo_settings["seeds"]

    if "data_efficiency" in demo_settings:
        config.setdefault("figures", {})["data_efficiency"] = demo_settings["data_efficiency"]
    if demo_settings.get("max_plots") is not None:
        config.setdefault("figures", {}).setdefault("risk", {})["max_plots"] = demo_settings["max_plots"]

    print("=" * 60)
    print("[DEMO MODE] fast run — overrides applied")
    print("=" * 60)
    return config


# =============================================================================
# Project directory layout
# =============================================================================

@dataclass(frozen=True)
class Paths:
    base_dir:           str
    dataset_dir:        str
    ckpt_dir:           str
    indicator_ckpt_dir: str
    warning_ckpt_dir:   str
    e2e_ckpt_dir:       str
    ssl_pretrain_dir:   str
    log_dir:            str

    @staticmethod
    def from_base(base_dir: str) -> "Paths":
        ckpt_dir = os.path.join(base_dir, "checkpoints")
        return Paths(
            base_dir           = base_dir,
            dataset_dir        = os.path.join(base_dir, "processed_data"),
            ckpt_dir           = ckpt_dir,
            indicator_ckpt_dir = os.path.join(ckpt_dir, "indicator_model"),
            warning_ckpt_dir   = os.path.join(ckpt_dir, "warning"),
            e2e_ckpt_dir       = os.path.join(base_dir, "checkpoint_e2e"),
            ssl_pretrain_dir   = os.path.join(ckpt_dir, "pretrain_result"),
            log_dir            = os.path.join(base_dir, "logs"),
        )

    def ensure_dirs(self) -> None:
        for directory in (self.log_dir, self.e2e_ckpt_dir, self.dataset_dir):
            os.makedirs(directory, exist_ok=True)


# =============================================================================
# Reproducibility
# =============================================================================

def seed_everything(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


# =============================================================================
# Model + checkpoint helpers
# =============================================================================

def model_forward_logits(model, ecg_batch):
    """Forward pass returning class logits, handling both `.classify` and `__call__`."""
    return model.classify(ecg_batch) if hasattr(model, "classify") else model(ecg_batch)


def load_latest_checkpoint(pattern: str):
    """Return the most recently modified file matching `pattern`, or None."""
    matches = glob.glob(pattern)
    return max(matches, key=os.path.getmtime) if matches else None


def _extract_state_dict(checkpoint_obj):
    """Unwrap a checkpoint that may be either a raw state_dict or {'model': sd}."""
    if isinstance(checkpoint_obj, dict) and isinstance(checkpoint_obj.get("model"), dict):
        return checkpoint_obj["model"]
    return checkpoint_obj


def load_weights(model, checkpoint_path: str, device, strict: bool = False) -> bool:
    """Load weights into `model` from `checkpoint_path`. Returns True if loaded."""
    if not os.path.isfile(checkpoint_path):
        return False

    state_dict = _extract_state_dict(
        torch.load(checkpoint_path, map_location=device, weights_only=False)
    )

    if "class_centers" in state_dict and not hasattr(model, "class_centers"):
        model.register_buffer(
            "class_centers", torch.zeros_like(state_dict["class_centers"])
        )

    missing, unexpected = model.load_state_dict(state_dict, strict=strict)
    print(f"  [ckpt] {os.path.basename(checkpoint_path)}  "
          f"missing={len(missing)}  unexpected={len(unexpected)}")
    return True


# =============================================================================
# Data loading
# =============================================================================

def load_vf_dataset(paths: "Paths") -> dict:
    """Load the preprocessed VF dataset dict ({'trainData':..., 'testData':...})."""
    return np.load(
        os.path.join(paths.dataset_dir, "VF_all_data.npy"),
        allow_pickle=True,
    ).item()


@torch.no_grad()
def batch_embed(model, ecg_signals, batch_size, num_workers, device):
    """Run `model.getEmbedding` over `ecg_signals` (N, 5000) in batches → (N, D)."""
    model.eval()
    loader = DataLoader(
        TensorDataset(torch.from_numpy(ecg_signals).float()),
        batch_size  = batch_size,
        shuffle     = False,
        num_workers = num_workers,
        pin_memory  = torch.cuda.is_available(),
    )
    return np.concatenate(
        [model.getEmbedding(batch.to(device)).detach().cpu().numpy()
         for (batch,) in loader]
    )


# =============================================================================
# Model display styles (used by both evaluate.py tables and analysis.py figures)
# =============================================================================

@dataclass(frozen=True)
class ModelStyle:
    display: str
    color:   str
    lstyle:  str


MODEL_STYLES: dict = {
    # ── No-concept baselines (dashed) ─────────────────────────────────────────
    "resnet":          ModelStyle("ResNet (no concept)",    "#E05C2A", "--"),
    "vit":             ModelStyle("ViT (no concept)",       "#7C3AED", "--"),
    "ecgfounder_lstm": ModelStyle("ECGFounder-LSTM",        "#059669", "--"),
    # ── CBM / concept models (solid) ─────────────────────────────────────────
    "resnet_concept":  ModelStyle("ResNet-CBM",             "#E05C2A", "-"),
    "vit_concept":     ModelStyle("ViT-CBM",                "#7C3AED", "-"),
    "ecbm":            ModelStyle("eCBM",                   "#059669", "-"),
    # ── ECGFounder complexity ablation ───────────────────────────────────────
    "ecgfounder_linear": ModelStyle("ECGFounder-Linear",   "#0EA5E9", ":"),
    "ecbm_shallow":      ModelStyle("eCBM-Shallow",        "#D97706", "-."),
    # ── eCBM concept-predictor structure search ───────────────────────────
    "ecbm_lite":         ModelStyle("eCBM-Lite",           "#DB2777", "-."),
    "ecbm_residual":     ModelStyle("eCBM-Residual",       "#2563EB", "-."),
    "ecbm_skip":         ModelStyle("eCBM-Skip",           "#CA8A04", "-."),
    "ecbm_deep":         ModelStyle("eCBM-Deep",           "#7C3AED", "-."),
    "ecbm_wide":         ModelStyle("eCBM-Wide",           "#0F766E", "-."),
    "ecbm_gate":         ModelStyle("eCBM-Gate",           "#B45309", "-."),
    "ecbm_bn":           ModelStyle("eCBM-BN",             "#4338CA", "-."),
    "ecbm_noema":        ModelStyle("eCBM-NoEMA",          "#DC2626", "-."),
    "ecbm_dropout":      ModelStyle("eCBM-Dropout",        "#065F46", "-."),
    # Batch 3 — CBM literature
    "ecbm_attn":         ModelStyle("eCBM-Attn",           "#9333EA", "-."),
    "ecbm_sparse":       ModelStyle("eCBM-Sparse",         "#0369A1", "-."),
    "ecbm_orth":         ModelStyle("eCBM-Orth",           "#B91C1C", "-."),
}

# Backward-compatible dict accessors
MODEL_DISPLAY = {k: v.display for k, v in MODEL_STYLES.items()}
MODEL_PALETTE = {k: v.color   for k, v in MODEL_STYLES.items()}
MODEL_LSTYLE  = {k: v.lstyle  for k, v in MODEL_STYLES.items()}
