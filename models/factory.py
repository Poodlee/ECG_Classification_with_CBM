"""models/factory.py — model construction for the VF/VT eCBM pipeline.

Two factories:
  • build_backbone / get_model_for_indicator — bare feature extractors
    (ResNet-1D, ViT, ECGFounder) used by the 2-stage indicator pipeline.
  • build_e2e_model — assembles a full E2EWarningCBM (backbone + concept head)
    for any model name in E2E_REGISTRY.

E2E_REGISTRY maps a model name → (backbone_key, head_key). The concept→class
classifier is FIXED to Linear(num_concepts → 3) across every eCBM variant, so
the only thing that changes between variants is the concept *predictor* — this
keeps the structure-search comparison fair.
"""
import os

import torch

from concepts import NUM_CONCEPTS
from utils import load_latest_checkpoint, load_weights
from models.backbones import indicator_cls_model, indicator_cls_model_fm
from models.resnet import ResNet1D
from models.cbm_heads import (
    E2EWarningCBM,
    NoConceptMLPHead, NoConceptLSTMHead, NoConceptLinearHead,
    ShallowConceptCBM, LiteConceptCBM, ResidualConceptCBM, SkipConceptCBM,
    DeepConceptCBM, WideConceptCBM, GateConceptCBM, BNConceptCBM,
    NoEMAConceptCBM, DropoutConceptCBM,
    AttentionConceptCBM, SparseConceptCBM, OrthogonalConceptCBM,
)


# =============================================================================
# Bare backbones (2-stage indicator pipeline)
# =============================================================================

def build_backbone(model_name, num_classes, device):
    """Build an untrained feature-extractor backbone for `model_name`."""
    name = model_name.lower()

    if name in ("ecgfounder", "ecgfounder_random", "ecbm", "ecgfounder_finetune"):
        return indicator_cls_model_fm(num_classes=num_classes).to(device)
    if name in ("trs", "vit", "vit_concept"):
        return indicator_cls_model(num_classes=num_classes).to(device)
    if name in ("resnet", "resnet_concept"):
        return ResNet1D(n_classes=num_classes).to(device)

    raise ValueError(f"Unknown backbone: {model_name}")


def get_model_for_indicator(model_name, num_classes, paths, device):
    """Build a backbone and load its SSL-pretrained weights if available."""
    model = build_backbone(model_name, num_classes, device)
    name  = model_name.lower()

    if name == "trs":
        checkpoint = load_latest_checkpoint(
            os.path.join(paths.ssl_pretrain_dir, "mask_*.pth")
        )
        if checkpoint:
            load_weights(model, checkpoint, device, strict=False)

    elif "ecgfounder" in name:
        checkpoint = load_latest_checkpoint(
            os.path.join(paths.ssl_pretrain_dir, "ecgfounder_*.pth")
        )
        if checkpoint:
            load_weights(model, checkpoint, device, strict=False)

        if name == "ecbm" and hasattr(model, "encoder"):
            for param in model.encoder.parameters():
                param.requires_grad = False
            model.encoder.eval()

    return model


# =============================================================================
# End-to-end (backbone + concept head) factory
# =============================================================================

# model name → (backbone_key, head_key)
#
# Each backbone has a concept-free (-) and concept-bearing (+) counterpart:
#   resnet / resnet_concept     ResNet-1D       (- / +)
#   vit / vit_concept           ViT+LSTM        (- / +)
#   ecgfounder_lstm / ecbm      ECGFounder      (- / +)
# Plus ECGFounder complexity + concept-predictor structure-search variants.
E2E_REGISTRY = {
    "resnet":            ("resnet", "noconcept_mlp"),
    "vit":               ("vit",    "noconcept_mlp"),
    "ecgfounder_lstm":   ("ecbm",   "noconcept_lstm"),
    "resnet_concept":    ("resnet", "cbm"),
    "vit_concept":       ("vit",    "cbm"),
    "ecbm":              ("ecbm",   "cbm"),
    # complexity ablation
    "ecgfounder_linear": ("ecbm",   "noconcept_linear"),
    "ecbm_shallow":      ("ecbm",   "cbm_shallow"),
    # structure search — connection topology
    "ecbm_lite":         ("ecbm",   "cbm_lite"),
    "ecbm_residual":     ("ecbm",   "cbm_residual"),
    "ecbm_skip":         ("ecbm",   "cbm_skip"),
    # structure search — depth / width / norm / temporal
    "ecbm_deep":         ("ecbm",   "cbm_deep"),
    "ecbm_wide":         ("ecbm",   "cbm_wide"),
    "ecbm_gate":         ("ecbm",   "cbm_gate"),
    "ecbm_bn":           ("ecbm",   "cbm_bn"),
    "ecbm_noema":        ("ecbm",   "cbm_noema"),
    "ecbm_dropout":      ("ecbm",   "cbm_dropout"),
    # structure search — CBM literature
    "ecbm_attn":         ("ecbm",   "cbm_attn"),
    "ecbm_sparse":       ("ecbm",   "cbm_sparse"),
    "ecbm_orth":         ("ecbm",   "cbm_orth"),
}

# head_key → concept-head class. "cbm" (None) uses the default WarningCBM
# built inside E2EWarningCBM. The no-concept heads return concept_logits=None.
_HEAD_CLASSES = {
    "noconcept_mlp":    NoConceptMLPHead,
    "noconcept_lstm":   NoConceptLSTMHead,
    "noconcept_linear": NoConceptLinearHead,
    "cbm_shallow":      ShallowConceptCBM,
    "cbm_lite":         LiteConceptCBM,
    "cbm_residual":     ResidualConceptCBM,
    "cbm_skip":         SkipConceptCBM,
    "cbm_deep":         DeepConceptCBM,
    "cbm_wide":         WideConceptCBM,
    "cbm_gate":         GateConceptCBM,
    "cbm_bn":           BNConceptCBM,
    "cbm_noema":        NoEMAConceptCBM,
    "cbm_dropout":      DropoutConceptCBM,
    "cbm_attn":         AttentionConceptCBM,
    "cbm_sparse":       SparseConceptCBM,
    "cbm_orth":         OrthogonalConceptCBM,
}

# head_key → does the head take num_classes (no-concept) or num_concepts (CBM)?
_NOCONCEPT_HEADS = {"noconcept_mlp", "noconcept_lstm", "noconcept_linear"}


def build_e2e_model(model_name, num_classes, device):
    """Build a full E2EWarningCBM for any model in E2E_REGISTRY.

    Returns (model, status_dim).
    """
    name = model_name.lower()
    if name not in E2E_REGISTRY:
        raise ValueError(
            f"Unknown E2E model: {model_name!r}. Registered: {list(E2E_REGISTRY)}"
        )

    backbone_key, head_key = E2E_REGISTRY[name]
    backbone   = build_backbone(backbone_key, num_classes, device)
    status_dim = backbone.getEmbedding(
        torch.zeros(1, 5000, device=device)
    ).shape[-1]

    if head_key == "cbm":
        head = None                                   # default WarningCBM
    elif head_key in _NOCONCEPT_HEADS:
        head = _HEAD_CLASSES[head_key](status_dim, num_classes).to(device)
    else:                                             # concept-bottleneck variant
        head = _HEAD_CLASSES[head_key](status_dim, NUM_CONCEPTS).to(device)

    return E2EWarningCBM(backbone, status_dim, head=head).to(device), status_dim
