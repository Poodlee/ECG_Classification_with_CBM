"""
models/cbm_heads.py — concept-bottleneck heads + alternative warning heads.

These heads plug into E2EWarningCBM in place of the default per-class-EMA
WarningCBM, so they share the backbone + training/eval/rollout machinery.

Every head consumes an embedding sequence (B, T, D) and returns:
    (logits (B, 3), concept_logits (B, T, C) | None)

Heads
-----
  NoConceptMLPHead  — direct MLP classifier (NO concept bottleneck).
                      Mean-pool over the window-sequence -> LayerNorm -> Linear.
                      Used for resnet / vit no-concept baselines.
                      has_concepts = False.

  NoConceptLSTMHead — LSTM temporal classifier (NO concept bottleneck).
                      LSTM over the window-sequence -> last step -> Linear.
                      Used for ecgfounder_lstm baseline.
                      has_concepts = False.

  NoConceptLinearHead — single Linear(D -> 3) after mean-pool. The simplest
                      possible head; used by ecgfounder_linear to test whether
                      the concept bottleneck causes information loss vs. directly
                      decoding the foundation embedding. has_concepts = False.

  ShallowConceptCBM — same as WarningCBM but concept_head is a single
                      Linear(D -> C) (no 128-d hidden / LayerNorm / GELU).
                      Used by ecbm_shallow to test concept-extractor capacity.
                      has_concepts = True.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from concepts import NUM_CONCEPTS


class NoConceptMLPHead(nn.Module):
    """Direct MLP classifier: mean-pool over T → LayerNorm → Linear.

    Used as the no-concept baseline for ResNet and ViT backbones.
    has_concepts = False → concept figures are skipped automatically.
    """

    has_concepts = False

    def __init__(self, status_dim: int, num_classes: int = 3):
        super().__init__()
        self.head = nn.Sequential(
            nn.LayerNorm(status_dim),
            nn.Dropout(0.1),
            nn.Linear(status_dim, num_classes),
        )

    def forward(self, status_seq):           # (B, T, D)
        logit = self.head(status_seq.mean(dim=1))   # mean-pool → (B, 3)
        return logit, None                   # no concept logits


class NoConceptLSTMHead(nn.Module):
    """Temporal black-box head: LSTM over window-sequence, no concept layer."""

    has_concepts = False

    def __init__(self, status_dim: int, num_classes: int = 3, hidden: int = 128):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=status_dim, hidden_size=hidden,
            batch_first=True, bidirectional=False,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Dropout(0.1),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, status_seq):           # (B, T, D)
        out, _ = self.lstm(status_seq)        # (B, T, H)
        logit  = self.head(out[:, -1, :])     # last step -> (B, 3)
        return logit, None                    # no concept logits


class NoConceptLinearHead(nn.Module):
    """Simplest head: mean-pool → single Linear(D → 3). No concept bottleneck."""

    has_concepts = False

    def __init__(self, status_dim: int, num_classes: int = 3):
        super().__init__()
        self.classifier = nn.Linear(status_dim, num_classes)

    def forward(self, status_seq):           # (B, T, D)
        logit = self.classifier(status_seq.mean(dim=1))   # (B, 3)
        return logit, None


class ShallowConceptCBM(nn.Module):
    """CBM with a *single-Linear* concept extractor (no hidden layer).

    Mirrors WarningCBM's interface (concept_head, classifier, tau, EMA,
    intervention/completeness paths) so all downstream analysis code works
    unchanged — only concept_head capacity differs.
    """

    has_concepts = True

    def __init__(self, status_dim: int, num_concepts: int = NUM_CONCEPTS):
        super().__init__()
        self.num_concepts = num_concepts
        self.concept_head = nn.Linear(status_dim, num_concepts)   # shallow!
        self.classifier   = nn.Linear(num_concepts, 3)
        self._log_tau     = nn.Parameter(torch.zeros(1))
        self._log_alpha   = nn.Parameter(torch.zeros(3))

    @property
    def tau(self):
        return F.softplus(self._log_tau) + 0.5

    @property
    def alpha(self):
        return torch.sigmoid(self._log_alpha)

    def _run_ema(self, logits_seq):
        a = self.alpha
        r = logits_seq[:, 0, :]
        for t in range(1, logits_seq.size(1)):
            r = a * r + (1.0 - a) * logits_seq[:, t, :]
        return r

    def _concepts_to_out(self, cp):
        return self._run_ema(self.classifier(cp))

    def forward(self, status_seq):
        clo = self.concept_head(status_seq)
        cp  = torch.sigmoid(clo / self.tau)
        return self._concepts_to_out(cp), clo

    def forward_with_intervention(self, status_seq, concept_indices, gt_cp):
        cp = torch.sigmoid(self.concept_head(status_seq) / self.tau).clone()
        for ci in concept_indices:
            cp[:, :, ci] = gt_cp[:, :, ci]
        return self._concepts_to_out(cp)

    def forward_from_concepts(self, cp):
        return self._concepts_to_out(cp.clamp(0.0, 1.0))


class ConfigurableCBM(nn.Module):
    """eCBM whose bottleneck/classifier capacity is fully parametrised.

    Shares WarningCBM's interface (concept_head, classifier, tau, per-class
    EMA, intervention/completeness paths) so downstream analysis is unchanged.
    Used by sweep_ecbm.py to isolate *where* capacity matters.

    Parameters
    ----------
    concept_hidden : int
        Hidden width of the concept extractor. 0 → single Linear(D→C) (shallow).
    concept_dropout : float
        Dropout inside the concept extractor — a proxy for *bottleneck
        strength* (higher → tighter information bottleneck).
    head : {"linear", "mlp1", "shallow_mlp"}
        Concept→class predictor capacity.
          linear      : Linear(C→3)            — the fair, comparable default.
          mlp1        : Linear(C→H)→GELU→(H→3)  — 1 hidden layer (ABLATION ONLY:
                        breaks cross-model capacity parity).
          shallow_mlp : Linear(C→C)→GELU→(C→3) — width-preserving shallow MLP.
    head_hidden : int
        Hidden width for the "mlp1" head.
    tau_init : float
        Initial concept temperature τ (≥0.5). Larger spreads concept
        activations away from sigmoid saturation → better AUROC/AUPRC ranking.
    """

    has_concepts = True

    def __init__(
        self,
        status_dim: int,
        num_concepts: int = NUM_CONCEPTS,
        concept_hidden: int = 128,
        concept_dropout: float = 0.1,
        head: str = "linear",
        head_hidden: int = 64,
        tau_init: float = 1.0,
    ):
        super().__init__()
        self.num_concepts = num_concepts
        self.cfg = dict(
            concept_hidden=concept_hidden, concept_dropout=concept_dropout,
            head=head, head_hidden=head_hidden, tau_init=tau_init,
        )

        # -- concept extractor (backbone → concept scores) ------------------
        if concept_hidden and concept_hidden > 0:
            self.concept_head = nn.Sequential(
                nn.Linear(status_dim, concept_hidden),
                nn.LayerNorm(concept_hidden),
                nn.GELU(),
                nn.Dropout(concept_dropout),
                nn.Linear(concept_hidden, num_concepts),
            )
        else:
            self.concept_head = nn.Linear(status_dim, num_concepts)

        # -- concept → class predictor --------------------------------------
        if head == "linear":
            self.classifier = nn.Linear(num_concepts, 3)
        elif head == "mlp1":
            self.classifier = nn.Sequential(
                nn.Linear(num_concepts, head_hidden),
                nn.GELU(),
                nn.Linear(head_hidden, 3),
            )
        elif head == "shallow_mlp":
            self.classifier = nn.Sequential(
                nn.Linear(num_concepts, num_concepts),
                nn.GELU(),
                nn.Linear(num_concepts, 3),
            )
        else:
            raise ValueError(f"unknown head: {head}")

        # -- learnable τ initialised so softplus(_log_tau)+0.5 == tau_init --
        import math
        tau_init = max(float(tau_init), 0.5 + 1e-3)
        inv = tau_init - 0.5
        self._log_tau   = nn.Parameter(torch.tensor([math.log(math.expm1(inv))]))
        self._log_alpha = nn.Parameter(torch.zeros(3))

    @property
    def tau(self):
        return F.softplus(self._log_tau) + 0.5

    @property
    def alpha(self):
        return torch.sigmoid(self._log_alpha)

    def _run_ema(self, logits_seq):
        a = self.alpha
        r = logits_seq[:, 0, :]
        for t in range(1, logits_seq.size(1)):
            r = a * r + (1.0 - a) * logits_seq[:, t, :]
        return r

    def _concepts_to_out(self, cp):
        return self._run_ema(self.classifier(cp))

    def forward(self, status_seq):
        clo = self.concept_head(status_seq)
        cp  = torch.sigmoid(clo / self.tau)
        return self._concepts_to_out(cp), clo

    def forward_with_intervention(self, status_seq, concept_indices, gt_cp):
        cp = torch.sigmoid(self.concept_head(status_seq) / self.tau).clone()
        for ci in concept_indices:
            cp[:, :, ci] = gt_cp[:, :, ci]
        return self._concepts_to_out(cp)

    def forward_from_concepts(self, cp):
        return self._concepts_to_out(cp.clamp(0.0, 1.0))




# ===========================================================================
# eCBM structural variants for the architecture-search stage.
#
# CRITICAL FAIRNESS CONSTRAINT: every variant keeps the SAME concept→class
# predictor — a single Linear(num_concepts → 3). Only the concept *predictor*
# (embedding → concept logits) differs. This isolates "does a better concept
# representation help?" from "does a bigger classifier help?".
#
# All variants reuse one base (_EMAConceptCBM) for the per-class EMA, learnable
# temperature τ, and the intervention / completeness inference paths, so every
# downstream analysis (importance, intervention, completeness, concept
# accuracy) works unchanged.
# ===========================================================================

class _EMAConceptCBM(nn.Module):
    """Shared machinery for concept-bottleneck heads.

    Subclasses must build ``self.concept_head`` (or override ``_concept_logits``)
    and call ``super().__init__(num_concepts)``. The concept→class predictor is
    fixed to ``Linear(num_concepts, 3)`` for fair cross-variant comparison.
    """
    has_concepts = True

    def __init__(self, num_concepts: int = NUM_CONCEPTS):
        super().__init__()
        self.num_concepts = num_concepts
        self.classifier   = nn.Linear(num_concepts, 3)     # FIXED across variants
        self._log_tau     = nn.Parameter(torch.zeros(1))
        self._log_alpha   = nn.Parameter(torch.zeros(3))

    @property
    def tau(self):
        return F.softplus(self._log_tau) + 0.5

    @property
    def alpha(self):
        return torch.sigmoid(self._log_alpha)

    # subclasses override this if concept_head is not a simple callable
    def _concept_logits(self, status_seq):
        return self.concept_head(status_seq)               # (B, T, C)

    def _run_ema(self, logits_seq):
        a = self.alpha
        r = logits_seq[:, 0, :]
        for t in range(1, logits_seq.size(1)):
            r = a * r + (1.0 - a) * logits_seq[:, t, :]
        return r

    def _concepts_to_out(self, cp):
        return self._run_ema(self.classifier(cp))

    def forward(self, status_seq):
        clo = self._concept_logits(status_seq)
        cp  = torch.sigmoid(clo / self.tau)
        return self._concepts_to_out(cp), clo

    def forward_with_intervention(self, status_seq, concept_indices, gt_cp):
        cp = torch.sigmoid(self._concept_logits(status_seq) / self.tau).clone()
        for ci in concept_indices:
            cp[:, :, ci] = gt_cp[:, :, ci]
        return self._concepts_to_out(cp)

    def forward_from_concepts(self, cp):
        return self._concepts_to_out(cp.clamp(0.0, 1.0))


class LiteConceptCBM(_EMAConceptCBM):
    """eCBM_Lite — minimal concept predictor: Linear(D→32)→GELU→Linear(32→C).

    Far fewer parameters than the default MLP(D→128→C); tests whether a tiny
    concept extractor on a foundation embedding is already enough.
    """
    def __init__(self, status_dim, num_concepts: int = NUM_CONCEPTS, hidden: int = 32):
        super().__init__(num_concepts)
        self.concept_head = nn.Sequential(
            nn.Linear(status_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, num_concepts),
        )


class ResidualConceptCBM(_EMAConceptCBM):
    """eCBM_Residual — concept predictor with an in-hidden residual block.

        h   = Linear(D→H)
        h   = h + MLP_block(h)         # residual refinement in concept-feature space
        clo = Linear(H→C)

    The residual lets the concept features be a *refinement* of a linear
    projection of the embedding rather than a from-scratch transform — easier
    to optimise on a small dataset.
    """
    def __init__(self, status_dim, num_concepts: int = NUM_CONCEPTS, hidden: int = 128):
        super().__init__(num_concepts)
        self.proj  = nn.Linear(status_dim, hidden)
        self.block = nn.Sequential(
            nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        self.to_concept = nn.Linear(hidden, num_concepts)

    def _concept_logits(self, status_seq):
        h = self.proj(status_seq)
        h = h + self.block(h)
        return self.to_concept(h)


class SkipConceptCBM(_EMAConceptCBM):
    """eCBM_Skip — deep concept path PLUS a direct linear skip from the
    embedding to the concept logits:

        clo = MLP(D→H→C)  +  Linear(D→C)

    The skip guarantees a direct linear route from the (already strong)
    foundation embedding to every concept, so the deep path only has to learn
    the residual correction. Mitigates concept under-fitting seen with a pure
    deep head on limited data.
    """
    def __init__(self, status_dim, num_concepts: int = NUM_CONCEPTS, hidden: int = 128):
        super().__init__(num_concepts)
        self.deep = nn.Sequential(
            nn.Linear(status_dim, hidden),
            nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(hidden, num_concepts),
        )
        self.skip = nn.Linear(status_dim, num_concepts)

    def _concept_logits(self, status_seq):
        return self.deep(status_seq) + self.skip(status_seq)


# ===========================================================================
# Additional eCBM concept-predictor variants (structure search batch 2).
#
# Hypothesis each variant tests:
#   ecbm_deep    — does a 2-layer concept extractor beat 1-layer?
#   ecbm_wide    — is width (256 hidden) more useful than depth?
#   ecbm_gate    — can per-concept gating (linear vs nonlinear) help?
#   ecbm_bn      — BN vs LN in the concept head
#   ecbm_noema   — ablation: does temporal EMA actually help?
#   ecbm_dropout — stronger bottleneck via heavy dropout (0.4)
# ===========================================================================

class DeepConceptCBM(_EMAConceptCBM):
    """eCBM_Deep — two hidden layers: D→256→128→C.
    Tests whether extra depth beyond one hidden layer improves concept quality
    on a strong foundation embedding.
    """
    def __init__(self, status_dim, num_concepts: int = NUM_CONCEPTS):
        super().__init__(num_concepts)
        self.concept_head = nn.Sequential(
            nn.Linear(status_dim, 256),
            nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(256, 128),
            nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(128, num_concepts),
        )


class WideConceptCBM(_EMAConceptCBM):
    """eCBM_Wide — single hidden layer with 256 units: D→256→C.
    Tests width vs depth (vs ecbm_deep and the default D→128→C).
    """
    def __init__(self, status_dim, num_concepts: int = NUM_CONCEPTS):
        super().__init__(num_concepts)
        self.concept_head = nn.Sequential(
            nn.Linear(status_dim, 256),
            nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(256, num_concepts),
        )


class GateConceptCBM(_EMAConceptCBM):
    """eCBM_Gate — per-concept gated mix of a deep path and a direct linear path.

    clo = g(x) * MLP(x)  +  (1 - g(x)) * W_lin @ x
        where g(x) = sigmoid(W_gate @ x) ∈ (0,1)^C

    Different concepts can learn to rely more on linear (for robust, simple
    concepts like HR) or nonlinear (for complex patterns like QTc) projections.
    """
    def __init__(self, status_dim, num_concepts: int = NUM_CONCEPTS, hidden: int = 128):
        super().__init__(num_concepts)
        self.deep = nn.Sequential(
            nn.Linear(status_dim, hidden),
            nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(hidden, num_concepts),
        )
        self.linear = nn.Linear(status_dim, num_concepts)
        self.gate   = nn.Linear(status_dim, num_concepts)

    def _concept_logits(self, status_seq):
        g = torch.sigmoid(self.gate(status_seq))
        return g * self.deep(status_seq) + (1.0 - g) * self.linear(status_seq)


class BNConceptCBM(_EMAConceptCBM):
    """eCBM_BN — BatchNorm instead of LayerNorm in the concept head.
    BN normalises over the batch dimension (adapts to per-batch statistics)
    vs LN over the feature dimension; may train more stably on small datasets.
    """
    def __init__(self, status_dim, num_concepts: int = NUM_CONCEPTS, hidden: int = 128):
        super().__init__(num_concepts)
        self.concept_head = nn.Sequential(
            nn.Linear(status_dim, hidden),
            nn.BatchNorm1d(hidden), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(hidden, num_concepts),
        )

    def _concept_logits(self, status_seq):
        # BatchNorm1d expects (B*T, C); reshape in/out
        B, T, D = status_seq.shape
        h = status_seq.reshape(B * T, D)
        for layer in self.concept_head:
            h = layer(h)
        return h.reshape(B, T, -1)


class NoEMAConceptCBM(_EMAConceptCBM):
    """eCBM_NoEMA — ablation: replaces per-class EMA with simple mean-pooling.

    The eCBM's EMA integrates temporal information across the warning window.
    This variant uses plain mean-pooling to test whether that temporal
    integration actually improves performance on this dataset.
    """
    def __init__(self, status_dim, num_concepts: int = NUM_CONCEPTS, hidden: int = 128):
        super().__init__(num_concepts)
        self.concept_head = nn.Sequential(
            nn.Linear(status_dim, hidden),
            nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(hidden, num_concepts),
        )

    def _concepts_to_out(self, cp):
        # mean-pool over T dimension (no EMA)
        return self.classifier(cp.mean(dim=1))


class DropoutConceptCBM(_EMAConceptCBM):
    """eCBM_Dropout — heavy dropout (0.4) as a strong information bottleneck.

    Higher dropout forces the concept head to learn sparse, robust activations
    rather than relying on any single feature. Tests the bottleneck-strength
    hypothesis: tighter bottleneck → better-aligned concepts.
    """
    def __init__(self, status_dim, num_concepts: int = NUM_CONCEPTS, hidden: int = 128):
        super().__init__(num_concepts)
        self.concept_head = nn.Sequential(
            nn.Linear(status_dim, hidden),
            nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(0.4),
            nn.Linear(hidden, hidden),
            nn.GELU(), nn.Dropout(0.4),
            nn.Linear(hidden, num_concepts),
        )


# ===========================================================================
# eCBM variants inspired by recent CBM / interpretable-AI literature.
#
# All three keep the SAME concept→class predictor: Linear(num_concepts → 3).
# Only the embedding→concept extraction changes.
#
# References:
#  [A] Rigotti M et al. "Attention-based Interpretability with Concept
#      Transformers." ICLR 2022. → attention-weighted concept extraction
#  [S] Yuksekgonul M et al. "Post-hoc Concept Bottleneck Models." ICLR 2023.
#      → sparse activation via L1 promotes concept selectivity
#  [O] Espinosa Zarlenga M et al. "Concept Embedding Models: Beyond the
#      Accuracy-Explainability Trade-Off." NeurIPS 2022.
#      → concept orthogonality for disentangled representations
# ===========================================================================

class AttentionConceptCBM(_EMAConceptCBM):
    """eCBM_Attn — attention-weighted concept extraction [ref A].

    Each concept c has a learnable key vector k_c ∈ R^D.
    The concept logit is a dot-product between the embedding and a
    softmax-normalised version of k_c (dimension-wise attention):

        attn_c   = softmax(k_c)          ← per-concept dim weights
        logit_c  = emb · attn_c + b_c

    Compared to a plain Linear layer this forces non-negative, normalised
    weights → each concept selects a subset of embedding dimensions rather
    than using arbitrary signed weights, improving concept localisation.
    A small residual bias term completes the projection.
    """
    def __init__(self, status_dim: int, num_concepts: int = NUM_CONCEPTS):
        super().__init__(num_concepts)
        self.concept_keys = nn.Parameter(
            torch.randn(num_concepts, status_dim) * (status_dim ** -0.5)
        )
        self.concept_bias = nn.Parameter(torch.zeros(num_concepts))
        # lightweight residual refinement (single linear, no extra capacity increase)
        self.refine = nn.Linear(num_concepts, num_concepts, bias=False)
        nn.init.eye_(self.refine.weight)          # identity init → stable start

    def _concept_logits(self, status_seq):
        # (B, T, D) → (B, T, C)
        attn = torch.softmax(self.concept_keys, dim=-1)   # (C, D)
        clo  = status_seq @ attn.T + self.concept_bias     # (B, T, C)
        clo  = clo + self.refine(clo)                     # residual (identity init)
        return clo


class SparseConceptCBM(_EMAConceptCBM):
    """eCBM_Sparse — L1-regularised concept activations [ref S].

    Adds an L1 penalty on sigmoid(concept_logits) to the training loss,
    encouraging each window to activate only a small subset of concepts.
    This promotes concept selectivity: clinically, at any moment most
    findings should be *absent* — a good ECG should not fire all 9 concepts.

    The penalty weight ``l1_weight`` is a hyper-parameter; the model stores
    the current penalty in ``self._extra_loss`` so the training loop can add it
    via the standard ``m.cbm.extra_loss()`` hook.
    """
    def __init__(self, status_dim: int, num_concepts: int = NUM_CONCEPTS,
                 hidden: int = 128, l1_weight: float = 0.01):
        super().__init__(num_concepts)
        self.l1_weight   = l1_weight
        self._extra_loss = torch.tensor(0.0)
        self.concept_head = nn.Sequential(
            nn.Linear(status_dim, hidden),
            nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(hidden, num_concepts),
        )

    def _concept_logits(self, status_seq):
        clo = self.concept_head(status_seq)               # (B, T, C)
        # L1 on probabilities: penalise concepts that are always active
        self._extra_loss = self.l1_weight * torch.sigmoid(clo).abs().mean()
        return clo

    def extra_loss(self) -> torch.Tensor:
        return self._extra_loss


class OrthogonalConceptCBM(_EMAConceptCBM):
    """eCBM_Orth — orthogonality-regularised concept space [ref O].

    Adds a soft orthogonality penalty on the concept-predictor weight matrix
    to push concept representations to be decorrelated (disentangled).
    Motivation: clinical concepts should capture *different* ECG aspects;
    if Tachycardia and Irregular_Rhythm share the same embedding direction,
    intervention on one contaminates the other.

    Penalty: || W W^T - I ||_F  (Frobenius norm, scaled by ``orth_weight``).
    Applied to the final Linear layer of the concept head so gradient flows
    to all upstream parameters.
    """
    def __init__(self, status_dim: int, num_concepts: int = NUM_CONCEPTS,
                 hidden: int = 128, orth_weight: float = 0.01):
        super().__init__(num_concepts)
        self.orth_weight  = orth_weight
        self._extra_loss  = torch.tensor(0.0)
        self.shared       = nn.Sequential(
            nn.Linear(status_dim, hidden),
            nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(0.1),
        )
        self.out_layer    = nn.Linear(hidden, num_concepts)   # monitored for orth

    def _concept_logits(self, status_seq):
        h   = self.shared(status_seq)                          # (B, T, H)
        clo = self.out_layer(h)                                # (B, T, C)
        # soft orthogonality: W shape (C, H)
        W   = self.out_layer.weight                            # (C, H)
        WWT = W @ W.T                                          # (C, C)
        eye = torch.eye(WWT.size(0), device=W.device, dtype=W.dtype)
        self._extra_loss = self.orth_weight * (WWT - eye).pow(2).mean()
        return clo

    def extra_loss(self) -> torch.Tensor:
        return self._extra_loss


# ===========================================================================
# Core eCBM head (per-class EMA) + end-to-end wrapper.
# Moved here from training.py so all model definitions live under models/.
# ===========================================================================

class WarningCBM(nn.Module):
    """
    Transparent Concept Bottleneck Model (CBM) with Per-class EMA memory.

    Architecture:
      status_seq  →  concept_head  →  sigmoid  →  c_t   (B, T, C)
                                                      ↓
                                               classifier (Linear C→3)
                                                      ↓
                                               logit_t  (B, T, 3)
                                                      ↓
                                        _run_ema  (Per-class EMA)
                                                      ↓
                                                r_T  (B, 3)  <- output

    Transparency:
      · classifier (W, 3xC) : concept -> class contribution. Weights are directly readable after training.
      · alpha (alpha_k, 3 scalars) : per-class memory rate in (0,1).
        - small alpha -> dominated by current ECG (fast VF response)
        - large alpha -> dominated by accumulated history (slow Pre-VF build-up)
      · r_t expansion:
          r_t[k] = (1-α_k) · Σ_{s=0}^{t} α_k^{t-s} · (W[k,:]·c_s)
        -> prediction at any timestep t is a linear, interpretable sum over c_0...c_t.

    Inference paths:
      forward()                    — standard training / inference
      forward_with_intervention()  — replace specified concepts with GT (intervention eval)
      forward_from_concepts()      — bypass concept_head (completeness eval)
    """

    def __init__(
        self,
        status_dim:   int,
        num_concepts: int = NUM_CONCEPTS,
    ):
        super().__init__()
        self.num_concepts = num_concepts

        # -- Concept extractor (backbone -> concept scores) ------------------
        self.concept_head = nn.Sequential(
            nn.Linear(status_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, num_concepts),
        )

        # -- Predictor g: single Linear layer (true CBM) --------------------
        #   logit_t[k] = Σ_c W[k,c]·c_t[c] + b[k]
        #   W[k,c] = weight of concept c for class k — directly interpretable.
        self.classifier = nn.Linear(num_concepts, 3)

        # ── Concept temperature τ (learnable) ──────────────────────────────
        #   c_t = sigmoid(concept_logit / τ),  τ = softplus(_log_tau) + 0.5
        #   τ > 1 spreads concept activations away from the 0/1 saturation
        #   region, preserving probability *ranking* resolution → better
        #   AUROC/AUPRC. Concept values stay in (0,1) so interpretability and
        #   the linear concept→class map are unchanged.
        self._log_tau = nn.Parameter(torch.zeros(1))

        # ── Per-class EMA gate ─────────────────────────────────────────────
        #   α_k = sigmoid(_log_alpha[k]) ∈ (0,1)
        #   r_t[k] = α_k · r_{t-1}[k] + (1-α_k) · logit_t[k]
        #   Initialised to zeros -> alpha ~= 0.5 (equal weight on present and past)
        self._log_alpha = nn.Parameter(torch.zeros(3))

    @property
    def tau(self) -> torch.Tensor:
        """Learnable concept temperature τ ≥ 0.5 (softplus-parameterised)."""
        return F.softplus(self._log_tau) + 0.5

    @property
    def alpha(self) -> torch.Tensor:
        """Per-class memory factor α ∈ (0,1).  shape: (3,)
        Order: NORMAL / Pre-VF / VF. Inspect after training to interpret per-class memory speed.
        """
        return torch.sigmoid(self._log_alpha)

    def _run_ema(self, logits_seq: torch.Tensor) -> torch.Tensor:
        """Per-class EMA over time.

        Parameters
        ----------
        logits_seq : (B, T, 3)  — per-step linear predictions

        Returns
        -------
        r_T : (B, 3)  — EMA-accumulated risk at final timestep

        Formula (class k, sequence length T):
            r_0[k] = logits_seq[:,0,k]
            r_t[k] = α_k · r_{t-1}[k] + (1-α_k) · logits_seq[:,t,k]
            output = r_{T-1}
        """
        a = self.alpha                                # (3,)
        r = logits_seq[:, 0, :]                       # (B, 3) — initialise at t=0
        for t in range(1, logits_seq.size(1)):
            r = a * r + (1.0 - a) * logits_seq[:, t, :]
        return r                                      # (B, 3)

    def _concepts_to_out(self, cp: torch.Tensor) -> torch.Tensor:
        """cp: (B, T, C) → (B, 3)"""
        step_logits = self.classifier(cp)             # (B, T, 3)
        return self._run_ema(step_logits)             # (B, 3)

    def forward(self, status_seq):
        clo = self.concept_head(status_seq)           # (B, T, C) raw logits
        cp  = torch.sigmoid(clo / self.tau)           # temperature-scaled concepts
        return self._concepts_to_out(cp), clo

    def forward_with_intervention(self, status_seq, concept_indices, gt_cp):
        cp = torch.sigmoid(self.concept_head(status_seq) / self.tau).clone()
        for ci in concept_indices:
            cp[:, :, ci] = gt_cp[:, :, ci]
        return self._concepts_to_out(cp)

    def forward_from_concepts(self, cp):
        return self._concepts_to_out(cp.clamp(0.0, 1.0))


# =============================================================================
# End-to-end model: backbone + WarningCBM in a single module
# =============================================================================

class E2EWarningCBM(nn.Module):
    """Backbone + WarningCBM trained jointly (gradient flows end-to-end).

    The backbone's getEmbedding() is called per 10-second window and the
    resulting (B, D) embedding is treated as T=1 WarningCBM input, so EMA
    degenerates to the current window only.  The caller is responsible for
    passing windows in temporal order when doing inference with rollout.

    Intervention and completeness evaluation are delegated to self.cbm.
    """

    def __init__(self, backbone, status_dim: int, num_concepts: int = NUM_CONCEPTS,
                 head=None):
        super().__init__()
        self.backbone = backbone                              # pre-built indicator model
        # `head` lets callers inject a variant warning head (e.g. NoConceptLSTM,
        # MLPConcept). Defaults to the per-class-EMA WarningCBM.
        self.cbm      = head if head is not None else WarningCBM(status_dim, num_concepts)
        self.has_concepts = getattr(self.cbm, "has_concepts", True)

    def forward(self, x: torch.Tensor):
        """x: (B, 5000) raw ECG window.

        Returns
        -------
        out : (B, 3)    EMA-accumulated risk logits
        clo : (B, 1, C) concept logits (T=1)
        """
        emb = self.backbone.getEmbedding(x)     # (B, D)
        return self.cbm(emb.unsqueeze(1))        # (B, 1, D) → out, clo

    def forward_with_intervention(self, x, concept_indices, gt_cp):
        emb = self.backbone.getEmbedding(x)
        return self.cbm.forward_with_intervention(emb.unsqueeze(1), concept_indices, gt_cp)

    def forward_from_concepts(self, cp):
        return self.cbm.forward_from_concepts(cp)

    def getEmbedding(self, x: torch.Tensor) -> torch.Tensor:
        """Expose same interface as standalone backbone for eval helpers."""
        return self.backbone.getEmbedding(x)

    def classify(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.forward(x)
        return out
