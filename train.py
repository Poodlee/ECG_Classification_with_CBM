import os
import argparse
import contextlib

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from evaluate import indicator_eval, compute_class_centers
from models.pretrain_model import Config as PretrainConfig
from utils import (
    Paths, seed_everything, load_weights, model_forward_logits,
    load_config, resolve, load_vf_dataset, batch_embed,
)
from models.factory import get_model_for_indicator, build_backbone


# =============================================================================
# Dataset helpers
# =============================================================================

class SimpleDataset(Dataset):
    def __init__(self, x, y):
        self.x = x
        self.y = y

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return (
            torch.from_numpy(self.x[i]).float(),
            torch.tensor(int(self.y[i])).long(),
        )


# =============================================================================
# Data preparation
# =============================================================================

def prepare_indicator_data(base_dir):
    from utils import Paths, load_vf_dataset
    paths   = Paths.from_base(base_dir)
    dataset = load_vf_dataset(paths)

    X_list, y_list = [], []

    for fname, d in dataset["trainData"].items():
        X = np.asarray(d["X"], dtype=np.float32).reshape(-1, 5000)
        Y = np.asarray(d["Y"]).flatten().astype(np.int64)

        if "NSR" in fname: # MIT-BIH NSR
            idx = np.where(Y == 0)[0]
            if len(idx):
                sel = idx[
                    np.linspace(0, len(idx) - 1, min(120, len(idx)))
                    .round().astype(int)
                ]
                X_list.append(X[sel])
                y_list.append(Y[sel])
        else:
            ab = np.where(Y > 0)[0]
            if len(ab):
                X_list.append(X[ab])
                y_list.append(Y[ab])

            idx = np.where(Y == 0)[0]
            if len(idx):
                sel = idx[
                    np.linspace(0, len(idx) - 1, min(60, len(idx)))
                    .round().astype(int)
                ]
                X_list.append(X[sel])
                y_list.append(Y[sel])

    X_all = np.concatenate([a.reshape(-1, 5000) for a in X_list])
    y_all = np.concatenate([a.flatten() for a in y_list]).astype(np.int64)

    X_te = np.concatenate([
        np.asarray(d["X"], dtype=np.float32).reshape(-1, 5000)
        for d in dataset["testData"].values()
    ])
    y_te = np.concatenate([
        np.asarray(d["Y"]).flatten()
        for d in dataset["testData"].values()
    ]).astype(np.int64)

    print(f"[data] Train={X_all.shape}  Test={X_te.shape}")
    return X_all, y_all, X_te, y_te


# =============================================================================
# Indicator training
# =============================================================================

def train_indicator_single_run(
    base_dir,
    model_list,
    hp,
    run_tag,
    X_all,
    y_all,
    X_te,
    y_te,
):

    seed_everything(hp.seed)
    paths  = Paths.from_base(base_dir)
    paths.ensure_dirs()
    device = torch.device(hp.device if torch.cuda.is_available() else "cpu")
    cfg    = PretrainConfig()

    # Stratified split
    un, cnt   = np.unique(y_all, return_counts=True)
    stratify  = y_all if (len(un) > 1 and cnt.min() >= 2) else None
    X_tr, X_va, y_tr, y_va = train_test_split(
        X_all, y_all,
        test_size    = hp.indicator_val_ratio,
        random_state = hp.seed,
        stratify     = stratify,
    )

    # Class weights (imbalance correction)
    w  = np.array(
        [len(y_tr) / (np.sum(y_tr == c) + 1e-6) for c in range(3)],
        dtype=np.float32,
    )
    cw = torch.tensor(w, device=device)

    nw  = min(hp.num_workers, os.cpu_count() or 1)
    pin = torch.cuda.is_available()

    def make_loader(ds, bs, shuffle):
        return DataLoader(
            ds, bs,
            shuffle     = shuffle,
            num_workers = nw,
            pin_memory  = pin,
        )

    tr_l = make_loader(SimpleDataset(X_tr, y_tr), hp.batch_train, True)
    va_l = make_loader(SimpleDataset(X_va, y_va), hp.batch_eval,  False)
    te_l = make_loader(SimpleDataset(X_te, y_te), hp.batch_eval,  False)

    results = {}

    for model_name in model_list:
        mn  = model_name.lower()
        m   = get_model_for_indicator(model_name, 3, paths, device)
        # Seed-specific filename prevents different seeds from loading each
        # other's checkpoint and producing identical results.
        mfp = os.path.join(
            paths.indicator_ckpt_dir,
            f"{mn}_status_dis_model_{run_tag}.pth",
        )

        # -- skip training if checkpoint exists ---------------------------------
        if os.path.isfile(mfp):
            print(f"  [{mn}] checkpoint found → skipping indicator training")
            load_weights(m, mfp, device, strict=True)
            results[model_name] = indicator_eval(m, te_l, device)
            print(f"  [{mn}] TEST {results[model_name]}")
            continue

        # Optimiser setup
        if mn == "trs":
            pt     = (
                list(m.encoder.parameters())
                + list(m.to_patch.parameters())
                + list(m.patch_to_emb.parameters())
            )
            pt_ids = {id(p) for p in pt}
            opt    = torch.optim.AdamW(
                [
                    {"params": pt,                                                    "lr": hp.indicator_lr_trs_low},
                    {"params": [p for p in m.parameters() if id(p) not in pt_ids], "lr": hp.indicator_lr_trs_high},
                ],
                weight_decay = hp.indicator_weight_decay,
            )

        elif mn == "ecbm":
            # if hasattr(m, "encoder"):
            #     for p in m.encoder.parameters():
            #         p.requires_grad = False
            #     m.encoder.eval()
            tp  = (
                list(m.Classifier.parameters())
                if hasattr(m, "Classifier")
                else [p for p in m.parameters() if p.requires_grad]
            )
            opt = torch.optim.AdamW(
                tp,
                lr           = hp.indicator_lr,
                weight_decay = hp.indicator_weight_decay,
            )

        elif mn == "ecgfounder_finetune":
            enc_p, hd_p = [], []
            for nm, p in m.named_parameters():
                if not p.requires_grad:
                    continue
                if "encoder" in nm and hasattr(m, "encoder"):
                    enc_p.append(p)
                else:
                    hd_p.append(p)
            opt = torch.optim.AdamW(
                [
                    {"params": enc_p, "lr": hp.lr_encoder_ft},
                    {"params": hd_p,  "lr": hp.lr_head_ft},
                ],
                weight_decay = hp.indicator_weight_decay,
            )

        else:
            opt = torch.optim.AdamW(m.parameters(), lr=hp.indicator_lr)

        sch     = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=hp.indicator_epochs, eta_min=cfg.min_lr
        )
        ce_loss = nn.CrossEntropyLoss(weight=cw)
        best    = -1.0

        for ep in range(1, hp.indicator_epochs + 1):
            m.train()
            if mn == "ecbm" and hasattr(m, "encoder"):
                m.encoder.eval()

            total_loss = 0.0

            for x, y in tqdm(tr_l, desc=f"{mn} ep{ep}", leave=False):
                x = x.to(device)
                y = y.to(device).view(-1)
                opt.zero_grad(set_to_none=True)
                loss = ce_loss(model_forward_logits(m, x), y)
                loss.backward()
                opt.step()
                total_loss += float(loss.item())

            sch.step()
            va = indicator_eval(m, va_l, device)
            print(
                f"  [{mn}] ep={ep}  "
                f"loss={total_loss / max(len(tr_l), 1):.4f}  "
                f"val_f1={va['f1']:.2f}"
            )

            if va["f1"] > best:
                best = va["f1"]
                m.register_buffer(
                    "class_centers",
                    compute_class_centers(m, tr_l, device).to(device),
                )
                torch.save({"model": m.state_dict()}, mfp)

        # Load best checkpoint and run final evaluation
        load_weights(m, mfp, device, strict=True)

        results[model_name] = indicator_eval(m, te_l, device)
        print(f"  [{mn}] TEST {results[model_name]}")

    df = pd.DataFrame(results).T
    df.to_csv(
        os.path.join(paths.indicator_ckpt_dir, f"indicator_result_{run_tag}.csv")
    )
    return df


def train_indicator_with_variations(base_dir, model_list, seeds, hp_template=None):
    import types
    from utils import Paths
    X_all, y_all, X_te, y_te = prepare_indicator_data(base_dir)
    rows = []

    for s in seeds:
        hp      = types.SimpleNamespace(**vars(hp_template))
        hp.seed = s
        df      = train_indicator_single_run(
            base_dir, model_list, hp, f"seed_{s}",
            X_all, y_all, X_te, y_te,
        ).copy()
        df["seed"]  = s
        df["model"] = df.index
        rows.append(df.reset_index(drop=True))

    df_all = pd.concat(rows, ignore_index=True)
    mc     = [c for c in df_all.columns if c not in ("seed", "model")]

    df_mean = df_all.groupby("model")[mc].mean()
    df_std  = df_all.groupby("model")[mc].std(ddof=1)
    df_ms   = pd.concat(
        [
            df_mean.rename(columns={c: f"{c}_mean" for c in mc}),
            df_std .rename(columns={c: f"{c}_std"  for c in mc}),
        ],
        axis=1,
    )

    paths = Paths.from_base(base_dir)
    paths.ensure_dirs()

    df_mi = df_all.set_index(["seed", "model"])[mc].sort_index()
    df_mi.to_csv(os.path.join(paths.indicator_ckpt_dir, "all_runs_results.csv"))
    df_ms.to_csv(os.path.join(paths.indicator_ckpt_dir, "mean_std_results.csv"))

    return df_ms, df_mi
import os
import glob
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset
from sklearn.model_selection import KFold
from tqdm import tqdm

from concepts import NORMAL, PRE_VF, VF, NUM_CONCEPTS


# =============================================================================
# Soft label generation
# =============================================================================

# =============================================================================
# Warning dataset — hard 3-class label
# =============================================================================

class WarningDataset(Dataset):
    """Hard 3-class label windows over pre-extracted indicator embeddings."""

    def __init__(
        self,
        status_list,
        ext_list,
        label_list,
        win_size,
        train,
    ):
        self.win = int(win_size)
        X_sta, Y_con, Y_lbl = [], [], []

        for sta, con, lab in tqdm(
            zip(status_list, ext_list, label_list),
            total=len(status_list),
            desc="build windows (hard)",
        ):
            sta    = np.asarray(sta, np.float32)
            con    = np.asarray(con, np.float32)
            lab    = np.asarray(lab, np.int64)
            T      = len(lab)
            has_vf = lab.max() >= VF
            stride = 2 if (has_vf and train) else max(self.win // 6, 1)
            start  = 0

            while start + self.win <= T:
                end = start + self.win
                X_sta.append(sta[start:end])
                Y_con.append(con[start:end])
                Y_lbl.append(int(lab[end - 1]))
                start += 2 if (has_vf and train) else stride

        self.x_sta     = np.asarray(X_sta, np.float32)
        self.y_concept = np.asarray(Y_con, np.float32)
        self.y_labels  = np.asarray(Y_lbl, np.int64)

    def __len__(self):
        return len(self.y_labels)

    def __getitem__(self, i):
        return (
            torch.from_numpy(self.x_sta[i]),
            torch.from_numpy(self.y_concept[i]),
            torch.tensor(int(self.y_labels[i])).long(),
        )


# =============================================================================
# Model definitions (WarningCBM, E2EWarningCBM) and the build_e2e_model
# factory now live under models/ — imported here for the training loops.
# =============================================================================
from models.cbm_heads import WarningCBM, E2EWarningCBM
from models.factory import build_e2e_model, E2E_REGISTRY


# =============================================================================
# K-Fold warning training
# =============================================================================

def train_warning_kfold(dataset, device, hp, paths, model_name, loss_fn=None, name_suffix=""):
    """Train k-fold warning models with hard 3-class cross-entropy.

    Args:
        loss_fn: callable(logits, targets) → scalar loss. Defaults to
                 F.cross_entropy (hard 3-class).
        name_suffix: appended to checkpoint filenames.
    """
    if loss_fn is None:
        loss_fn = F.cross_entropy

    kf    = KFold(n_splits=hp.kfold_splits, shuffle=True, random_state=hp.seed)
    sdim  = dataset.x_sta.shape[-1]
    ckpts = []

    for fold, (tr_idx, va_idx) in enumerate(kf.split(np.arange(len(dataset))), 1):
        tr_l = DataLoader(
            Subset(dataset, tr_idx), hp.warning_batch_size, shuffle=True
        )
        va_l = DataLoader(
            Subset(dataset, va_idx), hp.warning_batch_size, shuffle=False
        )

        m    = WarningCBM(sdim).to(device)
        opt  = torch.optim.AdamW(m.parameters(), lr=hp.warning_lr)
        sch  = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, hp.warning_epochs, eta_min=1e-5
        )
        best  = float("inf")
        bpath = os.path.join(
            paths.warning_ckpt_dir,
            f"warning_model_{model_name}{name_suffix}_fold{fold}.pth",
        )

        if os.path.isfile(bpath):
            print(
                f"  [{model_name}{name_suffix}][fold {fold}] "
                f"checkpoint found → skipping warning training"
            )
            ckpts.append(bpath)
            continue

        for ep in range(1, hp.warning_epochs + 1):
            m.train()
            tr_loss = 0.0

            for batch in tr_l:
                sta  = batch[0].to(device)
                cgt  = batch[1].to(device)
                ytgt = batch[2].to(device)

                opt.zero_grad()
                rlo, clo = m(sta)
                loss = (
                    loss_fn(rlo, ytgt)
                    + hp.concept_loss_weight
                    * F.binary_cross_entropy_with_logits(clo, cgt)
                )
                loss.backward()
                opt.step()
                tr_loss += float(loss.item())

            m.eval()
            va_loss = 0.0

            with torch.no_grad():
                for batch in va_l:
                    sta = batch[0].to(device)
                    rlo, _ = m(sta)
                    va_loss += float(
                        loss_fn(rlo, batch[2].to(device)).item()
                    )

            sch.step()
            print(
                f"  [{model_name}{name_suffix}][fold {fold}] ep={ep}  "
                f"tr={tr_loss / max(len(tr_l), 1):.4f}  "
                f"va={va_loss / max(len(va_l), 1):.4f}"
            )

            if va_loss < best:
                best = va_loss
                torch.save(m.state_dict(), bpath)

        ckpts.append(bpath)

    return ckpts


# =============================================================================
# End-to-end K-Fold training
# =============================================================================

class _E2EDataset(Dataset):
    """Dataset for E2E training: yields (raw_ecg, concept_gt, hard_label).

    Unlike WarningDataset (which takes pre-extracted embeddings), this dataset
    holds raw ECG windows so the backbone can be trained end-to-end.
    """

    def __init__(self, X_list, ext_list, label_list, train):
        xs, cs, ys = [], [], []

        for X, ext, lab in zip(X_list, ext_list, label_list):
            X   = np.asarray(X,   np.float32).reshape(-1, 5000)
            ext = np.asarray(ext, np.float32)
            lab = np.asarray(lab, np.int64)
            T   = len(lab)
            has_vf = lab.max() >= VF
            stride = 2 if (has_vf and train) else max(1, T // 20)

            for i in range(0, T, stride):
                xs.append(X[i])
                cs.append(ext[i])
                ys.append(int(lab[i]))

        self.X   = np.asarray(xs, np.float32)
        self.ext = np.asarray(cs, np.float32)
        self.Y   = np.asarray(ys, np.int64)

    def __len__(self):  return len(self.Y)

    def __getitem__(self, i):
        return (
            torch.from_numpy(self.X[i]),
            torch.from_numpy(self.ext[i]),
            torch.tensor(int(self.Y[i])).long(),
        )


def train_e2e_kfold(dataset, backbone_name, device, hp, paths, model_name,
                    loss_fn=None, name_suffix="_e2e"):
    """Train E2EWarningCBM with K-fold cross-validation.

    Backbone and CBM are optimised jointly.  Concept labels are used as an
    auxiliary supervision signal (same BCE loss as the 2-stage pipeline).
    """
    kf    = KFold(n_splits=hp.kfold_splits, shuffle=True, random_state=hp.seed)
    ckpts = []

    # Class-balanced cross-entropy + label smoothing.
    # label_smoothing=0.05: prevents hard-zero predictions for minority classes
    # (e.g. resnet_concept Pre-VF collapse). Weight counters Normal/VF imbalance.
    if loss_fn is None:
        counts = np.bincount(dataset.Y.astype(int), minlength=3).astype(np.float32)
        cw     = torch.tensor(
            len(dataset) / (3.0 * np.maximum(counts, 1)), device=device
        )
        loss_fn = lambda rlo, ytgt, _cw=cw: F.cross_entropy(
            rlo, ytgt, weight=_cw, label_smoothing=0.05
        )

    # AMP (FP16 + GradScaler) — halves VRAM per model, ~1.5x faster on H100.
    # Note: BF16 is blocked by the LSTM inside the ECGFounder backbone on this
    # PyTorch version, so we use FP16 with GradScaler for safe scaling.
    # Models without LSTM (ResNet, etc.) also benefit from FP16.
    use_amp = torch.cuda.is_available()
    scaler  = torch.cuda.amp.GradScaler() if use_amp else None
    amp_ctx = torch.cuda.amp.autocast(dtype=torch.float16) if use_amp \
              else contextlib.nullcontext()

    def _step_loss(m, x, cgt, ytgt):
        with amp_ctx:
            rlo, clo = m(x)
            loss = loss_fn(rlo, ytgt)
            if clo is not None:
                loss = loss + hp.concept_loss_weight * \
                    F.binary_cross_entropy_with_logits(clo, cgt)
            # extra regularisation loss (Sparse L1, Orthogonality, etc.)
            # Models that need it expose an extra_loss() method on their CBM head.
            if hasattr(m, "cbm") and hasattr(m.cbm, "extra_loss"):
                loss = loss + m.cbm.extra_loss()
        return loss

    for fold, (tr_idx, va_idx) in enumerate(kf.split(np.arange(len(dataset))), 1):
        tr_l = DataLoader(Subset(dataset, tr_idx), hp.warning_batch_size, shuffle=True,
                          num_workers=0, pin_memory=True)
        va_l = DataLoader(Subset(dataset, va_idx), hp.warning_batch_size, shuffle=False,
                          num_workers=0, pin_memory=True)

        m, _ = build_e2e_model(backbone_name, 3, device)
        opt = torch.optim.AdamW(m.parameters(), lr=hp.warning_lr)
        # CosineAnnealingWarmRestarts: restarts every T_0 epochs so LR doesn't
        # hit floor prematurely when early stopping kicks in early.
        # T_0 = ceil(warning_epochs / 3) so there are ~3 cycles over the full run.
        T_0 = max(5, getattr(hp, "warning_epochs", 30) // 3)
        sch = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            opt, T_0=T_0, T_mult=1, eta_min=1e-5,
        )

        model_ckpt_dir = os.path.join(paths.e2e_ckpt_dir, model_name)
        os.makedirs(model_ckpt_dir, exist_ok=True)
        bpath = os.path.join(
            model_ckpt_dir,
            f"e2e_model_{model_name}{name_suffix}_fold{fold}.pth",
        )

        # Early stopping with minimum-delta (epsilon) threshold.
        #
        # Two separate tracking variables are intentional:
        #   best_val      — absolute best val loss seen; triggers checkpoint save.
        #   patience_val  — anchor for patience counter; only resets when
        #                   improvement  > min_delta (i.e. val < patience_val - δ).
        #
        # Why separate?  On small datasets val loss fluctuates by ~0.01–0.02 even
        # while converging.  Resetting patience on any tiny improvement (standard
        # EarlyStopping) makes the counter never trigger.  With min_delta we only
        # credit improvements larger than noise.
        #
        # Calibration note (from data analysis, ecbm 3-fold 15-ep run):
        #   noise p90 at ep>5 ≈ 0.024 (converging phase, val ~0.85)
        #   at convergence (val ~0.45) noise scales to ~0.012
        #   real-improvement p10 ≈ 0.030 → 0.015 at convergence
        #   → min_delta = 0.01 sits below real improvements (≥0.015) and above
        #     most noise (≤0.012) in the converged regime.
        patience      = max(0, getattr(hp, "early_stop_patience",  12))
        min_delta     = max(0.0, getattr(hp, "early_stop_min_delta", 0.01))
        best_val      = float("inf")   # absolute best  → checkpoint save
        patience_val  = float("inf")   # patience anchor → reset on Δ > min_delta
        no_improve    = 0
        best_ep       = 0

        for ep in range(1, hp.warning_epochs + 1):
            m.train()
            tr_loss = 0.0
            for x, cgt, ytgt in tr_l:
                x    = x.to(device, non_blocking=True)
                cgt  = cgt.unsqueeze(1).to(device, non_blocking=True)   # (B,1,9)
                ytgt = ytgt.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                loss = _step_loss(m, x, cgt, ytgt)
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss.backward()
                    opt.step()
                tr_loss += float(loss.item())

            va_loss = 0.0
            m.eval()
            with torch.no_grad():
                for x, cgt, ytgt in va_l:
                    x    = x.to(device, non_blocking=True)
                    cgt  = cgt.unsqueeze(1).to(device, non_blocking=True)
                    ytgt = ytgt.to(device, non_blocking=True)
                    va_loss += float(_step_loss(m, x, cgt, ytgt).item())
            sch.step()

            tr_avg = tr_loss / max(len(tr_l), 1)
            va_avg = va_loss / max(len(va_l), 1)
            print(
                f"  [{model_name}{name_suffix}][fold {fold}] ep={ep}  "
                f"tr={tr_avg:.4f}  va={va_avg:.4f}"
                + (f"  [best ep={best_ep}  no_imp={no_improve}/{patience}]"
                   if patience else "")
            )

            # ── checkpoint: always save absolute best ─────────────────────
            if va_loss < best_val:
                best_val = va_loss
                best_ep  = ep
                torch.save(m.state_dict(), bpath)

            # ── patience: only reset when improvement > min_delta ─────────
            if va_loss < patience_val - min_delta:
                patience_val = va_loss
                no_improve   = 0
            else:
                no_improve += 1
                if patience > 0 and no_improve >= patience:
                    print(
                        f"  [{model_name}{name_suffix}][fold {fold}] "
                        f"Early stop ep={ep}  best_ep={best_ep}  "
                        f"(patience={patience}  min_delta={min_delta})"
                    )
                    break

        ckpts.append(bpath)

    return ckpts


def step1_e2e(base_dir, model_list, hp):
    """Step 1 (E2E mode): train E2EWarningCBM for each model jointly.

    Skips embedding caching entirely.  Saves fold checkpoints to
    checkpoints/warning/e2e_model_{name}_e2e_fold*.pth.
    """
    from utils import Paths, seed_everything, load_vf_dataset
    from concepts import make_concept_labels

    seed_everything(hp.seed)
    paths  = Paths.from_base(base_dir)
    paths.ensure_dirs()
    device = torch.device(hp.device if torch.cuda.is_available() else "cpu")

    dataset_raw = load_vf_dataset(paths)
    train_split = dataset_raw["trainData"]

    # Pre-compute dataset once (same data for all seeds)
    X_dict, ext_dict, lab_dict = {}, {}, {}
    for fname in sorted(train_split.keys()):
        rec  = train_split[fname]
        X    = np.asarray(rec["X"], np.float32).reshape(-1, 5000)
        Y    = np.asarray(rec["Y"]).flatten().astype(np.int64)
        ext  = np.vstack([make_concept_labels(X[t]) for t in range(len(Y))])
        X_dict[fname] = X; ext_dict[fname] = ext; lab_dict[fname] = Y

    saved = {}
    for model_name in model_list:
        X_list   = [X_dict[f]   for f in sorted(train_split.keys())]
        ext_list = [ext_dict[f] for f in sorted(train_split.keys())]
        lab_list = [lab_dict[f] for f in sorted(train_split.keys())]

        ds = _E2EDataset(X_list, ext_list, lab_list, train=True)
        ckpts = train_e2e_kfold(
            ds, model_name, device, hp, paths, model_name,
            loss_fn=None, name_suffix=f"_seed{hp.seed}",
        )
        saved[model_name] = ckpts

    return saved


# =============================================================================
# End-to-end evaluation (Step 4 counterpart)
# =============================================================================

def _e2e_ckpts_exist(paths, model_list, kfold_splits, seeds=None):
    """Return True if checkpoints for ALL seeds × folds exist."""
    if seeds is None:
        seeds = []          # checked via legacy _e2e suffix below
    check_seeds = seeds if seeds else [None]
    for seed in check_seeds:
        suffix = f"_seed{seed}" if seed is not None else "_e2e"
        for mn in model_list:
            for fold in range(1, kfold_splits + 1):
                p = os.path.join(
                    paths.e2e_ckpt_dir, mn,
                    f"e2e_model_{mn}{suffix}_fold{fold}.pth",
                )
                if not os.path.isfile(p):
                    return False
    return True


def _load_e2e_models(model_name, paths, device, seed=None):
    """Load all fold E2EWarningCBM checkpoints for one model + one seed."""
    from utils import load_weights

    suffix     = f"_seed{seed}" if seed is not None else "_e2e"
    fold_paths = sorted(glob.glob(os.path.join(
        paths.e2e_ckpt_dir, model_name,
        f"e2e_model_{model_name}{suffix}_fold*.pth",
    )))
    if not fold_paths:
        print(
            f"No e2e ckpts for {model_name}  suffix={suffix}"
        )
        return

    mods = []
    for p in fold_paths:
        m, _ = build_e2e_model(model_name, 3, device)
        load_weights(m, p, device, strict=False)
        m.eval()
        mods.append(m)
    return mods


def step4_test_e2e(base_dir, model_list, hp, seeds=None,
                   fp_limit=0.01, thr_range=(0.04, 0.72, 0.02), stride_sec=5.0):
    """E2E Step 4: per-seed threshold computation.

    For each seed: load that seed's fold checkpoints → compute threshold on trainData
    → save per-seed test_metrics_seed{s}.json.

    Final test_metrics.json (used by write_figure.py) contains mean threshold
    across seeds.
    """
    import types as _types
    from utils import Paths, seed_everything, load_vf_dataset
    from analysis import rollout_warning_risk_e2e

    if seeds is None:
        seeds = [hp.seed]

    paths  = Paths.from_base(base_dir)
    paths.ensure_dirs()
    device = torch.device(hp.device if torch.cuda.is_available() else "cpu")
    raw_ds = load_vf_dataset(paths)

    print("=" * 60)
    print(f"Step 4 (E2E) : Threshold computation  [seeds={seeds}]")
    print("=" * 60)

    def _build_risk_curves(models_s, split):
        curves, gts, onsets = [], [], []
        st = raw_ds[split]
        for fname in tqdm(sorted(st.keys()), desc=f"e2e-risk-{split}", leave=False):
            X = np.asarray(st[fname]["X"], np.float32).reshape(-1, 5000)
            y = np.asarray(st[fname]["Y"]).reshape(-1).astype(np.int64)
            rr, yal, _ = rollout_warning_risk_e2e(
                models_s, X, y, device, hp.warning_window
            )
            curve = moving_avg_window(np.asarray(rr, np.float32), 5)
            vp    = np.where(np.asarray(yal, np.int64) == VF)[0]
            curves.append(curve)
            gts.append(int(np.any(np.asarray(yal) >= VF)))
            onsets.append(int(vp[0]) if len(vp) else -1)
        return curves, np.asarray(gts, np.int64), onsets

    # per_seed_thr[model_name] = [thr_seed0, thr_seed1, ...]
    per_seed_thr = {mn: [] for mn in model_list}

    for seed in seeds:
        hp_s      = _types.SimpleNamespace(**vars(hp))
        hp_s.seed = seed
        seed_everything(seed)

        for model_name in model_list:
            out_dir = os.path.join(
                paths.log_dir, "risk_value_results_e2e", model_name
            )
            os.makedirs(out_dir, exist_ok=True)
            models_s = _load_e2e_models(model_name, paths, device, seed=seed)

            tr_c, tr_g, tr_o = _build_risk_curves(models_s, "trainData")
            best = _find_best_threshold(tr_c, tr_g, tr_o, fp_limit, thr_range, stride_sec)
            if best is None:
                print(f"  [{model_name}] seed={seed}: no threshold — skipping")
                continue
            thr = float(best["threshold"])
            print(f"  [{model_name}] seed={seed}  thr={thr:.4f}")

            seed_metrics = {"threshold": thr, "best_on_train": best, "seed": seed}
            with open(os.path.join(out_dir, f"test_metrics_seed{seed}.json"), "w") as f:
                json.dump(seed_metrics, f, indent=2)

            per_seed_thr[model_name].append(thr)

    # Aggregate: mean threshold across seeds → standard test_metrics.json
    all_metrics = {}
    for model_name in model_list:
        thrs = per_seed_thr[model_name]
        if not thrs:
            all_metrics[model_name] = {}
            continue
        mean_thr = float(np.mean(thrs))
        out_dir  = os.path.join(paths.log_dir, "risk_value_results_e2e", model_name)
        agg = {
            "threshold":     mean_thr,
            "threshold_std": float(np.std(thrs)) if len(thrs) > 1 else 0.0,
            "seeds":         seeds,
            "per_seed_thresholds": thrs,
        }
        with open(os.path.join(out_dir, "test_metrics.json"), "w") as f:
            json.dump(agg, f, indent=2)
        print(f"  [{model_name}] mean_thr={mean_thr:.4f}  std={agg['threshold_std']:.4f}")
        all_metrics[model_name] = agg

    return all_metrics


def train_warning_all_notebook(base_dir, extracted, model_list, hp):
    from utils import Paths, seed_everything
    seed_everything(hp.seed)
    paths  = Paths.from_base(base_dir)
    paths.ensure_dirs()
    device = torch.device(hp.device if torch.cuda.is_available() else "cpu")
    saved  = {}

    for model_name in model_list:
        d  = extracted[model_name]
        st = d["status"]["trainData"]
        et = d["ext"]["trainData"]
        lb = d["label"]["trainData"]

        sl, el, ll = [], [], []
        for fname in sorted(st.keys()):
            sl.append(st[fname])
            el.append(et[fname])
            ll.append(lb[fname])

        ds    = WarningDataset(sl, el, ll, hp.warning_window, train=True)
        ckpts = train_warning_kfold(
            ds, device, hp, paths, model_name,
            loss_fn=F.cross_entropy, name_suffix="",
        )
        saved[model_name] = ckpts

    return saved


def _load_warning_models(model_name, extracted, paths, device):
    fold_paths = sorted(glob.glob(
        os.path.join(
            paths.warning_ckpt_dir,
            f"warning_model_{model_name}_fold*.pth",
        )
    ))
    sdim = next(
        iter(extracted[model_name]["status"]["trainData"].values())
    ).shape[-1]

    mods = []
    for p in fold_paths:
        m = WarningCBM(sdim).to(device)
        load_weights(m, p, device, strict=False)
        m.eval()
        mods.append(m)

    if not mods:
        raise FileNotFoundError(f"No warning ckpts for {model_name}")

    return mods
import os
import glob
import json

import numpy as np
import pandas as pd
import torch

# 2-stage pipeline helpers below import analysis figures/metrics. analysis.py
# does not import train.py at module load, so these top-level imports are safe.
from analysis import (
    compute_horizon_metrics, concept_intervention_eval,
    concept_completeness_eval, _find_best_threshold, rollout_warning_risk,
)
from analysis import (
    plot_indicator_auroc_auprc, plot_all_samples_intervention,
    plot_intervention_summary, plot_completeness_summary,
    plot_risk_curve, save_window_risk_csv, moving_avg_window,
)
from concepts import VF


# =============================================================================
# Step execution utilities
# =============================================================================

def _step_done(*marker_paths) -> bool:
    """Return True if all marker files exist."""
    return all(os.path.isfile(p) for p in marker_paths)


def _save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def _load_json(path):
    with open(path) as f:
        return json.load(f)


# =============================================================================
# Step 1 : Indicator training
# =============================================================================

def step1_indicator(base_dir, model_list, seeds, hp_template):
    from utils import Paths
    paths      = Paths.from_base(base_dir)
    paths.ensure_dirs()
    done_marker = os.path.join(paths.indicator_ckpt_dir, "mean_std_results.csv")

    if os.path.isfile(done_marker):
        print(f"[Step 1] Already done — loading {done_marker}")
        df_ms = pd.read_csv(
            done_marker, index_col=0
        )
        df_all = pd.read_csv(
            os.path.join(paths.indicator_ckpt_dir, "all_runs_results.csv"),
            index_col=[0, 1],
        )
        return df_ms, df_all

    print("=" * 60)
    print("Step 1 : Indicator Training")
    print("         Concept design: ESC 2022 VA/SCD CPG")
    print("=" * 60)

    df_ms, df_all = train_indicator_with_variations(
        base_dir,
        model_list,
        seeds       = seeds,
        hp_template = hp_template,
    )
    print(df_ms)
    return df_ms, df_all


# =============================================================================
# Step 2 : Feature extraction  (status / ext / label -> .npy cache)
# =============================================================================

def _extracted_cache_paths(paths, model_list):
    """Return a dict of per-model cache file paths."""
    return {
        mn: {
            key: os.path.join(paths.dataset_dir, f"cbm_{key}_{mn}.npy")
            for key in ("status", "ext", "label")
        }
        for mn in model_list
    }


def step2_extract(base_dir, model_list, hp, run_tag="seed_7"):
    from utils import Paths
    paths      = Paths.from_base(base_dir)
    paths.ensure_dirs()
    cache_map  = _extracted_cache_paths(paths, model_list)

    # All caches present — load only
    all_exist = all(
        os.path.isfile(p)
        for mn in model_list
        for p in cache_map[mn].values()
    )

    if all_exist:
        print("[Step 2] All feature caches found — loading .npy files")
        extracted = {}
        for mn in model_list:
            extracted[mn] = {
                key: np.load(cache_map[mn][key], allow_pickle=True).item()
                for key in ("status", "ext", "label")
            }
        return extracted

    print("=" * 60)
    print("Step 2 : Feature Extraction")
    print("=" * 60)

    # Extract only models with missing cache
    missing = [
        mn for mn in model_list
        if not all(os.path.isfile(p) for p in cache_map[mn].values())
    ]
    print(f"  Missing models: {missing}")

    # Extract all, then write cache
    extracted_new = extract_all_notebook(base_dir, missing, hp, run_tag=run_tag)

    # Write cache
    for mn in missing:
        for key in ("status", "ext", "label"):
            np.save(cache_map[mn][key], extracted_new[mn][key])
            print(f"  Saved: {cache_map[mn][key]}")

    # Load existing caches and merge
    extracted = {}
    for mn in model_list:
        if mn in extracted_new:
            extracted[mn] = extracted_new[mn]
        else:
            extracted[mn] = {
                key: np.load(cache_map[mn][key], allow_pickle=True).item()
                for key in ("status", "ext", "label")
            }

    return extracted


# =============================================================================
# Step 3 : Warning training (v1 + v2)
# =============================================================================

def _warning_ckpts_exist(paths, model_list, kfold_splits):
    """Return True if all fold checkpoints exist."""
    for mn in model_list:
        for fold in range(1, kfold_splits + 1):
            p = os.path.join(
                paths.warning_ckpt_dir,
                f"warning_model_{mn}_fold{fold}.pth",
            )
            if not os.path.isfile(p):
                return False
    return True


def step3_warning(base_dir, extracted, model_list, hp):
    from utils import Paths
    paths = Paths.from_base(base_dir)
    paths.ensure_dirs()

    if _warning_ckpts_exist(paths, model_list, hp.kfold_splits):
        print("[Step 3] All warning checkpoints found — skipping training")
        # Return path list only
        saved = {}
        for mn in model_list:
            saved[mn] = sorted(glob.glob(
                os.path.join(
                    paths.warning_ckpt_dir,
                    f"warning_model_{mn}_fold*.pth",
                )
            ))
        return saved

    print("=" * 60)
    print("Step 3 : CBM Warning Training (hard 3-class)")
    print("=" * 60)

    saved = train_warning_all_notebook(base_dir, extracted, model_list, hp)
    return saved


# =============================================================================
# Step 4 : Test + CBM Analysis
# =============================================================================

def step4_test(base_dir, extracted, model_list, hp):
    from utils import Paths
    paths       = Paths.from_base(base_dir)
    paths.ensure_dirs()
    all_metrics = {}

    print("=" * 60)
    print("Step 4 : Test + CBM Analysis")
    print("=" * 60)

    for model_name in model_list:
        out_dir     = os.path.join(paths.log_dir, "risk_value_results", model_name)
        done_marker = os.path.join(out_dir, "test_metrics.json")

        if os.path.isfile(done_marker):
            print(f"\n[Step 4] {model_name} — metrics found, loading {done_marker}")
            all_metrics[model_name] = _load_json(done_marker)
            continue

        print(f"\n{'─' * 40}")
        print(f"[Step 4] {model_name}")
        print("─" * 40)

        all_metrics[model_name] = generate_risk_and_report_notebook(
            base_dir, extracted, model_name, model_list, hp
        )

    return all_metrics


# =============================================================================
# Full test + CBM analysis pipeline
# =============================================================================

def generate_risk_and_report_notebook(
    base_dir,
    extracted,
    model_name,
    downstream_models,
    hp,
    fp_limit=0.01,
    thr_range=(0.05, 0.72, 0.02),
    stride_sec=5.0,
):
    from utils import Paths, seed_everything, load_vf_dataset
    seed_everything(hp.seed)
    paths  = Paths.from_base(base_dir)
    paths.ensure_dirs()
    device = torch.device(hp.device if torch.cuda.is_available() else "cpu")

    models = _load_warning_models(model_name, extracted, paths, device)

    out_dir = os.path.join(paths.log_dir, "risk_value_results", model_name)
    os.makedirs(out_dir, exist_ok=True)

    def _process(split):
        cache, curves, gts, onsets = {}, [], [], []
        st = extracted[model_name]["status"][split]
        lb = extracted[model_name]["label"][split]

        from tqdm import tqdm as _tqdm
        for fname in _tqdm(sorted(st.keys()), desc=f"risk-{split}"):
            sta   = np.asarray(st[fname])
            y     = np.asarray(lb[fname]).reshape(-1).astype(np.int64)
            rr, yal, pp = rollout_warning_risk(
                models, sta, y, device, hp.warning_window
            )

            rr_np  = np.asarray(rr, np.float32)
            pp_np  = np.asarray(pp, np.float32)
            ya_np  = np.asarray(yal, np.int64)
            curve  = moving_avg_window(rr_np, 5)

            cache[fname] = {
                "curve":      curve,
                "label":      ya_np,
                "pred_probs": pp_np,
                "risk_raw":   rr_np,
            }

            vp = np.where(ya_np == VF)[0]
            curves.append(curve)
            gts.append(int(np.any(ya_np >= VF)))
            onsets.append(int(vp[0]) if len(vp) else -1)

        return cache, curves, np.asarray(gts, np.int64), onsets

    tr_cache, tr_c, tr_g, tr_o = _process("trainData")

    best = _find_best_threshold(tr_c, tr_g, tr_o, fp_limit, thr_range, stride_sec)
    if best is None:
        raise RuntimeError("No threshold satisfies fp_limit.")

    thr = float(best["threshold"])
    print(
        f"[BEST@TRAIN]  thr={thr:.3f}  "
        f"fp={best['fp_rate']:.4f}  "
        f"tp={best['tp_rate']:.4f}  "
        f"ahead={best['avg_ahead']:.2f}min"
    )

    te_cache, te_c, te_g, te_o = _process("testData")

    spm = 60.0 / stride_sec
    tp = tn = fp = fn = 0
    ahead_l = []

    for curve, gt, onset in zip(te_c, te_g, te_o):
        hits = np.where(~np.isnan(curve) & (curve >= thr))[0]
        hit  = int(hits[0]) if len(hits) else -1

        if gt:
            if hit != -1 and hit <= onset:
                tp += 1
                ahead_l.append((onset - hit) / spm)
            else:
                fn += 1
        else:
            if hit != -1:
                fp += 1
            else:
                tn += 1

    metrics = {
        "threshold":       thr,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "acc":             (tp + tn) / max(tp + tn + fp + fn, 1),
        "sen":             tp / max(tp + fn, 1),
        "spe":             tn / max(tn + fp, 1),
        "ppv":             tp / max(tp + fp, 1),
        "f1":              (2 * tp) / max(2 * tp + fp + fn, 1),
        "avg_ahead_min":   float(np.mean(ahead_l) if ahead_l else 0.0),
        "best_on_train":   best,
    }

    with open(os.path.join(out_dir, "test_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print(
        f"[TEST]  acc={metrics['acc']:.4f}  "
        f"tp={tp}  fp={fp}  tn={tn}  fn={fn}  "
        f"ahead={metrics['avg_ahead_min']:.2f}min"
    )

    # 5-min / 15-min horizon metrics
    print("\n[Horizon Metrics]")
    df_horizon = compute_horizon_metrics(te_cache, thr, (5, 15), stride_sec)
    df_horizon.to_csv(
        os.path.join(out_dir, "horizon_metrics_5_15min.csv"),
        index=False,
    )
    print(df_horizon.to_string(index=False))

    # Indicator-based AUROC/AUPRC
    indicator_auroc = plot_indicator_auroc_auprc(
        base_dir,
        downstream_models,
        hp,
        out_dir=os.path.join(paths.log_dir, "risk_value_results"),
        split="testData",
    )

    # CBM analysis
    df_int = concept_intervention_eval(
        models, extracted, model_name, device, hp
    )
    cc = concept_completeness_eval(
        models, extracted, model_name, device, hp
    )

    df_int.to_csv(os.path.join(out_dir, "concept_intervention.csv"), index=False)

    with open(os.path.join(out_dir, "concept_completeness.json"), "w") as f:
        json.dump(cc, f, indent=2)

    plot_intervention_summary(df_int, out_dir, model_name)
    plot_completeness_summary(cc, out_dir, model_name)

    # Per-patient intervention visualisation
    raw_ds = load_vf_dataset(paths)
    plot_all_samples_intervention(
        models      = models,
        extracted   = extracted,
        model_name  = model_name,
        device      = device,
        hp          = hp,
        out_dir     = os.path.join(out_dir, "intervention_plots"),
        split       = "testData",
        raw_dataset = {"testData": raw_ds["testData"]},
    )

    # Per-patient risk curves + CSV
    from tqdm import tqdm as _tqdm
    for sn, cache, raw in [
        ("trainData", tr_cache, raw_ds["trainData"]),
        ("testData",  te_cache, raw_ds["testData"]),
    ]:
        sd = os.path.join(out_dir, sn)
        for fname, pack in _tqdm(cache.items(), desc=f"plot-{sn}"):
            pd_ = os.path.join(sd, fname)
            os.makedirs(pd_, exist_ok=True)

            plot_risk_curve(
                pack["curve"], pack["label"],
                np.asarray(raw[fname]["X"], np.float32),
                fname, sn, model_name, thr, pd_,
            )
            save_window_risk_csv(
                os.path.join(pd_, "window_risk_trace.csv"),
                fname,
                pack["risk_raw"],
                pack["curve"],
                pack["label"],
                pack["pred_probs"],
                hp.warning_window,
            )

    print(f"[DONE] {out_dir}")

    return {
        **metrics,
        "intervention":    df_int.to_dict("records"),
        "completeness":    cc,
        "indicator_auroc": indicator_auroc,
    }


# =============================================================================
# Main
# =============================================================================


# =============================================================================
# 2-stage feature extraction (moved from cbm.py)
# =============================================================================

def extract_all_notebook(base_dir, model_list, hp, run_tag="seed_7"):
    """Extract status/concept/label features from trained indicator models.

    `run_tag` must match the tag used during indicator training (default
    "seed_7", the first seed). Used only by the 2-stage pipeline.
    """
    from concepts import make_concept_labels
    seed_everything(hp.seed)
    paths       = Paths.from_base(base_dir)
    paths.ensure_dirs()
    device      = torch.device(hp.device if torch.cuda.is_available() else "cpu")
    dataset     = load_vf_dataset(paths)
    num_workers = min(hp.num_workers, os.cpu_count() or 1)
    extracted   = {}

    for model_name in model_list:
        print(f"\n[extract] {model_name}")
        model = build_backbone(model_name, 3, device)
        checkpoint_path = os.path.join(
            paths.indicator_ckpt_dir,
            f"{model_name.lower()}_status_dis_model_{run_tag}.pth",
        )
        load_weights(model, checkpoint_path, device, strict=False)
        model.eval()

        status_dict, concept_dict, label_dict = (
            {"trainData": {}, "testData": {}},
            {"trainData": {}, "testData": {}},
            {"trainData": {}, "testData": {}},
        )

        for split in ("trainData", "testData"):
            for record_name, patient in tqdm(dataset[split].items(),
                                             desc=f"{model_name}:{split}"):
                ecg_signals = np.asarray(patient["X"], dtype=np.float32).reshape(-1, 5000)
                labels      = np.asarray(patient["Y"]).flatten().astype(np.int64)

                status_dict[split][record_name] = batch_embed(
                    model, ecg_signals, hp.extract_batch_size, num_workers, device
                )
                concept_dict[split][record_name] = np.vstack(
                    [make_concept_labels(ecg_signals[t]) for t in range(len(labels))]
                )
                label_dict[split][record_name] = labels

        extracted[model_name] = {
            "status": status_dict, "ext": concept_dict, "label": label_dict
        }

        if hp.cache_intermediate:
            for key, obj in [("status", status_dict), ("ext", concept_dict),
                             ("label", label_dict)]:
                np.save(
                    os.path.join(paths.dataset_dir, f"cbm_{key}_{model_name}.npy"),
                    obj,
                )

    return extracted


# =============================================================================
# Pipeline orchestration / entry point (moved from main.py)
# =============================================================================

# ---------------------------------------------------------------------------
# Dataset step
# ---------------------------------------------------------------------------

def run_dataset(cfg: dict):
    import data as ds

    print("=" * 60)
    print("Dataset : Processing raw ECG records")
    print("=" * 60)

    ds.set_seed(7891)
    data = ds.getVFData()
    ds.save_processed_data(data, ds.OUTPUT_DIR)

    all_figures   = cfg.get("dataset", {}).get("all_figures", False)
    max_per_class = None if all_figures else 5
    ds.save_dataset_preview(data, ds.OUTPUT_DIR, max_per_class=max_per_class)

    print(f"Train records : {len(data['trainData'])}")
    print(f"Test records  : {len(data['testData'])}")
    print("Dataset step done.\n")


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def _parse_args():
    parser = argparse.ArgumentParser(description="VF/VT eCBM training pipeline")
    parser.add_argument(
        "--config",
        default=os.path.join(os.path.dirname(__file__), "config.yaml"),
        help="Path to YAML config file.",
    )
    return parser.parse_args()


def main():
    args   = _parse_args()
    cfg    = load_config(args.config)
    print(f"[config] Loaded: {args.config}")
    print(f"[config models] {cfg.get('models', {})}")

    base_dir, MODEL_LIST, seeds, hp = resolve(cfg)

    # -- optional dataset step -----------------------------------------------
    if cfg.get("dataset", {}).get("run", False):
        run_dataset(cfg)

    pipeline_mode = cfg.get("pipeline_mode", "2stage")
    print(f"[config] pipeline_mode: {pipeline_mode}")


    if pipeline_mode == "e2e":
        # ------------------------------------------------------------------ #
        # E2E mode: backbone + WarningCBM trained jointly, no embedding cache  #
        # ------------------------------------------------------------------ #
        from utils import Paths
        print("\n" + "=" * 60)
        print("E2E Pipeline: joint backbone + CBM training")
        print("=" * 60)

        paths      = Paths.from_base(base_dir)
        n_parallel = getattr(hp, "n_parallel", 1)

        if n_parallel > 1:
            # ── Parallel training: N models train simultaneously on one GPU ──
            # Each worker spawns its own subprocess, trains one model (all seeds
            # × folds sequentially inside the worker), then exits.
            # Per-fold skip logic inside train_e2e_kfold handles already-done
            # checkpoints — no need for the global _e2e_ckpts_exist check.
            #
            # Workers are spawned processes (spawn context) that load the config
            # from disk — the path must point to a real file, not a pipe/fd.
            import os as _os
            config_path = args.config
            if not _os.path.isfile(config_path):
                # Fallback: config was passed via pipe (e.g. process substitution).
                # Use the canonical config.yaml next to main.py instead.
                config_path = _os.path.join(_os.path.dirname(__file__), "config.yaml")
                print(f"[E2E] config path is not a file; falling back to {config_path}")
            print(f"\n[E2E] Parallel training: {len(MODEL_LIST)} models, "
                  f"n_parallel={n_parallel}, seeds={seeds}")
            from all_setting_test import run_training
            run_training(MODEL_LIST, config_path, seeds, hp.warning_epochs, n_parallel)
            print("\n[E2E] Parallel training complete.")
        else:
            # ── Sequential fallback (n_parallel=1 or not set) ────────────────
            if _e2e_ckpts_exist(paths, MODEL_LIST, hp.kfold_splits, seeds=seeds):
                print(f"[E2E] All checkpoints found for seeds={seeds} — skipping training")
            else:
                for s in seeds:
                    import types as _t
                    hp_s      = _t.SimpleNamespace(**vars(hp))
                    hp_s.seed = s
                    print(f"\n[E2E] Training seed={s}")
                    step1_e2e(base_dir, MODEL_LIST, hp_s)
                print("\n[E2E] Training complete.")

        all_metrics = step4_test_e2e(base_dir, MODEL_LIST, hp, seeds=seeds)

    else:
        # ------------------------------------------------------------------ #
        # 2-Stage mode (default): Indicator → cache → WarningCBM             #
        # ------------------------------------------------------------------ #
        canonical_tag = f"seed_{seeds[0]}"

        # -- Step 1 : Indicator training (one run per seed) ------------------
        df_ms, _ = step1_indicator(base_dir, MODEL_LIST, seeds, hp)
        print("\n[Step 1 Result]")
        print(df_ms)

        # -- Step 2 : Feature extraction (uses canonical seed checkpoint) ----
        extracted = step2_extract(base_dir, MODEL_LIST, hp, run_tag=canonical_tag)
        print("\n[Step 2] Extraction complete")

        # -- Step 3 : Warning training ---------------------------------------
        step3_warning(base_dir, extracted, MODEL_LIST, hp)
        print("\n[Step 3] Warning training complete")

        # -- Step 4 : Test + CBM analysis + plots ----------------------------
        all_metrics = step4_test(base_dir, extracted, MODEL_LIST, hp)

    # -- Final summary -------------------------------------------------------
    skip_keys = {
        "intervention",
        "completeness", "best_on_train", "indicator_auroc",
    }
    summary = {
        m: {k: v for k, v in met.items() if k not in skip_keys}
        for m, met in all_metrics.items()
    }
    print("\n" + "=" * 60)
    print("Final Summary")
    print("=" * 60)
    print(pd.DataFrame(summary).T.to_string())


if __name__ == "__main__":
    main()
