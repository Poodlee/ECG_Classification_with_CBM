"""evaluate.py — performance metrics, prediction export, and results tables.

Pure evaluation layer: depends only on utils + concepts (and model OUTPUTS
passed in by the caller), never on analysis.py or train.py — so it sits cleanly
below the interpretability/figure layer.

Contents
--------
  • Per-class + macro metrics : accuracy, sensitivity, specificity, PPV, F1,
    AUROC, AUPRC  (multiclass_metrics, sen_spe_ppv, indicator_eval)
  • Model-output collection   : collect_outputs (ensemble ĉ / class-probs),
    gt_concept_labels (rule-based GT concepts per split)
  • Class-center helper        : compute_class_centers
  • Results tables             : table_baselines, table_baselines_multiseed
    → table_baselines.csv / table_baselines_mean_std.csv
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score, average_precision_score,
    multilabel_confusion_matrix, matthews_corrcoef,
)

from concepts import CONCEPT_NAMES, NUM_CONCEPTS, VF, make_concept_labels
from utils import MODEL_DISPLAY, model_forward_logits

_CLASS_NAMES = ["Normal", "Pre-VF", "VF"]
_GT_CONCEPT_CACHE = {}  # per-split GT concept-label cache (reused across figures)



# === metric helpers (from analysis.py) ===

def _sen_spe_ppv(y_true, y_pred):
    mcm = multilabel_confusion_matrix(y_true, y_pred)
    tn  = mcm[:, 0, 0].astype(float)
    fp  = mcm[:, 0, 1].astype(float)
    fn  = mcm[:, 1, 0].astype(float)
    tp  = mcm[:, 1, 1].astype(float)

    sen = float(np.mean(tp / (tp + fn + 1e-9)))
    spe = float(np.mean(tn / (tn + fp + 1e-9)))
    ppv = float(np.mean(tp / (tp + fp + 1e-9)))

    return sen, spe, ppv


@torch.no_grad()
def indicator_eval(m, loader, device):
    m.eval()
    trues, preds, logits_all = [], [], []

    for x, y in loader:
        x   = x.to(device)
        y   = y.to(device).view(-1)
        lg  = m.classify(x) if hasattr(m, "classify") else m(x)

        preds.extend(torch.argmax(lg, 1).cpu().tolist())
        trues.extend(y.cpu().tolist())
        logits_all.append(lg.detach().cpu().numpy())

    acc = accuracy_score(trues, preds)
    mcc = matthews_corrcoef(trues, preds) if len(set(trues)) > 1 else 0.0
    f1m = f1_score(trues, preds, average="macro") if len(set(trues)) > 1 else 0.0
    sen, spe, ppv = _sen_spe_ppv(trues, preds)

    logits_np = np.concatenate(logits_all, 0)
    aucs = [
        roc_auc_score(
            (np.array(trues) == c).astype(int),
            logits_np[:, c],
        )
        for c in range(logits_np.shape[1])
        if len(np.unique(np.array(trues) == c)) > 1
    ]

    return {
        "acc": acc * 100,
        "sen": sen * 100,
        "spe": spe * 100,
        "ppv": ppv * 100,
        "f1":  f1m * 100,
        "mcc": mcc * 100,
        "auc": float(np.mean(aucs) * 100) if aucs else float("nan"),
    }


@torch.no_grad()
def compute_class_centers(m, loader, device, num_classes=3):
    m.eval()
    embs, lbls = [], []

    for x, y in loader:
        embs.append(m.getEmbedding(x.to(device)).cpu())
        lbls.append(y.cpu().view(-1))

    embs = torch.cat(embs)
    lbls = torch.cat(lbls)
    D    = embs.shape[1]

    return torch.stack([
        embs[lbls == c].mean(0) if (lbls == c).any() else torch.zeros(D)
        for c in range(num_classes)
    ])



# === model-output collection + tables (from write_figure.py) ===

@torch.no_grad()
def _collect_outputs(models, raw_ds, split, device):
    """Ensemble-mean concept & class probabilities over all windows in a split.

    Returns
    -------
    concept_probs : (N, C) float32, or None if model has no concept head
    class_probs   : (N, 3) float32
    labels        : (N,)   int64
    rec_ids       : (N,)   int64
    """
    rec_names    = sorted(raw_ds[split].keys())
    has_concepts = getattr(models[0], "has_concepts", True)

    labels  = np.concatenate([np.asarray(raw_ds[split][f]["Y"]).ravel()
                               for f in rec_names]).astype(np.int64)
    rec_ids = np.concatenate([np.full(len(raw_ds[split][f]["Y"]), i)
                               for i, f in enumerate(rec_names)]).astype(np.int64)

    cp_sum, clsp_sum = None, None
    for m in models:
        cp_parts, clsp_parts = [], []
        for fname in rec_names:
            X   = np.asarray(raw_ds[split][fname]["X"], np.float32).reshape(-1, 5000)
            emb = m.getEmbedding(torch.from_numpy(X).to(device))   # (T, D)
            out, clo = m.cbm(emb.unsqueeze(1))                     # T=1 sequence
            clsp_parts.append(F.softmax(out, -1).cpu().numpy())
            if has_concepts and clo is not None:
                tau = getattr(m.cbm, "tau", 1.0)                   # temperature-scaled
                cp_parts.append(torch.sigmoid(clo / tau).squeeze(1).cpu().numpy())
        clsp_sum = (np.concatenate(clsp_parts)
                    if clsp_sum is None
                    else clsp_sum + np.concatenate(clsp_parts))
        if has_concepts:
            cp_sum = (np.concatenate(cp_parts)
                      if cp_sum is None
                      else cp_sum + np.concatenate(cp_parts))

    # BUG-FIX: when has_concepts=True but all clo returned None (misconfigured
    # head), cp_sum stays None → None/N would crash. Return None explicitly.
    cp_out = None
    if has_concepts:
        if cp_sum is not None:
            cp_out = cp_sum / len(models)
        else:
            import warnings
            warnings.warn(
                f"[_collect_outputs] has_concepts=True but no concept logits "
                f"were collected for split={split}. Returning cp=None.",
                RuntimeWarning, stacklevel=2,
            )
    return (cp_out, clsp_sum / len(models), labels, rec_ids)


def _gt_concepts_for_split(raw_ds, split):
    """(N, C) GT concept-label matrix in the SAME window order as
    _collect_outputs (sorted record names, one row per window).

    Cached per split so concept-accuracy and prevalence reuse one computation.
    """
    if split in _GT_CONCEPT_CACHE:
        return _GT_CONCEPT_CACHE[split]
    from concepts import make_concept_labels
    rec_names = sorted(raw_ds[split].keys())
    rows, recs = [], []
    for i, f in enumerate(rec_names):
        X = np.asarray(raw_ds[split][f]["X"], np.float32).reshape(-1, 5000)
        rows.append(np.vstack([make_concept_labels(X[t]) for t in range(len(X))]))
        recs.append(np.full(len(X), i))
    gt = np.vstack(rows).astype(np.float32)
    _GT_CONCEPT_CACHE[split] = gt
    return gt


def _multiclass_metrics(name, labels, class_probs):
    
    """Per-class + macro metrics for a 3-class (Normal / Pre-VF / VF) problem.
 
    Parameters
    ----------
    labels      : (N,) int  — ground-truth class index (0/1/2)
    class_probs : (N, 3)    — softmax probabilities
 
    Metrics per class
    -----------------
    sensitivity (recall), specificity, ppv (precision), f1, auroc, auprc, n_pos
 
    Macro = unweighted mean across the three classes.
    Overall accuracy is also reported.
    """
    pred = class_probs.argmax(axis=1)
    n    = len(labels)
    row  = {"model": name, "n": n,
            "accuracy": round(float((pred == labels).mean()), 4)}
 
    sens_list, spec_list, ppv_list, f1_list, auroc_list, auprc_list = [], [], [], [], [], []
 
    for k, cls in enumerate(_CLASS_NAMES):
        y_bin  = (labels == k).astype(int)
        p_bin  = class_probs[:, k]
        p_pred = (pred == k).astype(int)
 
        tp = int(((p_pred == 1) & (y_bin == 1)).sum())
        fp = int(((p_pred == 1) & (y_bin == 0)).sum())
        tn = int(((p_pred == 0) & (y_bin == 0)).sum())
        fn = int(((p_pred == 0) & (y_bin == 1)).sum())
 
        sen   = tp / max(tp + fn, 1)
        spec  = tn / max(tn + fp, 1)
        ppv   = tp / max(tp + fp, 1)
        f1    = 2 * tp / max(2 * tp + fp + fn, 1)
        auroc = float(roc_auc_score(y_bin, p_bin)) if len(np.unique(y_bin)) > 1 else float("nan")
        auprc = float(average_precision_score(y_bin, p_bin)) if len(np.unique(y_bin)) > 1 else float("nan")
 
        prefix = cls.lower().replace("-", "_")   # normal / pre_vf / vf
        row[f"{prefix}_sen"]   = round(sen,   4)
        row[f"{prefix}_spec"]  = round(spec,  4)
        row[f"{prefix}_ppv"]   = round(ppv,   4)
        row[f"{prefix}_f1"]    = round(f1,    4)
        row[f"{prefix}_auroc"] = round(auroc, 4)
        row[f"{prefix}_auprc"] = round(auprc, 4)
        row[f"{prefix}_n_pos"] = int(y_bin.sum())
 
        sens_list.append(sen); spec_list.append(spec); ppv_list.append(ppv)
        f1_list.append(f1);   auroc_list.append(auroc); auprc_list.append(auprc)
 
    row["macro_sen"]   = round(float(np.nanmean(sens_list)),  4)
    row["macro_spec"]  = round(float(np.nanmean(spec_list)),  4)
    row["macro_ppv"]   = round(float(np.nanmean(ppv_list)),   4)
    row["macro_f1"]    = round(float(np.nanmean(f1_list)),    4)
    row["macro_auroc"] = round(float(np.nanmean(auroc_list)), 4)
    row["macro_auprc"] = round(float(np.nanmean(auprc_list)), 4)
    return row


@torch.no_grad()
def table_baselines(cache, raw_ds, out_csv, split="testData"):
    """3-class (Normal / Pre-VF / VF) metrics: per-class + macro.

    Deep model ensembles come from cache.  A concept-only multinomial
    logistic regression (trained on rule-based concept labels) is added
    as an interpretable baseline.
    """
    from sklearn.linear_model import LogisticRegression
    from concepts import make_concept_labels

    # deep models — use full 3-class softmax probs
    rows = [_multiclass_metrics(mn, labels, clsp)
            for mn, (_, clsp, labels, _) in cache.items()]

    # concept-only multinomial logistic regression baseline
    def _concept_matrix(sp):
        Xc, yy = [], []
        for fname in sorted(raw_ds[sp].keys()):
            X = np.asarray(raw_ds[sp][fname]["X"], np.float32).reshape(-1, 5000)
            Y = np.asarray(raw_ds[sp][fname]["Y"]).ravel().astype(np.int64)
            Xc.append(np.vstack([make_concept_labels(X[t]) for t in range(len(Y))]))
            yy.append(Y)
        return np.concatenate(Xc), np.concatenate(yy)

    Xtr, ytr = _concept_matrix("trainData")
    Xte, yte = _concept_matrix(split)
    if len(np.unique(ytr)) == 3:
        lr = LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            solver="lbfgs"
        )
        lr.fit(Xtr, ytr)
        lr_probs = lr.predict_proba(Xte)          # (N, 3), columns ordered by lr.classes_
        
        # align columns to [Normal=0, Pre-VF=1, VF=2]
        col_order = [np.where(lr.classes_ == k)[0][0] for k in range(3)]
        rows.append(_multiclass_metrics("concept_only_logreg", yte,
                                        lr_probs[:, col_order]))
 
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"[table] baselines -> {out_csv}")
    print(df.to_string(index=False))
    
    # ── confusion matrix heatmap, one panel per model ────────────────────
    all_entries = list(cache.items())
    if len(np.unique(ytr)) == 3:
        all_entries.append(("concept_only_logreg",
                             (None, lr_probs[:, col_order], yte, None)))
 
    n_models = len(all_entries)
    fig, axes = plt.subplots(1, n_models,
                             figsize=(4.2 * n_models, 4.0), dpi=160,
                             squeeze=False)
    for ax, (mn, (_, clsp, labels, _)) in zip(axes[0], all_entries):
        pred   = clsp.argmax(axis=1)
        cm     = np.zeros((3, 3), dtype=int)
        for t, p in zip(labels, pred):
            cm[t, p] += 1
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)
 
        im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(3)); ax.set_xticklabels(_CLASS_NAMES, fontsize=9)
        ax.set_yticks(range(3)); ax.set_yticklabels(_CLASS_NAMES, fontsize=9)
        ax.set_xlabel("Predicted", fontsize=9)
        ax.set_ylabel("True", fontsize=9)
        ax.set_title(MODEL_DISPLAY.get(mn.lower(), mn), fontsize=10, fontweight="bold")
        for r in range(3):
            for c in range(3):
                ax.text(c, r, f"{cm_norm[r,c]:.2f}\n({cm[r,c]})",
                        ha="center", va="center", fontsize=8,
                        color="white" if cm_norm[r, c] > 0.6 else "black")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
 
    fig.suptitle("Confusion matrix (row-normalised)", fontweight="bold", fontsize=11)
    fig.tight_layout()
    cm_path = out_csv.replace(".csv", "_confusion_matrix.png")
    fig.savefig(cm_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] confusion matrix heatmap -> {cm_path}")

    
    return df


@torch.no_grad()
def table_baselines_multiseed(seed_caches, raw_ds, out_csv,
                              split="testData", model_order=None):
    """Aggregate per-class / macro metrics across seeds → mean ± std table.

    Parameters
    ----------
    seed_caches : dict[int, dict[model_name -> cache_tuple]]
        One cache dict per seed (output of _collect_outputs per model).
    model_order : list[str] | None
        Row order for the output table (config model list). Appends
        concept_only_logreg at the end.

    Writes two CSVs:
      out_csv                       — mean ± std formatted strings ("0.842 ± 0.011")
      out_csv[:-4]_raw.csv          — raw per-seed values (long format)
    """
    from sklearn.linear_model import LogisticRegression
    from concepts import make_concept_labels

    seeds = sorted(seed_caches.keys())

    # ── concept-only logistic regression (seed-independent, fit once) ─────────
    def _concept_matrix(sp):
        Xc, yy = [], []
        for fname in sorted(raw_ds[sp].keys()):
            X = np.asarray(raw_ds[sp][fname]["X"], np.float32).reshape(-1, 5000)
            Y = np.asarray(raw_ds[sp][fname]["Y"]).ravel().astype(np.int64)
            Xc.append(np.vstack([make_concept_labels(X[t]) for t in range(len(Y))]))
            yy.append(Y)
        return np.concatenate(Xc), np.concatenate(yy)

    logreg_row = None
    Xtr, ytr = _concept_matrix("trainData")
    Xte, yte = _concept_matrix(split)
    if len(np.unique(ytr)) == 3:
        lr = LogisticRegression(max_iter=1000, class_weight="balanced", solver="lbfgs")
        lr.fit(Xtr, ytr)
        col_order = [np.where(lr.classes_ == k)[0][0] for k in range(3)]
        lr_probs  = lr.predict_proba(Xte)[:, col_order]
        logreg_row = _multiclass_metrics("concept_only_logreg", yte, lr_probs)

    # ── per-seed metric rows for every model ──────────────────────────────────
    # raw_rows[model_name] = list of metric dicts (one per seed)
    raw_rows = {}
    for seed in seeds:
        for mn, (_, clsp, labels, _) in seed_caches[seed].items():
            raw_rows.setdefault(mn, []).append(
                {**_multiclass_metrics(mn, labels, clsp), "seed": seed}
            )

    # ── Paper-ready column order ──────────────────────────────────────────────
    # 1) macro block, 2) Normal, 3) Pre-VF, 4) VF
    macro_cols = ["accuracy", "macro_sen", "macro_spec", "macro_ppv",
                  "macro_f1", "macro_auroc", "macro_auprc"]
    per_class  = []
    for pfx in ("normal", "pre_vf", "vf"):
        per_class += [f"{pfx}_sen", f"{pfx}_spec", f"{pfx}_ppv",
                      f"{pfx}_f1", f"{pfx}_auroc", f"{pfx}_auprc"]
    ordered_cols = macro_cols + per_class

    # nice display headers
    _disp = {
        "accuracy": "Accuracy",
        "macro_sen": "Macro Sensitivity", "macro_spec": "Macro Specificity",
        "macro_ppv": "Macro PPV", "macro_f1": "Macro F1",
        "macro_auroc": "Macro AUROC", "macro_auprc": "Macro AUPRC",
    }
    for pfx, lab in (("normal", "Normal"), ("pre_vf", "Pre-VF"), ("vf", "VF")):
        for met, ml in (("sen", "Sen"), ("spec", "Spec"), ("ppv", "PPV"),
                        ("f1", "F1"), ("auroc", "AUROC"), ("auprc", "AUPRC")):
            _disp[f"{pfx}_{met}"] = f"{lab} {ml}"

    order = model_order if model_order else list(raw_rows.keys())

    def _fmt(mean, std):
        return f"{mean:.4f} ± {std:.4f}" if std > 0 else f"{mean:.4f}"

    # ── build mean ± std (single column) + raw long table ─────────────────────
    fmt_rows, raw_long = [], []
    for mn in order:
        if mn not in raw_rows:
            continue
        seed_dicts = raw_rows[mn]
        row = {"Model": MODEL_DISPLAY.get(mn.lower(), mn), "n_seeds": len(seed_dicts)}
        for col in ordered_cols:
            if col not in seed_dicts[0]:
                continue
            vals = np.array([d[col] for d in seed_dicts], dtype=float)
            row[_disp[col]] = _fmt(float(np.nanmean(vals)), float(np.nanstd(vals)))
        fmt_rows.append(row)
        raw_long.extend(seed_dicts)

    # concept_only_logreg (single run, std=0)
    if logreg_row is not None:
        row = {"Model": "Concept-Only LogReg", "n_seeds": 1}
        for col in ordered_cols:
            if col in logreg_row:
                row[_disp[col]] = _fmt(float(logreg_row[col]), 0.0)
        fmt_rows.append(row)
        raw_long.append({**logreg_row, "seed": -1})

    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    # enforce column order: Model, n_seeds, then ordered display names
    col_seq = ["Model", "n_seeds"] + [_disp[c] for c in ordered_cols]
    df_fmt  = pd.DataFrame(fmt_rows).reindex(columns=col_seq)
    df_fmt.to_csv(out_csv, index=False)
    pd.DataFrame(raw_long).to_csv(out_csv.replace(".csv", "_raw.csv"), index=False)

    print(f"[table] baselines (mean±std over {len(seeds)} seeds) -> {out_csv}")
    key = ["Model", "Accuracy", "Macro F1", "Macro AUROC", "Macro AUPRC"]
    print(df_fmt[[c for c in key if c in df_fmt.columns]].to_string(index=False))
    return df_fmt


