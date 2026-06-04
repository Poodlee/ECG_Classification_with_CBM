import numpy as np
import torch
import torch.nn.functional as F
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    matthews_corrcoef,
    multilabel_confusion_matrix,
    roc_auc_score,
)

from concepts import CONCEPT_NAMES, NUM_CONCEPTS, VF, PRE_VF, NORMAL

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    average_precision_score,
    auc as sk_auc,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.scale as mscale
import matplotlib.transforms as mtransforms
from matplotlib.patches import Patch
from matplotlib.ticker import FixedFormatter, FixedLocator
from tqdm import tqdm

from concepts import (
    CONCEPT_NAMES, NUM_CONCEPTS, VF_CONCEPT_IDX,
    _CONCEPT_RATIONALE,
    NORMAL, PRE_VF, VF,
)


# =============================================================================
# Indicator evaluation helpers
# =============================================================================







# =============================================================================
# Risk rollout (v1 soft risk)
# =============================================================================

@torch.no_grad()
def rollout_warning_risk(models, status, label, device, win, pre_vf_weight=0.5):
    # Risk score = P(VF) + pre_vf_weight × P(Pre-VF).
    # This is a WEIGHTED SUM, not a probability — values in [0, 1 + pre_vf_weight].
    # With pre_vf_weight=0.5 the range is [0, 1.5]; thresholds calibrated on
    # training data via _find_best_threshold and do not require score ∈ [0,1].
    status = np.asarray(status, np.float32)
    label  = np.asarray(label).reshape(-1).astype(np.int64)
    T      = len(label)

    risks, labels, probs = [], [], []

    for t in range(T):
        labels.append(int(label[t]))

        if t < win - 1:
            probs.append([np.nan] * 3)
            risks.append(np.nan)
            continue

        sta_w = torch.from_numpy(
            status[t - win + 1 : t + 1]
        ).unsqueeze(0).to(device)

        ps = [
            F.softmax(m(sta_w)[0], -1).cpu().numpy().reshape(3)
            for m in models
        ]
        p = np.mean(np.stack(ps), 0)
        probs.append(p.tolist())
        risks.append(float(p[2] + pre_vf_weight * p[1]))

    return risks, labels, probs


@torch.no_grad()
def rollout_warning_risk_e2e(models, X_raw, label, device, win, pre_vf_weight=0.5):
    """E2E counterpart of rollout_warning_risk.
    Risk score = P(VF) + pre_vf_weight × P(Pre-VF) ∈ [0, 1.5], not a probability.

    Each model is a full E2EWarningCBM (backbone + cbm), so the embedding is
    computed per-model from raw ECG rather than read from a shared status cache.

    Parameters
    ----------
    models : list[E2EWarningCBM]
    X_raw  : (T, 5000) raw ECG windows in temporal order
    label  : (T,) class labels
    win    : sliding-window length for the EMA rollout (same as 2-stage)

    Returns risks, labels, probs aligned per timestep (NaN for t < win-1).
    """
    X_raw = np.asarray(X_raw, np.float32).reshape(-1, 5000)
    label = np.asarray(label).reshape(-1).astype(np.int64)
    T     = len(label)

    # Pre-compute each model's full embedding sequence once.
    Xt       = torch.from_numpy(X_raw).float().to(device)
    emb_seqs = [m.getEmbedding(Xt) for m in models]   # each (T, D)

    risks, labels, probs = [], [], []
    for t in range(T):
        labels.append(int(label[t]))
        if t < win - 1:
            probs.append([np.nan] * 3)
            risks.append(np.nan)
            continue

        ps = []
        for m, emb in zip(models, emb_seqs):
            w = emb[t - win + 1 : t + 1].unsqueeze(0)   # (1, win, D)
            ps.append(F.softmax(m.cbm(w)[0], -1).cpu().numpy().reshape(3))
        p = np.mean(np.stack(ps), 0)
        probs.append(p.tolist())
        risks.append(float(p[2] + pre_vf_weight * p[1]))

    return risks, labels, probs


# =============================================================================
# Concept intervention evaluation — population-level summary
# =============================================================================

@torch.no_grad()
def _embed_windows_per_model(models, raw_ds, split, win, device):
    """Build per-model embedding windows for E2E concept analysis.

    Because each E2E fold model owns its backbone, there is no shared status
    cache.  We embed the raw ECG once per model and slide `win`-length windows,
    keeping concept/label windows (model-independent) shared.

    Returns
    -------
    sta_per_model : list[np.ndarray (N, win, D)]  — one per model
    con_t         : torch.FloatTensor (N, win, C)
    true_np       : np.ndarray (N,)               — 1 if VF within next ~4 steps
    """
    from concepts import make_concept_labels

    rec_data = []   # (X, Y, ext) per record
    con_wins, true_risks = [], []

    for fname in sorted(raw_ds[split].keys()):
        X   = np.asarray(raw_ds[split][fname]["X"], np.float32).reshape(-1, 5000)
        Y   = np.asarray(raw_ds[split][fname]["Y"]).reshape(-1).astype(np.int64)
        ext = np.vstack([make_concept_labels(X[t]) for t in range(len(Y))])
        rec_data.append((X, Y, ext))
        T = len(Y)
        for t in range(win - 1, T):
            con_wins.append(ext[t - win + 1 : t + 1])
            true_risks.append(1 if np.any(Y[t : min(t + 4, T)] >= VF) else 0)

    con_t   = torch.from_numpy(np.stack(con_wins).astype(np.float32))
    true_np = np.asarray(true_risks)

    sta_per_model = []
    for m in models:
        wins = []
        for X, Y, _ in rec_data:
            emb = m.getEmbedding(
                torch.from_numpy(X).float().to(device)
            ).cpu().numpy()                       # (T, D)
            T = len(Y)
            for t in range(win - 1, T):
                wins.append(emb[t - win + 1 : t + 1])
        sta_per_model.append(np.stack(wins).astype(np.float32))

    return sta_per_model, con_t, true_np


@torch.no_grad()
def concept_intervention_eval_e2e(
    models, raw_ds, model_name, device, hp, split="testData",
):
    """Ensemble concept intervention for E2E models (prob-level averaging)."""
    print(f"\n[CBM-E2E] Concept Intervention — {model_name} / {split}")
    win = hp.warning_window
    sta_pm, con_t, true_np = _embed_windows_per_model(models, raw_ds, split, win, device)
    N, BS = len(true_np), 256

    def _score(cidx=None):
        acc = np.zeros(N, np.float32)
        for j, m in enumerate(models):
            sta_j = sta_pm[j]
            parts = []
            for i in range(0, N, BS):
                sb = torch.from_numpy(sta_j[i : i + BS]).to(device)
                if cidx is None:
                    parts.append(F.softmax(m.cbm(sb)[0], -1).cpu().numpy()[:, 2])
                else:
                    gb = con_t[i : i + BS].to(device)
                    parts.append(
                        F.softmax(
                            m.cbm.forward_with_intervention(sb, cidx, gb), -1
                        ).cpu().numpy()[:, 2]
                    )
            acc += np.concatenate(parts)
        return acc / len(models)

    base_p   = _score()
    base_acc = float(((base_p >= 0.5).astype(int) == true_np).mean())
    rows     = []

    for ci, cname in enumerate(CONCEPT_NAMES):
        int_p   = _score([ci])
        int_acc = float(((int_p >= 0.5).astype(int) == true_np).mean())
        delta   = int_acc - base_acc
        rows.append({
            "concept":         cname,
            "base_risk_acc":   round(base_acc * 100, 2),
            "intervened_acc":  round(int_acc * 100,  2),
            "delta_acc_pp":    round(delta * 100,    2),
            "relative_gain_%": round(delta / max(1 - base_acc, 1e-6) * 100, 2),
        })
        print(f"  {cname:<28s}  delta={delta * 100:+.2f} pp")

    return pd.DataFrame(rows).sort_values("delta_acc_pp", ascending=False)


@torch.no_grad()
def concept_completeness_eval_e2e(
    models, raw_ds, model_name, device, hp, split="testData",
):
    """Ensemble concept completeness for E2E models (prob-level averaging)."""
    print(f"\n[CBM-E2E] Concept Completeness — {model_name} / {split}")
    win = hp.warning_window
    sta_pm, con_t, true_np = _embed_windows_per_model(models, raw_ds, split, win, device)
    if len(true_np) == 0:
        return {}
    N, BS = len(true_np), 256
    M = len(models)

    full_scores = np.zeros(N, np.float32)
    gt_scores   = np.zeros(N, np.float32)
    cp_pred_sum = None

    for j, m in enumerate(models):
        sta_j = sta_pm[j]
        f_parts, c_parts, g_parts = [], [], []
        for i in range(0, N, BS):
            sb = torch.from_numpy(sta_j[i : i + BS]).to(device)
            cb = con_t[i : i + BS].to(device)
            rlo, clo = m.cbm(sb)
            f_parts.append(F.softmax(rlo, -1).cpu().numpy()[:, 2])
            c_parts.append(torch.sigmoid(clo).cpu().numpy())
            g_parts.append(
                F.softmax(m.cbm.forward_from_concepts(cb), -1).cpu().numpy()[:, 2]
            )
        full_scores += np.concatenate(f_parts)
        gt_scores   += np.concatenate(g_parts)
        cp_j = np.concatenate(c_parts, 0)
        cp_pred_sum = cp_j if cp_pred_sum is None else cp_pred_sum + cp_j

    full_scores /= M
    gt_scores   /= M
    cp_pred_all  = cp_pred_sum / M

    full_auc = (roc_auc_score(true_np, full_scores)
                if len(np.unique(true_np)) > 1 else float("nan"))
    concept_auc = (roc_auc_score(true_np, gt_scores)
                   if len(np.unique(true_np)) > 1 else float("nan"))

    cp_last = cp_pred_all[:, -1, :]
    cg_last = con_t[:, -1, :].numpy()
    per_auc = {
        CONCEPT_NAMES[ci]: (
            round(float(roc_auc_score(cg_last[:, ci], cp_last[:, ci])) * 100, 2)
            if len(np.unique(cg_last[:, ci])) > 1 else float("nan")
        )
        for ci in range(NUM_CONCEPTS)
    }

    result = {
        "full_auc_pct":         round(full_auc    * 100, 2),
        "concept_auc_pct":      round(concept_auc * 100, 2),
        "completeness":         round(concept_auc / (full_auc + 1e-9), 4),
        "per_concept_pred_auc": per_auc,
    }
    print(
        f"  Full AUC={result['full_auc_pct']:.2f}%  "
        f"GT-concept AUC={result['concept_auc_pct']:.2f}%  "
        f"completeness={result['completeness']:.4f}"
    )
    return result


@torch.no_grad()
def concept_intervention_eval(
    models,
    extracted,
    model_name,
    device,
    hp,
    split="testData",
):
    print(f"\n[CBM] Concept Intervention — {model_name} / {split}")

    st  = extracted[model_name]["status"][split]
    et  = extracted[model_name]["ext"][split]
    lb  = extracted[model_name]["label"][split]
    win = hp.warning_window

    sta_wins, con_wins, true_risks = [], [], []

    for fname in sorted(st.keys()):
        sta = np.asarray(st[fname], np.float32)
        con = np.asarray(et[fname], np.float32)
        lab = np.asarray(lb[fname], np.int64)
        T   = len(lab)

        for t in range(win - 1, T):
            sta_wins.append(sta[t - win + 1 : t + 1])
            con_wins.append(con[t - win + 1 : t + 1])
            true_risks.append(
                1 if np.any(lab[t : min(t + 4, T)] >= VF) else 0
            )

    sta_t   = torch.from_numpy(np.stack(sta_wins)).float()
    con_t   = torch.from_numpy(np.stack(con_wins)).float()
    true_np = np.asarray(true_risks)
    BS      = 256

    def _score(sta_b, cidx=None, gt_b=None):
        scores = []
        for i in range(0, len(sta_b), BS):
            sb = sta_b[i : i + BS].to(device)

            if cidx is None:
                ps = [
                    F.softmax(m(sb)[0], -1).cpu().numpy()[:, 2]
                    for m in models
                ]
            else:
                gb = gt_b[i : i + BS].to(device)
                ps = [
                    F.softmax(
                        m.forward_with_intervention(sb, cidx, gb), -1
                    ).cpu().numpy()[:, 2]
                    for m in models
                ]

            scores.append(np.mean(np.stack(ps), 0))

        return np.concatenate(scores)

    base_p   = _score(sta_t)
    base_acc = float(((base_p >= 0.5).astype(int) == true_np).mean())
    rows     = []

    for ci, cname in enumerate(CONCEPT_NAMES):
        int_p   = _score(sta_t, [ci], con_t)
        int_acc = float(((int_p >= 0.5).astype(int) == true_np).mean())
        delta   = int_acc - base_acc

        rows.append({
            "concept":          cname,
            "base_risk_acc":    round(base_acc * 100, 2),
            "intervened_acc":   round(int_acc * 100,  2),
            "delta_acc_pp":     round(delta * 100,    2),
            "relative_gain_%":  round(delta / max(1 - base_acc, 1e-6) * 100, 2),
        })
        print(f"  {cname:<28s}  delta={delta * 100:+.2f} pp")

    return pd.DataFrame(rows).sort_values("delta_acc_pp", ascending=False)


# =============================================================================
# Concept completeness evaluation
# =============================================================================

@torch.no_grad()
def concept_completeness_eval(
    models,
    extracted,
    model_name,
    device,
    hp,
    split="testData",
):
    print(f"\n[CBM] Concept Completeness — {model_name} / {split}")

    st  = extracted[model_name]["status"][split]
    et  = extracted[model_name]["ext"][split]
    lb  = extracted[model_name]["label"][split]
    win = hp.warning_window

    sta_wins, con_wins, true_risks = [], [], []

    for fname in sorted(st.keys()):
        sta = np.asarray(st[fname], np.float32)
        con = np.asarray(et[fname], np.float32)
        lab = np.asarray(lb[fname], np.int64)
        T   = len(lab)

        for t in range(win - 1, T):
            sta_wins.append(sta[t - win + 1 : t + 1])
            con_wins.append(con[t - win + 1 : t + 1])
            true_risks.append(
                1 if np.any(lab[t : min(t + 4, T)] >= VF) else 0
            )

    if not sta_wins:
        return {}

    sta_t   = torch.from_numpy(np.stack(sta_wins)).float()
    con_t   = torch.from_numpy(np.stack(con_wins)).float()
    true_np = np.asarray(true_risks)
    BS      = 256

    full_scores, cp_pred_all = [], []

    for i in range(0, len(sta_t), BS):
        sb = sta_t[i : i + BS].to(device)
        ps, cp = [], []

        for m in models:
            rlo, clo = m(sb)
            ps.append(F.softmax(rlo, -1).cpu().numpy()[:, 2])
            cp.append(torch.sigmoid(clo).cpu().numpy())

        full_scores.append(np.mean(np.stack(ps), 0))
        cp_pred_all.append(np.mean(np.stack(cp), 0))

    full_scores = np.concatenate(full_scores)
    cp_pred_all = np.concatenate(cp_pred_all, 0)

    gt_scores = []
    for i in range(0, len(con_t), BS):
        cb = con_t[i : i + BS].to(device)
        gt_scores.append(
            np.mean(
                np.stack([
                    F.softmax(m.forward_from_concepts(cb), -1).cpu().numpy()[:, 2]
                    for m in models
                ]),
                0,
            )
        )

    gt_scores = np.concatenate(gt_scores)

    full_auc = (
        roc_auc_score(true_np, full_scores)
        if len(np.unique(true_np)) > 1
        else float("nan")
    )
    concept_auc = (
        roc_auc_score(true_np, gt_scores)
        if len(np.unique(true_np)) > 1
        else float("nan")
    )

    cp_last = cp_pred_all[:, -1, :]
    cg_last = con_t[:, -1, :].numpy()

    per_auc = {
        CONCEPT_NAMES[ci]: (
            round(
                float(roc_auc_score(cg_last[:, ci], cp_last[:, ci])) * 100, 2
            )
            if len(np.unique(cg_last[:, ci])) > 1
            else float("nan")
        )
        for ci in range(NUM_CONCEPTS)
    }

    result = {
        "full_auc_pct":        round(full_auc    * 100, 2),
        "concept_auc_pct":     round(concept_auc * 100, 2),
        "completeness":        round(concept_auc / (full_auc + 1e-9), 4),
        "per_concept_pred_auc": per_auc,
    }

    print(
        f"  Full AUC={result['full_auc_pct']:.2f}%  "
        f"GT-concept AUC={result['concept_auc_pct']:.2f}%  "
        f"completeness={result['completeness']:.4f}"
    )

    return result


# =============================================================================
# Horizon metrics (5-min / 15-min)
# =============================================================================

def compute_horizon_metrics(
    cache,
    threshold,
    horizons_min=(5, 15),
    stride_sec=5.0,
):
    spm  = 60.0 / stride_sec
    rows = []

    for horizon_min in horizons_min:
        look_back = int(horizon_min * spm)
        tp = tn = fp = fn = 0
        ahead_l = []

        for pack in cache.values():
            curve  = np.asarray(pack["curve"], np.float32)
            labels = np.asarray(pack["label"], np.int64)
            is_vf  = int(np.any(labels >= VF))
            vf_idx = np.where(labels >= VF)[0]
            onset  = int(vf_idx[0]) if len(vf_idx) else -1

            if is_vf and onset >= 0:
                sw  = max(0, onset - look_back)
                win_curve = curve[sw:onset]
                hit = bool(
                    np.any(win_curve[~np.isnan(win_curve)] >= threshold)
                )

                if hit:
                    tp += 1
                    h_all = np.where(
                        ~np.isnan(curve[:onset]) & (curve[:onset] >= threshold)
                    )[0]
                    in_w  = h_all[h_all >= sw]
                    if len(in_w):
                        ahead_l.append((onset - int(in_w[0])) / spm)
                else:
                    fn += 1
            else:
                if np.any(~np.isnan(curve) & (curve >= threshold)):
                    fp += 1
                else:
                    tn += 1

        rows.append({
            "horizon_min":        horizon_min,
            "TP": tp, "TN": tn, "FP": fp, "FN": fn,
            "Sensitivity (%)":    round(tp / max(tp + fn, 1) * 100, 2),
            "Specificity (%)":    round(tn / max(tn + fp, 1) * 100, 2),
            "PPV (%)":            round(tp / max(tp + fp, 1) * 100, 2),
            "F1 (%)":             round(2 * tp / max(2 * tp + fp + fn, 1) * 100, 2),
            "Avg Lead-time (min)": round(
                float(np.mean(ahead_l)) if ahead_l else 0.0, 2
            ),
        })
        print(
            f"  [{horizon_min}min]  "
            f"sen={rows[-1]['Sensitivity (%)']:.1f}%  "
            f"spe={rows[-1]['Specificity (%)']:.1f}%  "
            f"f1={rows[-1]['F1 (%)']:.1f}%  "
            f"ahead={rows[-1]['Avg Lead-time (min)']:.2f}min"
        )

    return pd.DataFrame(rows)


# =============================================================================
# Automatic threshold selection
# =============================================================================

def _calculate_tw_f1(y_true, y_pred, lead_times, t_max=8.0, w_min=0.5):
    """Time-Weighted F1 Score.
 
    TP에 대해 lead time이 길수록 더 높은 가중치를 부여합니다.
 
    Parameters
    ----------
    y_true      : (N,) int  — 환자별 실제 VF 여부 (1/0)
    y_pred      : (N,) int  — 환자별 예측 VF 여부 (1/0)
    lead_times  : (N,) float — threshold 첫 초과 ~ VF onset 사이 시간(분).
                               FP/FN 환자는 0으로 채워도 무방 (mask로 걸러짐).
    t_max       : float — 최대 리드타임 기준 (분). 이 이상은 가중치 1로 고정.
    w_min       : float — 리드타임 0일 때 최소 보상 (0~1).
 
    Returns
    -------
    tw_f1       : float
    """
    y_true     = np.asarray(y_true)
    y_pred     = np.asarray(y_pred)
    lead_times = np.asarray(lead_times)
 
    tp_mask = (y_true == 1) & (y_pred == 1)
    fp      = int(((y_true == 0) & (y_pred == 1)).sum())
    fn      = int(((y_true == 1) & (y_pred == 0)).sum())
 
    if tp_mask.sum() == 0:
        return 0.0
 
    tp_leads = np.clip(lead_times[tp_mask], 0, t_max)
    weights  = w_min + (1.0 - w_min) * (tp_leads / t_max)
    tp_w     = float(weights.sum())
 
    prec_w = tp_w / (tp_w + fp) if (tp_w + fp) > 0 else 0.0
    rec_w  = tp_w / (tp_w + fn) if (tp_w + fn) > 0 else 0.0
 
    if (prec_w + rec_w) == 0:
        return 0.0
 
    return float(2.0 * prec_w * rec_w / (prec_w + rec_w))
 
 
def _find_best_threshold(
    pred_curves,
    true_is_vf,
    onsets,
    fp_limit=0.01,
    thr_range=(0.04, 0.72, 0.02),
    stride_sec=5.0,
    tw_f1_t_max=8.0,
    tw_f1_w_min=0.5,
):
    """FP-rate 제약 하에서 Time-Weighted F1을 최대화하는 threshold를 탐색.
 
    Parameters
    ----------
    pred_curves : list of (T,) float array — 환자별 smoothed risk score
    true_is_vf  : (N,) int array           — 환자별 VF 여부 (1/0)
    onsets      : list of int              — VF onset window index (-1 = 없음)
    fp_limit    : float — 허용 최대 FP rate (non-VF 환자 중 오경보 비율)
    thr_range   : (start, stop, step)      — 탐색할 threshold 범위
    stride_sec  : float — window stride (초). lead time 분 변환에 사용.
    tw_f1_t_max : float — TW-F1의 t_max 파라미터 (분)
    tw_f1_w_min : float — TW-F1의 w_min 파라미터
 
    Returns
    -------
    best : dict with keys
        threshold, fp_rate, tp_rate, avg_lead_min, tw_f1
        or None if no threshold passes fp_limit
    """
    spm  = 60.0 / stride_sec   # windows per minute
    true_is_vf = np.asarray(true_is_vf)
    best = None
 
    for thr in np.arange(*thr_range, dtype=np.float32):
        preds      = []
        lead_times = []   # 환자별 lead time (분), FP/FN은 0
 
        for curve, gt, onset in zip(pred_curves, true_is_vf, onsets):
            hits = np.where(~np.isnan(curve) & (curve >= thr))[0]
            hit  = int(hits[0]) if len(hits) else -1
 
            if hit == -1:
                # 경보 없음 → 예측 음성
                preds.append(0)
                lead_times.append(0.0)
            elif gt == 1 and onset >= 0 and hit <= onset:
                # VF 환자, onset 이전에 경보 → TP
                preds.append(1)
                lead_times.append((onset - hit) / spm)
            elif gt == 1 and (onset < 0 or hit > onset):
                # VF 환자지만 onset 이후 경보(늦음) 또는 onset 정보 없음 → FN으로 처리
                preds.append(0)
                lead_times.append(0.0)
            else:
                # 비-VF 환자에서 경보 → FP
                preds.append(1)
                lead_times.append(0.0)
 
        preds      = np.asarray(preds)
        lead_times = np.asarray(lead_times)
 
        # FP-rate 제약 확인
        fp_r = (float(np.mean(preds[true_is_vf == 0] == 1))
                if np.any(true_is_vf == 0) else 0.0)
        if fp_r > fp_limit:
            continue
 
        tw_f1    = _calculate_tw_f1(true_is_vf, preds, lead_times,
                                    t_max=tw_f1_t_max, w_min=tw_f1_w_min)
        tp_r     = float(np.mean((preds == 1) & (true_is_vf == 1)))
        avg_lead = float(lead_times[(preds == 1) & (true_is_vf == 1)].mean()
                         if np.any((preds == 1) & (true_is_vf == 1)) else 0.0)
 
        cand = {
            "threshold":    float(thr),
            "fp_rate":      fp_r,
            "tp_rate":      tp_r,
            "avg_lead_min": avg_lead,
            "tw_f1":        tw_f1,
        }
 
        # TW-F1 최대화, 동점이면 avg_lead → tp_rate → fp_rate 순으로 비교
        if best is None or (
            (cand["tw_f1"], cand["avg_lead_min"],  cand["tp_rate"], -cand["fp_rate"])
            > (best["tw_f1"], best["avg_lead_min"], best["tp_rate"], -best["fp_rate"])
        ):
            best = cand
 
    return best


# =============================================================================
# Model display names, colours, and line styles
# =============================================================================

from utils import (ModelStyle, MODEL_STYLES,  # noqa: F401  (re-exported)
                   MODEL_DISPLAY, MODEL_PALETTE, MODEL_LSTYLE)


# =============================================================================
# Risk curve visualisation scale (piecewise non-linear axis)
# =============================================================================

class PiecewiseRiskScale(mscale.ScaleBase):
    name = "piecewise_risk"

    def __init__(self, axis, **kw):
        super().__init__(axis)
        self.k     = float(kw.get("k",     0.4))
        self.alpha = float(kw.get("alpha", 0.8))

    def get_transform(self):
        return self._Tr(self.k, self.alpha)

    def set_default_locators_and_formatters(self, axis):
        tks = [0.0, 0.1, 0.2, 0.3, 0.4, 0.7, 1.0]
        axis.set_major_locator(FixedLocator(tks))
        axis.set_major_formatter(FixedFormatter([f"{t:.2f}" for t in tks]))

    def limit_range_for_scale(self, a, b, _):
        return max(a, 0.0), min(b, 1.65)

    class _Tr(mtransforms.Transform):
        input_dims = output_dims = 1
        is_separable = True

        def __init__(self, k, a):
            super().__init__()
            self.k = k
            self.a = a

        def transform_non_affine(self, x):
            x = np.asarray(x, np.float64)
            o = np.empty_like(x)
            lo = x <= self.k
            o[ lo] = (x[ lo] / max(self.k,       1e-9)) * self.a
            o[~lo] = self.a + ((x[~lo] - self.k) / max(1.0 - self.k, 1e-9)) * (1.0 - self.a)
            return o

        def inverted(self):
            return PiecewiseRiskScale._Inv(self.k, self.a)

    class _Inv(mtransforms.Transform):
        input_dims = output_dims = 1
        is_separable = True

        def __init__(self, k, a):
            super().__init__()
            self.k = k
            self.a = a

        def transform_non_affine(self, x):
            x = np.asarray(x, np.float64)
            o = np.empty_like(x)
            lo = x <= self.a
            o[ lo] = (x[ lo] / max(self.a,       1e-9)) * self.k
            o[~lo] = self.k + ((x[~lo] - self.a) / max(1.0 - self.a, 1e-9)) * (1.0 - self.k)
            return o

        def inverted(self):
            return PiecewiseRiskScale._Tr(self.k, self.a)


mscale.register_scale(PiecewiseRiskScale)


# =============================================================================
# Moving-average utility
# =============================================================================

def moving_avg_window(x, win_size=5):
    return (
        pd.Series(np.asarray(x, np.float32))
        .rolling(win_size, min_periods=win_size)
        .mean()
        .to_numpy(np.float32)
    )


# =============================================================================
# AUROC / AUPRC — direct indicator model evaluation
# =============================================================================

@torch.no_grad()
def plot_indicator_auroc_auprc(
    base_dir,
    model_list,
    hp,
    out_dir,
    split="testData",
):
    from utils import Paths, load_vf_dataset, load_weights, model_forward_logits
    from models.factory import build_backbone
    paths   = Paths.from_base(base_dir)
    device  = torch.device(hp.device if torch.cuda.is_available() else "cpu")
    dataset = load_vf_dataset(paths)

    # Collect test segments
    X_list, y_list = [], []
    for d in dataset[split].values():
        X_list.append(np.asarray(d["X"], dtype=np.float32).reshape(-1, 5000))
        y_list.append(np.asarray(d["Y"]).flatten().astype(np.int64))

    X_all  = np.concatenate(X_list)
    y_all  = np.concatenate(y_list)
    y_bin  = (y_all >= VF).astype(int)   # binary: VF vs non-VF

    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_all).float()),
        batch_size  = 512,
        shuffle     = False,
        num_workers = min(hp.num_workers, os.cpu_count() or 1),
    )

    GRAY = "#94A3B8"
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), dpi=180)
    fig.patch.set_facecolor("#F8FAFC")

    for ax in axes:
        ax.set_facecolor("#FFFFFF")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(True, linestyle="--", linewidth=0.35, alpha=0.5, color=GRAY)
        ax.tick_params(labelsize=8)

    axes[0].plot(
        [0, 1], [0, 1],
        ls="--", lw=1.0, color=GRAY, alpha=0.6, label="Random",
    )
    axes[0].set(
        xlim=(-0.01, 1.01), ylim=(-0.01, 1.01),
        xlabel="False Positive Rate",
        ylabel="True Positive Rate",
        title="ROC Curve (Indicator-based)",
    )
    axes[1].set(
        xlim=(-0.01, 1.01), ylim=(-0.01, 1.01),
        xlabel="Recall",
        ylabel="Precision",
        title="Precision-Recall Curve (Indicator-based)",
    )

    for ax in axes:
        ax.xaxis.label.set_fontsize(9)
        ax.yaxis.label.set_fontsize(9)
        ax.title.set_fontsize(10)
        ax.title.set_fontweight("bold")

    results = {}

    for model_name in model_list:
        mn  = model_name.lower()
        ckp = os.path.join(
            paths.indicator_ckpt_dir,
            f"{mn}_status_dis_model.pth",
        )
        if not os.path.isfile(ckp):
            print(f"  [warn] No indicator ckpt for {model_name} — skip")
            continue

        m = build_backbone(model_name, 3, device)
        load_weights(m, ckp, device, strict=False)
        m.eval()

        logits_all = []
        for (xb,) in loader:
            logits_all.append(
                model_forward_logits(m, xb.to(device)).detach().cpu().numpy()
            )

        logits  = np.concatenate(logits_all, 0)
        exp_l   = np.exp(logits - logits.max(1, keepdims=True))
        probs   = exp_l / exp_l.sum(1, keepdims=True)
        vf_prob = probs[:, 2]

        fpr, tpr, _ = roc_curve(y_bin, vf_prob)
        auroc       = sk_auc(fpr, tpr)

        prec, rec, _ = precision_recall_curve(y_bin, vf_prob)
        ap           = average_precision_score(y_bin, vf_prob)

        col = MODEL_PALETTE.get(mn, "#555555")
        ls  = MODEL_LSTYLE.get(mn, "-")
        lbl = MODEL_DISPLAY.get(mn, model_name)

        axes[0].plot(
            fpr, tpr,
            lw=2.0, color=col, ls=ls,
            label=f"{lbl}  AUC={auroc:.3f}",
        )
        axes[1].plot(
            rec, prec,
            lw=2.0, color=col, ls=ls,
            label=f"{lbl}  AP={ap:.3f}",
        )

        results[model_name] = {
            "auroc": round(auroc, 4),
            "auprc": round(ap, 4),
        }
        print(f"  {model_name:<32s}  AUROC={auroc:.4f}  AUPRC={ap:.4f}")

    baseline = float(y_bin.mean())
    axes[1].axhline(
        baseline,
        ls="--", lw=1.0, color=GRAY, alpha=0.6,
        label=f"Random (AP={baseline:.3f})",
    )

    for ax in axes:
        ax.legend(fontsize=7.5, framealpha=0.9, loc="lower right")

    fig.suptitle(
        f"Indicator AUROC & AUPRC  |  {split}",
        fontsize=11, fontweight="bold", y=1.01,
    )
    plt.tight_layout()

    os.makedirs(out_dir, exist_ok=True)
    save_path = os.path.join(out_dir, "indicator_auroc_auprc.png")
    plt.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved -> {save_path}")

    return results


# =============================================================================
# Risk curve plot
# =============================================================================

def plot_risk_curve(
    curve,
    y_align,
    segments_x,
    patient_name,
    split_name,
    model_name,
    threshold,
    out_dir,
    window_sec=10.0,
    stride_sec=5.0,
):
    curve   = np.asarray(curve,   np.float32).reshape(-1)
    y_align = np.asarray(y_align, np.int64  ).reshape(-1)
    T       = len(curve)

    if T == 0:
        return

    t_pred    = (np.arange(T, dtype=np.float32) * stride_sec) / 60.0
    vf_pos    = np.where(y_align == VF)[0]
    onset_idx = int(vf_pos[0]) if len(vf_pos) else None
    hit_pos   = np.where(~np.isnan(curve) & (curve >= threshold))[0]
    hit_idx   = int(hit_pos[0]) if len(hit_pos) else None

    seg = np.asarray(segments_x, np.float32).reshape(-1, int(window_sec * 500))

    if len(seg) > 0:
        hz    = seg.shape[1] / window_sec
        ss    = int(hz * stride_sec)
        parts = [seg[0]] + [seg[j][ss:] for j in range(1, len(seg))]
        ecg   = np.concatenate(parts)
        t_ecg = np.arange(len(ecg), dtype=np.float32) / hz / 60.0
    else:
        ecg = t_ecg = np.zeros(0, np.float32)

    os.makedirs(out_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.4, 2.6), dpi=220)
    ax.set_yscale("piecewise_risk", k=0.4, alpha=0.7)
    ax.tick_params(axis="both", labelsize=7)
    ax.grid(which="major", ls="--", lw=0.2, alpha=0.6)
    ax.set_xlabel("Time (min)", fontsize=8)
    ax.set_ylabel("VF Risk Score  [P(VF)+0.5·P(Pre-VF)]", fontsize=8)

    if len(ecg) > 0:
        es = ecg * 0.05 + 1.00
        if onset_idx is None:
            ax.plot(t_ecg, es, lw=0.05, alpha=0.5, color="#334155")
        else:
            hz_  = seg.shape[1] / window_sec
            os_  = max(
                0,
                min(
                    int(float(t_pred[min(onset_idx, T - 1)]) * 60.0 * hz_),
                    len(ecg) - 1,
                ),
            )
            ax.plot(t_ecg[: os_ + 1], es[: os_ + 1], lw=0.05, alpha=0.50, color="#334155")
            ax.plot(t_ecg[os_:],      es[os_:],       lw=0.05, alpha=0.75, color="#DC2626")

    if hit_idx is None:
        ax.plot(t_pred, curve, lw=2.2, alpha=0.92, color="#16A34A", label="Risk score")
    else:
        ax.plot(
            t_pred[: hit_idx + 1], curve[: hit_idx + 1],
            lw=2.2, alpha=0.92, color="#16A34A", label="Risk score",
        )
        ax.plot(
            t_pred[hit_idx:], curve[hit_idx:],
            lw=2.5, alpha=0.96, color="#EA580C",
            label=f"Alert (≥{threshold:.2f})",
        )

    ax.axhline(threshold, ls="--", lw=0.9, color="#EA580C", alpha=0.65, label="Threshold")

    if onset_idx is not None:
        ax.axvline(
            float(t_pred[min(onset_idx, T - 1)]),
            ls="--", lw=1.0, alpha=0.9, color="#DC2626", label="VF onset",
        )

    ax.set_ylim(-0.05, 1.65)
    ax.set_xlim(
        0.0,
        float(t_ecg[-1]) if len(t_ecg) else float(t_pred[-1]),
    )
    ax.legend(fontsize=6, loc="upper left", framealpha=0.85)
    ax.set_title(f"{model_name} | {split_name} | {patient_name}", fontsize=9)
    plt.tight_layout()
    plt.savefig(
        os.path.join(out_dir, f"{patient_name}.png"),
        bbox_inches="tight", dpi=300,
    )
    plt.close(fig)


# =============================================================================
# CSV export
# =============================================================================

def save_window_risk_csv(
    out_csv,
    fname,
    risk_raw,
    risk_ma,
    y_align,
    pred_probs,
    win,
    stride_sec=5.0,
):
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    rows = []

    for t in range(len(y_align)):
        no = t < win - 1 or np.any(np.isnan(pred_probs[t]))
        rows.append({
            "fname":      fname,
            "t":          t,
            "abs_sec":    t * stride_sec,
            "abs_min":    t * stride_sec / 60.0,
            "win_size":   win,
            "win_start":  np.nan if no else t - win + 1,
            "win_end":    np.nan if no else t,
            "label_t":    int(y_align[t]),
            "p_norm":     float(pred_probs[t][0]) if not no else np.nan,
            "p_pre":      float(pred_probs[t][1]) if not no else np.nan,
            "p_vf":       float(pred_probs[t][2]) if not no else np.nan,
            "risk_raw":   float(risk_raw[t]) if not np.isnan(risk_raw[t]) else np.nan,
            "risk_ma":    float(risk_ma[t])  if not np.isnan(risk_ma[t])  else np.nan,
        })

    pd.DataFrame(rows).to_csv(out_csv, index=False)


# =============================================================================
# Intervention plot — module-level style constants
# =============================================================================

_PLOT_C = dict(
    blue   = "#2563EB",
    red    = "#DC2626",
    green  = "#16A34A",
    orange = "#EA580C",
    amber  = "#D97706",
    slate  = "#1E293B",
    gray   = "#94A3B8",
    mist   = "#F1F5F9",
    purple = "#7C3AED",
)
_SPINE = "#CBD5E1"
_FS_TICK, _FS_LBL, _FS_TITLE = 9, 10, 11
_CLASS_COL = [_PLOT_C["blue"], _PLOT_C["amber"], _PLOT_C["red"]]


# =============================================================================
# Module-level plot helpers (promoted from nested functions in Priority 4)
# =============================================================================

def _style(
    ax,
    C: dict = _PLOT_C,
    SPINE: str = _SPINE,
    FS_TICK: int = _FS_TICK,
    grid: str = "",
) -> None:
    ax.set_facecolor("white")
    for sp in ax.spines.values():
        sp.set_color(SPINE)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=FS_TICK, color=SPINE)
    if "x" in grid or "y" in grid:
        ax.grid(axis=grid, ls="--", lw=0.35, alpha=0.5,
                color=C["mist"], zorder=0)


def _draw_ecg(
    ax,
    ecg_raw,
    C: dict = _PLOT_C,
    FS_LBL: int = _FS_LBL,
    FS_TITLE: int = _FS_TITLE,
    title: str = "",
) -> None:
    if ecg_raw is None:
        ax.text(0.5, 0.5, "ECG unavailable",
                ha="center", va="center", fontsize=10, color=C["gray"])
        ax.set_axis_off()
        return
    t_ax = np.arange(len(ecg_raw)) / 500.0
    ax.plot(t_ax, ecg_raw, lw=0.75, color=C["slate"], alpha=0.90)
    ax.set_xlim(0.0, float(t_ax[-1]))
    ax.set_xlabel("Time (s)", fontsize=FS_LBL)
    ax.set_ylabel("Amplitude (norm.)", fontsize=FS_LBL)
    if title:
        ax.set_title(title, fontsize=FS_TITLE, fontweight="bold",
                     color=C["slate"], pad=6)


def _draw_concept_bars(
    ax,
    concept_probs,
    gt_flags,
    intervened_ci: int,
    C: dict = _PLOT_C,
    SPINE: str = _SPINE,
    FS_LBL: int = _FS_LBL,
    FS_TITLE: int = _FS_TITLE,
    title: str = "",
) -> None:
    from matplotlib.lines import Line2D
    y  = np.arange(NUM_CONCEPTS)
    bh = 0.52
    ax.axhspan(intervened_ci - 0.5, intervened_ci + 0.5,
               color=C["amber"], alpha=0.10, linewidth=0)
    bar_cols = [
        C["orange"] if int(gt_flags[ci]) != int(concept_probs[ci] >= 0.5)
        else C["blue"]
        for ci in range(NUM_CONCEPTS)
    ]
    bars = ax.barh(y, concept_probs, height=bh,
                   color=bar_cols, alpha=0.82, zorder=3)
    for ci, (bar, val) in enumerate(zip(bars, concept_probs)):
        x_txt  = val - 0.04 if val > 0.15 else val + 0.02
        ha_txt = "right"    if val > 0.15 else "left"
        col_t  = "white"    if val > 0.15 else C["slate"]
        ax.text(x_txt, ci, f"{val:.2f}",
                va="center", ha=ha_txt,
                fontsize=8.5, fontweight="bold", color=col_t, zorder=5)
    for ci in range(NUM_CONCEPTS):
        if int(gt_flags[ci]) == 1:
            ax.plot(1.0, ci, marker="|", ms=11, mew=2.2,
                    color=C["red"], zorder=4)
    ax.axvline(0.5, ls="--", lw=0.9, color=C["gray"], alpha=0.60)
    ax.set_xlim(-0.02, 1.18)
    ax.set_xlabel("Predicted probability", fontsize=FS_LBL)
    ax.set_yticks(y)
    ax.set_yticklabels(CONCEPT_NAMES, fontsize=8.5)
    for ci, t in enumerate(ax.get_yticklabels()):
        if ci in VF_CONCEPT_IDX:
            t.set_color(C["red"])
            t.set_fontweight("bold")
        if ci == intervened_ci:
            t.set_color(C["orange"])
            t.set_fontweight("bold")
    handles = [
        Patch(facecolor=C["blue"],   alpha=0.85, label="Pred. (match GT)"),
        Patch(facecolor=C["orange"], alpha=0.85, label="Pred. (mismatch)"),
        Line2D([0], [0], marker="|", color=C["red"], lw=0,
               ms=10, mew=2.2, label="GT = 1"),
    ]
    ax.legend(handles=handles, fontsize=7.5, loc="lower right",
              frameon=True, framealpha=0.92, edgecolor=SPINE)
    if title:
        ax.set_title(title, fontsize=FS_TITLE - 0.5,
                     fontweight="bold", pad=6)


def _draw_class_bars(
    ax,
    probs,
    pred: int,
    true_label: int,
    C: dict = _PLOT_C,
    SPINE: str = _SPINE,
    CLASS_COL: list = _CLASS_COL,
    FS_TICK: int = _FS_TICK,
    FS_LBL: int = _FS_LBL,
    FS_TITLE: int = _FS_TITLE,
    highlight_class: int = None,
    title: str = "",
) -> None:
    n_cls = 3
    x     = np.arange(n_cls)
    bw    = 0.55

    if highlight_class is not None:
        ax.axvspan(
            x[highlight_class] - 0.45,
            x[highlight_class] + 0.45,
            color=C["purple"], alpha=0.07, zorder=0,
        )

    bars = ax.bar(x, probs, width=bw,
                  color=CLASS_COL, alpha=0.92, zorder=3,
                  edgecolor="white", linewidth=1.0)

    bars[true_label].set_edgecolor(C["slate"])
    bars[true_label].set_linewidth(2.5)
    if highlight_class is not None and highlight_class != true_label:
        bars[highlight_class].set_edgecolor(C["purple"])
        bars[highlight_class].set_linewidth(2.2)

    for bar, val in zip(bars, probs):
        ax.text(bar.get_x() + bar.get_width() / 2,
                val + 0.018, f"{val:.2f}",
                ha="center", va="bottom",
                fontsize=8.5, fontweight="bold", color=C["slate"])

    ax.text(pred, -0.09, "▲pred",
            ha="center", va="top", fontsize=8,
            color=CLASS_COL[pred], fontweight="bold",
            transform=ax.get_xaxis_transform())

    ax.set_xticks(x)
    ax.set_xticklabels(["Normal", "Pre-VF", "VF"], fontsize=FS_TICK + 0.5)
    ax.set_ylabel("Probability", fontsize=FS_LBL)
    ax.set_ylim(0, 1.32)
    if title:
        ax.set_title(title, fontsize=FS_TITLE - 0.5,
                     fontweight="bold", pad=6)


def _draw_rationale(
    ax,
    target_ci: int,
    C: dict = _PLOT_C,
    SPINE: str = _SPINE,
    FS_TITLE: int = _FS_TITLE,
) -> None:
    ax.set_axis_off()
    header = (
        "Concept Clinical Rationale  "
        "(Ref: 2025 ACC/AHA ACS Guideline, Circulation 2025;151:e771-e862  |  "
        "ESC 2022 VA Guideline, Eur Heart J 2022;43:3997-4126)"
    )
    ax.text(0.0, 1.00, header,
            transform=ax.transAxes,
            fontsize=7.5, fontweight="bold", color=C["slate"],
            va="top", ha="left")
    col_xs = [0.00, 0.13, 0.24]
    for cx, hdr in zip(col_xs,
                       ["Concept", "Threshold",
                        "Guideline basis and VF/VT relevance"]):
        ax.text(cx, 0.90, hdr,
                transform=ax.transAxes,
                fontsize=7.5, fontweight="bold", color=C["slate"],
                va="top", ha="left")
    ax.plot([0.0, 1.0], [0.89, 0.89],
            transform=ax.transAxes,
            color=SPINE, lw=0.8, clip_on=False)
    row_h = 0.82 / NUM_CONCEPTS
    for ci, name in enumerate(CONCEPT_NAMES):
        rat     = _CONCEPT_RATIONALE.get(name, ("--", "--"))
        thr_txt = rat[0]
        bas_txt = rat[1].split("\n")[0]
        y_top   = 0.87 - ci * row_h
        if ci == target_ci:
            ax.axhspan(y_top - row_h + 0.005, y_top + 0.005,
                       xmin=0.0, xmax=1.0,
                       color=C["amber"], alpha=0.18,
                       transform=ax.transAxes, zorder=0)
        name_col = (C["orange"] if ci == target_ci
                    else C["red"] if ci in VF_CONCEPT_IDX
                    else C["slate"])
        name_fw  = "bold" if (ci == target_ci
                              or ci in VF_CONCEPT_IDX) else "normal"
        ax.text(col_xs[0], y_top, name,
                transform=ax.transAxes,
                fontsize=7.0, fontweight=name_fw, color=name_col,
                va="top", ha="left")
        ax.text(col_xs[1], y_top, thr_txt,
                transform=ax.transAxes,
                fontsize=7.0, color=C["slate"], va="top", ha="left")
        ax.text(col_xs[2], y_top, bas_txt,
                transform=ax.transAxes,
                fontsize=7.0, color=C["slate"], va="top", ha="left")


def _ensemble_probs(
    models,
    sta_w_dev,
    con_w_dev=None,
    target_ci: int = None,
    return_concept: bool = False,
):
    ps, cp_list = [], []
    for m in models:
        if target_ci is None:
            rlo, clo = m(sta_w_dev)
        else:
            rlo = m.forward_with_intervention(
                sta_w_dev, [target_ci], con_w_dev)
            clo = None

        ps.append(F.softmax(rlo, -1).detach().cpu().numpy()[0])
        if return_concept and clo is not None:
            cp_list.append(
                torch.sigmoid(clo).detach().cpu().numpy()[0]
            )

    p_mean = np.mean(np.stack(ps), 0)
    if return_concept and cp_list:
        cp_mean = np.mean(np.stack(cp_list), 0)   # (win, NUM_CONCEPTS)
        return p_mean, cp_mean
    return p_mean


# =============================================================================
# 1x3 intervention visualisation — all patients (outer loop only)
# =============================================================================

def plot_all_samples_intervention(
    models,
    extracted,
    model_name,
    device,
    hp,
    out_dir,
    split="testData",
    raw_dataset=None,
):
    LABEL_NAME = {NORMAL: "Normal", PRE_VF: "Pre-VF", VF: "VF"}

    # -- save counter -------------------------------------------------------
    counters = {
        "vf_hero":        0,
        "prevf_hero":     0,
        "misclassified":  0,
        "correct_baseline": 0,
    }
    TARGET = {"vf_hero": 10, "prevf_hero": 10}

    # -- data pointers ------------------------------------------------------
    st  = extracted[model_name]["status"][split]
    et  = extracted[model_name]["ext"]   [split]
    lb  = extracted[model_name]["label"] [split]
    win = hp.warning_window

    for fname in tqdm(sorted(st.keys()), desc=f"intervention-plot-{split}"):
        # Stop when enough samples have been collected
        if (counters["vf_hero"]    >= TARGET["vf_hero"] and
                counters["prevf_hero"] >= TARGET["prevf_hero"]):
            print(f"\n[Early stop] vf_hero={counters['vf_hero']}  "
                  f"prevf_hero={counters['prevf_hero']}")
            break

        sta = np.asarray(st[fname], np.float32)
        con = np.asarray(et[fname], np.float32)
        lab = np.asarray(lb[fname], np.int64)
        T   = len(lab)

        # -- window selection: VF onset first, fall back to last Pre-VF ---------
        vf_idx  = np.where(lab >= VF)[0]
        pre_idx = np.where(lab == PRE_VF)[0]

        if len(vf_idx) > 0:
            onset = int(vf_idx[0])
            t_sel = min(onset, T - 1)
        elif len(pre_idx) > 0:
            t_sel = int(pre_idx[-1])
        else:
            t_sel = min(T // 2, T - 1)
        t_sel = max(t_sel, win - 1)

        true_label = int(lab[t_sel])

        # -- intervention candidates: all concepts ------------------------------
        #   No hand-coded per-class restriction — the intervention CSV is ranked
        #   by ΔP(true_label), so the data itself surfaces which concept is most
        #   corrective for each case (fairer and more interpretable).
        cand_idx = list(range(NUM_CONCEPTS))

        sta_w = torch.from_numpy(
            sta[t_sel - win + 1 : t_sel + 1]
        ).unsqueeze(0).float()
        con_w = torch.from_numpy(
            con[t_sel - win + 1 : t_sel + 1]
        ).unsqueeze(0).float()

        gt_c_window = con[t_sel - win + 1 : t_sel + 1, :]  # (win, NC)
        gt_c        = gt_c_window[-1, :]                    # for visualisation

        # -- baseline -----------------------------------------------------------
        sta_w_dev = sta_w.to(device)

        p_base, clo_mean = _ensemble_probs(
            models, sta_w_dev, return_concept=True)
        pred_c = clo_mean[-1, :]          # predicted concept at final frame

        pred_label_base = int(np.argmax(p_base))

        # -- select target_ci based on GT gap -----------------------------------
        gt_c_mean = gt_c_window.mean(axis=0)
        gaps = sorted(
            [(float(gt_c_mean[ci]) - float(pred_c[ci]), ci)
             for ci in cand_idx],
            reverse=True,
        )
        target_ci = gaps[0][1] if gaps else cand_idx[0]

        # ── Post-intervention ─────────────────────────────────────────────
        cw_int = con_w.clone()
        cw_int[:, :, target_ci] = 1.0
        cw_int_dev = cw_int.to(device)

        p_int = _ensemble_probs(models, sta_w_dev, cw_int_dev, target_ci)

        pred_c_int            = pred_c.copy()
        pred_c_int[target_ci] = 1.0

        pred_label_int = int(np.argmax(p_int))

        # -- category assignment -------------------------------------------------
        if true_label == VF:
            base_wrong = (pred_label_base != VF)
            int_fixed  = (pred_label_int  == VF)
            if base_wrong and int_fixed:
                category = "vf_hero"
            elif base_wrong:
                category = "misclassified"
            else:
                category = "correct_baseline"

        elif true_label == PRE_VF:
            base_prevf_wrong = (pred_label_base != PRE_VF)
            int_prevf_fixed  = (pred_label_int  == PRE_VF)
            if base_prevf_wrong and int_prevf_fixed:
                category = "prevf_hero"
            elif base_prevf_wrong:
                category = "misclassified"
            else:
                category = "correct_baseline"

        else:
            # NORMAL window
            base_wrong = (pred_label_base != NORMAL)
            int_fixed  = (pred_label_int  == NORMAL)
            category   = (
                "misclassified"   if base_wrong and not int_fixed
                else "correct_baseline"
            )

        # Skip categories that are already filled
        if category in TARGET and counters[category] >= TARGET[category]:
            continue

        # ── highlight class: VF hero → VF, Pre-VF hero → PRE_VF ─────────
        highlight_class = (
            VF     if category == "vf_hero"
            else PRE_VF if category == "prevf_hero"
            else true_label
        )

        # -- ECG reconstruction -------------------------------------------------
        ecg_raw = None
        if raw_dataset is not None and fname in raw_dataset.get(split, {}):
            X_pat = np.asarray(
                raw_dataset[split][fname]["X"], np.float32
            ).reshape(-1, 5000)
            s, e = t_sel - win + 1, t_sel + 1
            if e <= len(X_pat):
                segs    = X_pat[s:e]
                parts   = [segs[0]] + [segs[k][2500:] for k in range(1, len(segs))]
                ecg_raw = np.concatenate(parts)

        # ── Figure ────────────────────────────────────────────────────────
        fig = plt.figure(figsize=(18, 12), dpi=200, facecolor="white")
        gs  = fig.add_gridspec(
            3, 3,
            width_ratios  = [1.0, 1.15, 0.90],
            height_ratios = [1, 1, 0.40],
            hspace = 0.10, wspace = 0.42,
            left=0.07, right=0.97, top=0.93, bottom=0.03,
        )
        ax_ecg_b = fig.add_subplot(gs[0, 0])
        ax_ecg_a = fig.add_subplot(gs[1, 0])
        ax_cb    = fig.add_subplot(gs[0, 1])
        ax_cls_b = fig.add_subplot(gs[0, 2])
        ax_ca    = fig.add_subplot(gs[1, 1])
        ax_cls_a = fig.add_subplot(gs[1, 2])
        ax_note  = fig.add_subplot(gs[2, :])

        for ax in (ax_ecg_b, ax_ecg_a, ax_cb, ax_cls_b, ax_ca, ax_cls_a):
            _style(ax)
        for ax in (ax_cb, ax_cls_b):
            ax.set_facecolor("#F0F7FF")
        for ax in (ax_ca, ax_cls_a):
            ax.set_facecolor("#F0FDF4")

        # ECG
        _draw_ecg(ax_ecg_b, ecg_raw,
                  title=f"ECG  |  {fname}\nGT: {LABEL_NAME[true_label]}")
        _draw_ecg(ax_ecg_a, ecg_raw,
                  title=f"ECG  |  After Intervention\n"
                        f"{CONCEPT_NAMES[target_ci]} → 1.0")
        if ecg_raw is not None:
            ax_ecg_a.axvline(
                len(ecg_raw) / 500.0 / 2,
                ls="--", lw=1.1, color=_PLOT_C["orange"], alpha=0.70,
                label=f"{CONCEPT_NAMES[target_ci]} (intervened)")
            ax_ecg_a.legend(fontsize=8, loc="upper right",
                            frameon=True, framealpha=0.88, edgecolor=_SPINE)

        # Concept bars
        _draw_concept_bars(ax_cb, pred_c, gt_c, target_ci,
                           title="Concept Probs — Before")
        _draw_concept_bars(ax_ca, pred_c_int, gt_c, target_ci,
                           title=f"Concept Probs — After\n"
                                 f"({CONCEPT_NAMES[target_ci]} → 1.0)")
        ax_ca.title.set_color(_PLOT_C["orange"])

        # -- classification panel BEFORE ----------------------------------------
        _style(ax_cls_b, grid="y")
        _draw_class_bars(
            ax_cls_b,
            p_base, pred_label_base,
            true_label,
            highlight_class = highlight_class,
            title=(
                f"Classification — Before\n"
                f"p(PRE-VF)={p_base[PRE_VF]:.3f}  "
                f"p(VF)={p_base[VF]:.3f}"
            ),
        )

        # -- classification panel AFTER -----------------------------------------
        _style(ax_cls_a, grid="y")
        d_pre = p_int[PRE_VF] - p_base[PRE_VF]
        d_vf  = p_int[VF]     - p_base[VF]

        after_col = {
            "vf_hero":        _PLOT_C["green"],
            "prevf_hero":     _PLOT_C["purple"],
            "misclassified":  _PLOT_C["red"],
            "correct_baseline": _PLOT_C["slate"],
        }[category]

        _draw_class_bars(
            ax_cls_a,
            p_int, pred_label_int,
            true_label,
            highlight_class = highlight_class,
            title=(
                f"Classification — After\n"
                f"Δp(PRE-VF)={d_pre:+.3f}  Δp(VF)={d_vf:+.3f}"
            ),
        )
        ax_cls_a.title.set_color(after_col)

        # BEFORE / AFTER vertical labels
        for row_ax, txt, col in [
            (ax_cb, "BEFORE", _PLOT_C["blue"]),
            (ax_ca, "AFTER",  after_col),
        ]:
            row_ax.text(-0.24, 0.50, txt,
                        transform=row_ax.transAxes,
                        fontsize=15, fontweight="bold", color=col,
                        va="center", ha="center", rotation=90)

        _draw_rationale(ax_note, target_ci)

        suptitle_col = after_col
        category_label = {
            "vf_hero":          "VF Hero (corrected after intervention)",
            "prevf_hero":       "Pre-VF Hero (Pre-VF emerged after intervention)",
            "misclassified":    "Misclassified (intervention failed)",
            "correct_baseline": "Correct at baseline",
        }[category]

        fig.suptitle(
            f"{model_name}  |  {split}  |  {fname}  |  t={t_sel}     "
            f"GT: {LABEL_NAME[true_label]}     "
            f"Intervention: {CONCEPT_NAMES[target_ci]} → 1.0     "
            f"[{category_label}]",
            fontsize=11, fontweight="bold",
            color=suptitle_col, y=0.975,
        )

        os.makedirs(os.path.join(out_dir, category), exist_ok=True)
        save_path = os.path.join(
            out_dir, category, f"{fname}_t{t_sel}.png")
        plt.savefig(save_path, dpi=200,
                    bbox_inches="tight", facecolor="white")
        plt.close(fig)

        counters[category] += 1
        print(f"  [{category}] saved: {save_path}")

    print(f"\n[Done] counters: {counters}")


# =============================================================================
# Summary plots
# =============================================================================

def plot_intervention_summary(df_int, out_dir, model_name):
    os.makedirs(out_dir, exist_ok=True)
    df     = df_int.sort_values("delta_acc_pp", ascending=True)
    colors = [
        "#16A34A" if v >= 0 else "#DC2626"
        for v in df["delta_acc_pp"]
    ]

    fig, ax = plt.subplots(figsize=(8, 0.5 * len(df) + 1.5))
    ax.barh(df["concept"], df["delta_acc_pp"], color=colors, edgecolor="none")
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Delta VF risk accuracy (pp) after GT intervention")
    ax.set_title(f"Concept Intervention — {model_name}")
    plt.tight_layout()
    plt.savefig(
        os.path.join(out_dir, f"concept_intervention_{model_name}.png"),
        dpi=150,
    )
    plt.close()


def plot_completeness_summary(cc, out_dir, model_name):
    os.makedirs(out_dir, exist_ok=True)
    pc    = cc.get("per_concept_pred_auc", {})
    names = list(pc.keys())
    aucs  = [
        v if not (isinstance(v, float) and np.isnan(v)) else 50.0
        for v in pc.values()
    ]

    fig, ax = plt.subplots(figsize=(8, 0.5 * len(names) + 1.5))
    bars    = ax.barh(names, aucs, color="#2563EB", alpha=0.75, edgecolor="none")
    ax.axvline(50, color="gray", lw=0.8, ls="--", label="Random (50%)")

    for bar, val, raw in zip(bars, aucs, pc.values()):
        ax.text(
            val + 0.5,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}%" if not (isinstance(raw, float) and np.isnan(raw)) else "N/A",
            va="center", fontsize=7.5,
        )

    ax.set_xlabel("Concept prediction AUROC (%)")
    ax.set_title(
        f"Concept Encoding Quality — {model_name}\n"
        f"Completeness={cc.get('completeness', 0):.3f}  "
        f"Full AUC={cc.get('full_auc_pct', 0):.1f}%  "
        f"GT-concept AUC={cc.get('concept_auc_pct', 0):.1f}%"
    )
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(
        os.path.join(out_dir, f"concept_completeness_{model_name}.png"),
        dpi=150,
    )
    plt.close()


# =============================================================================
# Figure generation  (merged from write_figure.py)
# =============================================================================
import argparse
from sklearn.metrics import roc_curve, auc as sk_auc, precision_recall_curve
from concepts import VF_CONCEPT_IDX
from evaluate import (_collect_outputs, _gt_concepts_for_split,
                      table_baselines, table_baselines_multiseed)


_CLASS_NAMES = ["Normal", "Pre-VF", "VF"]
GRAY = "#94A3B8"


# ---------------------------------------------------------------------------
# Data collection helpers
# ---------------------------------------------------------------------------




# ---------------------------------------------------------------------------
# Ground-truth concept labels per split (window-aligned with _collect_outputs)
# ---------------------------------------------------------------------------

_GT_CONCEPT_CACHE = {}



# ---------------------------------------------------------------------------
# Figure — concept prediction accuracy (predicted ĉ vs GT concept c)
# ---------------------------------------------------------------------------

def fig_concept_accuracy(ensembles, cache, raw_ds, out_dir, split="testData"):
    """Per-concept prediction quality of each CBM: AUROC / AUPRC of the
    predicted concept probability ĉ against the rule-based GT concept c.

    This is the core CBM faithfulness check: a concept bottleneck is only
    interpretable if ĉ actually tracks c. Writes one CSV per model plus a
    combined bar chart, and prints a compact summary table.
    """
    os.makedirs(out_dir, exist_ok=True)
    gt = _gt_concepts_for_split(raw_ds, split)            # (N, C)
    summary = {}

    for mn, models in ensembles.items():
        cp = cache[mn][0]                                 # predicted ĉ (N, C)
        if cp is None:
            continue
        # BUG-FIX: both are built from sorted(rec_names) so N must match.
        # Mismatch would mean concept accuracy is computed on misaligned pairs.
        if len(cp) != len(gt):
            import warnings
            warnings.warn(
                f"[fig_concept_accuracy] {mn}: len(predicted)={len(cp)} != "
                f"len(GT)={len(gt)}. Truncating to min — check window order.",
                RuntimeWarning, stacklevel=2,
            )
        n = min(len(cp), len(gt))
        cph, c = cp[:n], gt[:n]
        rows = []
        for j, name in enumerate(CONCEPT_NAMES):
            yj, pj = c[:, j], cph[:, j]
            prev = float(yj.mean())
            if len(np.unique(yj)) > 1:
                auroc = float(roc_auc_score(yj, pj))
                auprc = float(average_precision_score(yj, pj))
            else:
                auroc = auprc = float("nan")              # concept absent/constant in split
            rows.append({"concept": name, "gt_prevalence": round(prev, 4),
                         "auroc": round(auroc, 4), "auprc": round(auprc, 4)})
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(out_dir, f"concept_accuracy_{mn}.csv"), index=False)
        summary[mn] = df
        macro = np.nanmean(df["auroc"].values)
        print(f"[concept-acc] {mn:<14} macro concept-AUROC = {macro:.4f}  "
              f"(split={split}, N={n})")

    if not summary:
        return summary

    # combined bar chart: concept-AUROC per concept, grouped by model
    concepts = CONCEPT_NAMES
    x = np.arange(len(concepts))
    models_ = list(summary.keys())
    w = 0.8 / max(len(models_), 1)
    fig, ax = plt.subplots(figsize=(max(10, len(concepts) * 1.1), 4.6), dpi=170)
    for k, mn in enumerate(models_):
        vals = summary[mn].set_index("concept").reindex(concepts)["auroc"].values
        ax.bar(x + k * w, vals, w, label=mn)
    ax.axhline(0.5, ls="--", color=GRAY, lw=1, label="chance (0.5)")
    ax.set_xticks(x + 0.4 - w / 2)
    ax.set_xticklabels(concepts, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("Concept prediction AUROC  (ĉ vs GT c)")
    ax.set_ylim(0.0, 1.02)
    ax.set_title(f"Per-concept prediction quality ({split})", fontweight="bold")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    path = os.path.join(out_dir, "fig_concept_accuracy.png")
    fig.savefig(path, bbox_inches="tight"); plt.close(fig)
    print(f"[fig] concept accuracy -> {path}")
    return summary


# ---------------------------------------------------------------------------
# Figure — PREDICTED concept activation by class (model's inferred ĉ)
# ---------------------------------------------------------------------------

def fig_predicted_concept_activation(ensembles, cache, out_dir, split="testData"):
    """Mean PREDICTED concept activation ĉ per class (Normal / Pre-VF / VF).

    Distinct from concept_prevalence_train_test (which is the rule-based GT
    label prevalence): this shows what the trained eCBM *infers*. We expect a
    monotone Normal→Pre-VF→VF rise for VF-related concepts (Tachycardia,
    Irregular_Rhythm, Loss_of_Sharpness, ...) if the bottleneck learned
    clinically meaningful activations. One CSV + heatmap per CBM model.
    """
    os.makedirs(out_dir, exist_ok=True)
    class_names = ["Normal", "Pre-VF", "VF"]
    for mn, models in ensembles.items():
        cp = cache[mn][0]                                  # predicted ĉ (N, C)
        if cp is None:
            continue
        labels = cache[mn][2]
        n = min(len(cp), len(labels))
        cp, lab = cp[:n], labels[:n]
        rows, mat = [], []
        for k in range(3):
            mask = lab == k
            mean = cp[mask].mean(axis=0) if mask.sum() else np.full(cp.shape[1], np.nan)
            mat.append(mean)
            for j, name in enumerate(CONCEPT_NAMES):
                rows.append({"class_name": class_names[k], "concept_name": name,
                             "mean_pred_activation": round(float(mean[j]), 4),
                             "n": int(mask.sum())})
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(out_dir, f"predicted_concept_activation_{mn}.csv"),
                  index=False)
        mat = np.array(mat)                                # (3, C)

        fig, ax = plt.subplots(figsize=(max(8, len(CONCEPT_NAMES) * 0.95), 3.2), dpi=170)
        im = ax.imshow(mat, aspect="auto", cmap="magma", vmin=0, vmax=1)
        ax.set_xticks(range(len(CONCEPT_NAMES)))
        ax.set_xticklabels(CONCEPT_NAMES, rotation=35, ha="right", fontsize=8)
        ax.set_yticks(range(3)); ax.set_yticklabels(class_names)
        for i in range(3):
            for j in range(len(CONCEPT_NAMES)):
                ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center",
                        fontsize=7, color="white" if mat[i, j] < 0.6 else "black")
        ax.set_title(f"Predicted concept activation by class — {mn} ({split})",
                     fontweight="bold", fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01, label="mean ĉ")
        fig.tight_layout()
        path = os.path.join(out_dir, f"fig_predicted_concept_activation_{mn}.png")
        fig.savefig(path, bbox_inches="tight"); plt.close(fig)
        print(f"[fig] predicted concept activation {mn} -> {path}")


# ---------------------------------------------------------------------------
# Table/figure — GT concept prevalence per class, TRAIN vs TEST
# ---------------------------------------------------------------------------

def fig_concept_prevalence_train_test(raw_ds, out_dir,
                                      splits=("trainData", "testData")):
    """Per-class GT concept prevalence for each split, side by side, so the
    train/test concept distributions can be compared directly (distribution
    shift, class-conditional prevalence). Writes a tidy CSV + grouped figure.
    """
    os.makedirs(out_dir, exist_ok=True)
    class_names = ["Normal", "Pre-VF", "VF"]
    rows = []
    prev = {}                                              # (split, cls) -> (C,)
    for split in splits:
        if split not in raw_ds:
            continue
        gt = _gt_concepts_for_split(raw_ds, split)         # (N, C)
        labels = np.concatenate([np.asarray(raw_ds[split][f]["Y"]).ravel()
                                 for f in sorted(raw_ds[split].keys())]).astype(int)
        n = min(len(gt), len(labels))
        gt, labels = gt[:n], labels[:n]
        for k in range(3):
            mask = labels == k
            if mask.sum() == 0:
                continue
            p = gt[mask].mean(axis=0)
            prev[(split, k)] = p
            for j, name in enumerate(CONCEPT_NAMES):
                rows.append({"split": split, "class_name": class_names[k],
                             "concept_name": name,
                             "prevalence": round(float(p[j]), 4),
                             "n": int(mask.sum())})
    df = pd.DataFrame(rows)
    csv = os.path.join(out_dir, "concept_prevalence_train_test.csv")
    df.to_csv(csv, index=False)
    print(f"[csv] concept prevalence (train/test) -> {csv}")

    # figure: one subplot per class, grouped bars (train vs test) per concept
    present = [s for s in splits if s in raw_ds]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4), dpi=170, sharey=True)
    x = np.arange(len(CONCEPT_NAMES)); w = 0.8 / max(len(present), 1)
    for k, ax in enumerate(axes):
        for si, split in enumerate(present):
            if (split, k) not in prev:
                continue
            ax.bar(x + si * w, prev[(split, k)], w, label=split)
        ax.set_title(class_names[k], fontweight="bold")
        ax.set_xticks(x + 0.4 - w / 2)
        ax.set_xticklabels(CONCEPT_NAMES, rotation=40, ha="right", fontsize=7)
        ax.set_ylim(0, 1.02)
        if k == 0:
            ax.set_ylabel("GT concept prevalence")
        ax.legend(fontsize=8)
    fig.suptitle("GT concept prevalence by class — train vs test",
                 fontweight="bold")
    fig.tight_layout()
    path = os.path.join(out_dir, "fig_concept_prevalence_train_test.png")
    fig.savefig(path, bbox_inches="tight"); plt.close(fig)
    print(f"[fig] concept prevalence (train/test) -> {path}")
    return df


def _ensemble_weight(models):
    """Ensemble-mean linear classifier weight W shaped (3, C)."""
    return np.mean([m.cbm.classifier.weight.detach().cpu().numpy()
                    for m in models], axis=0)


def _compute_concept_importance(models, cache_item, train_cache_item):
    """Per-class concept importance for a CBM ensemble.

    Key fix: class-specific importance uses the *class-contrastive* weight
        W_contrast[k,c] = W[k,c] - mean_k'(W[k',c])
    because only this centered quantity affects the softmax probability of
    class k (logit components common to all classes cancel out). Using the raw
    weight W[k,c] makes concepts look "important" for Normal too — the source
    of the clinically reversed importance previously observed.

    Returns dict
    ------------
    weights           : (3, C)  — raw classifier weight W[class, concept]
    weights_contrast  : (3, C)  — class-contrastive weight (softmax-relevant)
    mean_act_class    : (3, C)  — mean concept activation per GT class (test)
    prevalence_class  : (3, C)  — fraction of windows with concept > 0.5 per class
    signed_contrib    : (3, C)  — W_contrast[k,c] * mean_act[k,c]  (sign kept)
    shap_vf_abs       : (C,)    — mean |SHAP| toward VF logit
    shap_vf_signed    : (C,)    — signed mean SHAP toward VF logit
    """
    cp_test,  _, labels, _ = cache_item
    cp_train, _, _,      _ = train_cache_item

    W          = _ensemble_weight(models)                   # (3, C)
    W_contrast = W - W.mean(axis=0, keepdims=True)          # (3, C) centered
    base_train = cp_train.mean(0)                           # (C,)

    mean_act = np.stack([
        cp_test[labels == k].mean(0) if (labels == k).any() else np.zeros(NUM_CONCEPTS)
        for k in range(3)
    ])                                                      # (3, C)
    prevalence = np.stack([
        (cp_test[labels == k] > 0.5).mean(0) if (labels == k).any()
        else np.zeros(NUM_CONCEPTS)
        for k in range(3)
    ])                                                      # (3, C)

    # SHAP toward VF uses contrastive VF weight (consistent with softmax effect)
    phi            = W_contrast[VF][None, :] * (cp_test - base_train)
    shap_vf_abs    = np.abs(phi).mean(0)
    shap_vf_signed = phi.mean(0)

    return {
        "weights":          W,
        "weights_contrast": W_contrast,
        "mean_act_class":   mean_act,
        "prevalence_class": prevalence,
        "signed_contrib":   W_contrast * mean_act,
        "shap_vf_abs":      shap_vf_abs,
        "shap_vf_signed":   shap_vf_signed,
    }


@torch.no_grad()
def _batch_intervention(models, X_batch, concept_idx, force_val, device, batch_size=256):
    """Ensemble inference with one concept forced to force_val.

    Returns
    -------
    prob_base : (N, 3) float32 — baseline class probabilities [Normal, Pre-VF, VF]
    prob_int  : (N, 3) float32 — post-intervention class probabilities
    """
    N       = len(X_batch)
    prob_b  = np.zeros((N, 3), np.float32)
    prob_i  = np.zeros((N, 3), np.float32)

    for s in range(0, N, batch_size):
        e    = min(s + batch_size, N)
        Xt   = torch.from_numpy(X_batch[s:e]).float().to(device)
        bsz  = e - s
        for m in models:
            emb   = m.getEmbedding(Xt)
            emb_s = emb.unsqueeze(1)
            out_b, _ = m.cbm(emb_s)
            prob_b[s:e] += F.softmax(out_b, -1).cpu().numpy()       # (bsz, 3)
            gt    = torch.full((bsz, 1, NUM_CONCEPTS), force_val, device=device)
            out_i = m.cbm.forward_with_intervention(emb_s, [concept_idx], gt)
            prob_i[s:e] += F.softmax(out_i, -1).cpu().numpy()       # (bsz, 3)

    return prob_b / len(models), prob_i / len(models)





# ---------------------------------------------------------------------------
# Figure 1 — AUROC / AUPRC (Macro-Averaged)
# ---------------------------------------------------------------------------

def fig_auroc_auprc(cache, out_dir, model_order=None):
    """Macro-averaged ROC + PR curves.

    Legend order: Random first, then models in `model_order` (config list order).
    """
    os.makedirs(out_dir, exist_ok=True)
    n_classes = 3

    # Compute curves for all models first, then plot in fixed order
    plot_data = {}   # mn → {fpr, tpr, rec, prec, auroc, ap}
    base_labels = next(iter(cache.values()))[2]

    for mn, (_, clsp, labels, _) in cache.items():
        y_bin = np.eye(n_classes)[labels]

        fpr_d, tpr_d = {}, {}
        for i in range(n_classes):
            fpr_d[i], tpr_d[i], _ = roc_curve(y_bin[:, i], clsp[:, i])
        all_fpr  = np.unique(np.concatenate([fpr_d[i] for i in range(n_classes)]))
        mean_tpr = np.zeros_like(all_fpr)
        for i in range(n_classes):
            mean_tpr += np.interp(all_fpr, fpr_d[i], tpr_d[i])
        mean_tpr /= n_classes

        prec_d, rec_d = {}, {}
        for i in range(n_classes):
            prec_d[i], rec_d[i], _ = precision_recall_curve(y_bin[:, i], clsp[:, i])
        all_rec   = np.sort(np.unique(np.concatenate([rec_d[i] for i in range(n_classes)])))
        mean_prec = np.zeros_like(all_rec)
        for i in range(n_classes):
            mean_prec += np.interp(all_rec, rec_d[i][::-1], prec_d[i][::-1])
        mean_prec /= n_classes

        plot_data[mn] = {
            "all_fpr":   all_fpr,
            "mean_tpr":  mean_tpr,
            "all_rec":   all_rec,
            "mean_prec": mean_prec,
            "auroc":     round(float(roc_auc_score(y_bin, clsp, average="macro")), 4),
            "ap":        round(float(average_precision_score(y_bin, clsp, average="macro")), 4),
        }

    # PR random baseline
    class_prev    = np.eye(n_classes)[base_labels].mean(0)
    rand_ap       = float(class_prev.mean())

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), dpi=180)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(True, ls="--", lw=0.35, alpha=0.5, color=GRAY)

    # ── Random baseline drawn FIRST ──────────────────────────────────────────
    axes[0].plot([0, 1], [0, 1], ls="--", lw=1.0, color=GRAY, label="Random")
    axes[1].axhline(rand_ap, ls="--", lw=1.0, color=GRAY,
                    label=f"Random  AP={rand_ap:.3f}")

    # ── Models in fixed order ─────────────────────────────────────────────────
    order = model_order if model_order else list(plot_data.keys())
    for mn in order:
        if mn not in plot_data:
            continue
        d   = plot_data[mn]
        col = MODEL_PALETTE.get(mn.lower(), "#555555")
        ls  = MODEL_LSTYLE.get(mn.lower(), "-")
        lbl = MODEL_DISPLAY.get(mn.lower(), mn)
        axes[0].plot(d["all_fpr"],  d["mean_tpr"],  lw=2, color=col, ls=ls,
                     label=f"{lbl}  AUC={d['auroc']:.3f}")
        axes[1].plot(d["all_rec"],  d["mean_prec"], lw=2, color=col, ls=ls,
                     label=f"{lbl}  AP={d['ap']:.3f}")

    axes[0].set(xlabel="False Positive Rate", ylabel="True Positive Rate",
                title="ROC (3-class Macro)")
    axes[1].set(xlabel="Recall", ylabel="Precision",
                title="Precision-Recall (3-class Macro)")
    for ax in axes:
        ax.legend(fontsize=7.5, loc="lower right")

    path = os.path.join(out_dir, "fig_auroc_auprc.png")
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] Macro AUROC/AUPRC -> {path}")

# ---------------------------------------------------------------------------
# Figure 2 — Risk score trajectories
# ---------------------------------------------------------------------------

def fig_risk_curves(models, raw_ds, hp, device, out_dir, split="testData",
                    threshold=None,
                    fp_limit=0.01, thr_min=0.05, thr_max=0.72, thr_step=0.02,
                    stride_sec=5.0, max_plots=20,
                    tw_f1_t_max=8.0, tw_f1_w_min=0.5):
    """Per-patient risk curve with threshold drawn on each plot.

    If `threshold` is provided (loaded from step4_test_e2e's test_metrics.json),
    trainData processing is skipped entirely.  Otherwise the threshold is
    recomputed on trainData by maximising Time-Weighted F1 subject to fp_limit.
    """
    os.makedirs(out_dir, exist_ok=True)

    def _build_curves(sp):
        curves, gts, onsets, names = [], [], [], []
        for fname in sorted(raw_ds[sp].keys()):
            X = np.asarray(raw_ds[sp][fname]["X"], np.float32).reshape(-1, 5000)
            y = np.asarray(raw_ds[sp][fname]["Y"]).ravel().astype(np.int64)
            rr, yal, _ = rollout_warning_risk_e2e(models, X, y, device, hp.warning_window)
            curve = moving_avg_window(np.asarray(rr, np.float32), 5)
            vp    = np.where(np.asarray(yal, np.int64) == VF)[0]
            curves.append(curve)
            gts.append(int(np.any(np.asarray(yal) >= VF)))
            onsets.append(int(vp[0]) if len(vp) else -1)
            names.append(fname)
        return curves, np.asarray(gts), onsets, names

    if threshold is not None:
        # Pre-computed threshold from step4_test_e2e — skip trainData entirely
        thr = float(threshold)
        print(f"[threshold] using pre-computed thr={thr:.4f} (loaded from test_metrics.json)")
    else:
        tr_curves, tr_gts, tr_onsets, _ = _build_curves("trainData")
        best = _find_best_threshold(
            tr_curves, tr_gts, tr_onsets,
            fp_limit    = fp_limit,
            thr_range   = (thr_min, thr_max, thr_step),
            stride_sec  = stride_sec,
            tw_f1_t_max = tw_f1_t_max,
            tw_f1_w_min = tw_f1_w_min,
        )
        thr = float(best["threshold"]) if best else 0.5
        if best:
            print(f"[threshold] thr={thr:.3f}  fp_rate={best['fp_rate']:.4f}  "
                  f"tp_rate={best['tp_rate']:.4f}  "
                  f"avg_lead={best['avg_lead_min']:.2f}min  "
                  f"tw_f1={best['tw_f1']:.4f}")

    te_curves, te_gts, te_onsets, te_names = _build_curves(split)
    spm    = 60.0 / stride_sec
    FS_ECG = 500          # ECG sampling rate (Hz) — 5000 samples / 10 s

    # ── Classify every record by its dominant label ───────────────────────────
    class_groups = {"Normal": [], "Pre-VF": [], "VF": []}
    for fname, curve, gt, onset in zip(te_names, te_curves, te_gts, te_onsets):
        y_max = int(np.asarray(raw_ds[split][fname]["Y"]).ravel().max())
        class_groups[_CLASS_NAMES[y_max]].append((fname, curve, gt, onset))

    for cls_name, records in class_groups.items():
        if not records:
            continue
        cls_dir = os.path.join(out_dir, cls_name)
        os.makedirs(cls_dir, exist_ok=True)

        for n_plotted, (fname, curve, gt, onset) in enumerate(records):
            # max_plots: None or 0 → plot all records; positive integer → cap
            if max_plots and n_plotted >= max_plots:
                break

            X_arr   = np.asarray(raw_ds[split][fname]["X"], np.float32).reshape(-1, 5000)
            t_min   = np.arange(len(curve)) * stride_sec / 60.0
            hits    = np.where(~np.isnan(curve) & (curve >= thr))[0]
            hit_win = int(hits[0]) if len(hits) else -1
            lead_min = ((onset - hit_win) / spm
                        if (hit_win >= 0 and onset >= 0 and hit_win <= onset) else None)

            # ECG window to display: alarm → pre-onset → mid-record
            if hit_win >= 0:
                ecg_idx = hit_win
            elif onset >= 0:
                ecg_idx = max(0, onset - 1)
            else:
                ecg_idx = len(X_arr) // 2
            ecg_idx = min(ecg_idx, len(X_arr) - 1)
            ecg_t   = np.arange(5000) / FS_ECG          # 0 … 9.998 s
            ecg_sig = X_arr[ecg_idx]

            fig, (ax_ecg, ax_risk) = plt.subplots(
                2, 1, figsize=(10, 5), dpi=150,
                gridspec_kw={"height_ratios": [1, 2], "hspace": 0.05}
            )

            # ── ECG panel ──────────────────────────────────────────────────
            ax_ecg.plot(ecg_t, ecg_sig, lw=0.7, color="#1E40AF")
            ax_ecg.set(ylabel="Amplitude",
                       title=f"[{cls_name}]  {fname}  "
                             f"(ECG @ t={ecg_idx * stride_sec:.0f}s)")
            ax_ecg.axhline(0, color=GRAY, lw=0.5, ls="--")
            ax_ecg.tick_params(labelbottom=False)
            ax_ecg.spines[["top", "right"]].set_visible(False)

            # ── Risk score panel ───────────────────────────────────────────
            alarm_t_min = hit_win * stride_sec / 60.0 if hit_win >= 0 else None
            if alarm_t_min is not None:
                ax_risk.plot(t_min[:hit_win + 1], curve[:hit_win + 1],
                             lw=1.6, color="#16A34A")
                ax_risk.plot(t_min[hit_win:], curve[hit_win:],
                             lw=1.6, color="#DC2626")
            else:
                ax_risk.plot(t_min, curve, lw=1.6, color="#16A34A")

            # Threshold — line only + text value (no legend entry)
            ax_risk.axhline(thr, ls="--", color="#475569", lw=1.0)
            ax_risk.text(t_min[-1] * 0.01, thr + 0.03,
                         f"thr={thr:.2f}", fontsize=8, color="#475569", va="bottom")

            # VF onset — vertical line only (no legend)
            if onset >= 0:
                ax_risk.axvline(onset * stride_sec / 60.0,
                                ls="-", color="#7C3AED", lw=1.2)

            # Alarm — vertical line only
            if hit_win >= 0:
                ax_risk.axvline(alarm_t_min, ls=":", color="#EA580C", lw=1.2)

            ax_risk.set(xlabel="Time (min)", ylabel="Risk score",
                        ylim=(-0.02, 1.05))
            ax_risk.spines[["top", "right"]].set_visible(False)

            fig.savefig(os.path.join(cls_dir, f"risk_{fname}.png"),
                        dpi=150, bbox_inches="tight")
            plt.close(fig)

        actual = min(len(records), max_plots) if max_plots else len(records)
        print(f"[fig] risk curves [{cls_name}] {actual}/{len(records)} records -> {cls_dir}")

# ---------------------------------------------------------------------------
# Figure 3 — Concept activation heatmap + exact-linear SHAP
# ---------------------------------------------------------------------------

def fig_concept_importance_heatmap(
    ensembles, cache, train_cache, out_dir, top_k=3, bottom_k=3
):
    """Model × Class × Concept importance — CSV only (no PNG).

    Columns (per model, ``concept_importance_{model}.csv``)
      class_name | concept_name
      weight_raw          — raw classifier weight W[k,c]
      weight_contrastive  — W[k,c] - mean_k'(W[k',c])  (softmax-relevant)
      mean_activation     — mean concept score in this class (confidence/level)
      prevalence          — fraction of windows with concept > 0.5 in this class
      signed_contribution — weight_contrastive × mean_activation (sign kept:
                            + pushes toward this class, − pushes away)
      importance_score    — |signed_contribution|
      rank_signed         — rank by signed_contribution desc (1 = most pro-class)
      rank_magnitude      — rank by |signed_contribution| desc (1 = most influential)

    Interpretation: a clinically valid model should show VF-related concepts
    (Tachycardia, Irregular_Rhythm, PVC_Ectopy) with positive signed_contribution
    for VF (and Pre-VF), negative for Normal. mean_activation/prevalence reveal
    whether low importance is due to true irrelevance or concept-detector
    degradation under VF morphology collapse.
    """
    os.makedirs(out_dir, exist_ok=True)

    importance = {mn: _compute_concept_importance(ms, cache[mn], train_cache[mn])
                  for mn, ms in ensembles.items()}

    for mn, imp in importance.items():
        rows = []
        for k, cls in enumerate(_CLASS_NAMES):
            sc_k       = imp["signed_contrib"][k]            # (C,) sign kept
            magnitude  = np.abs(sc_k)
            rank_sign  = (-sc_k).argsort().argsort() + 1     # desc by signed value
            rank_mag   = (-magnitude).argsort().argsort() + 1
            for ci in range(NUM_CONCEPTS):
                rows.append({
                    "class_name":          cls,
                    "concept_name":        CONCEPT_NAMES[ci],
                    "weight_raw":          round(float(imp["weights"][k, ci]),          4),
                    "weight_contrastive":  round(float(imp["weights_contrast"][k, ci]), 4),
                    "mean_activation":     round(float(imp["mean_act_class"][k, ci]),   4),
                    "prevalence":          round(float(imp["prevalence_class"][k, ci]), 4),
                    "signed_contribution": round(float(sc_k[ci]),                       4),
                    "importance_score":    round(float(magnitude[ci]),                  4),
                    "rank_signed":         int(rank_sign[ci]),
                    "rank_magnitude":      int(rank_mag[ci]),
                })
        out_csv = os.path.join(out_dir, f"concept_importance_{mn}.csv")
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        print(f"[csv] concept importance {mn} -> {out_csv}")

    return importance


# ---------------------------------------------------------------------------
# Figure 4 — Concept ↔ CUDB annotation consistency
# ---------------------------------------------------------------------------

def _parse_cudb_gt(cudb_dir):
    """Parse CUDB .atr annotations into per-10s window arrays."""
    import wfdb
    from data import preprocess_segment

    win_t   = 10; stride_t = 5

    with open(os.path.join(cudb_dir, "RECORDS")) as f:
        recs = f.read().strip().split()

    out = []
    for rec in recs:
        if rec in {"cu12", "cu15", "cu24", "cu25", "cu32"}:
            continue
        fp  = os.path.join(cudb_dir, rec)
        ann = wfdb.rdann(fp, "atr")
        sig, meta = wfdb.rdsamp(fp)
        fs  = meta["fs"]
        ecg = sig[:, 0]
        idx = np.array(ann.sample); sym = np.array(ann.symbol)
        win = int(fs * win_t); strd = int(fs * stride_t)

        Xs, pvc_f, vf_f = [], [], []
        s = 0
        while s + win <= len(ecg):
            seg = ecg[s:s + win]
            if (-10 < np.mean(seg) < 10) and np.std(seg) > 0:
                Xs.append(preprocess_segment(seg, fs))
                in_win = (idx >= s) & (idx < s + win)
                wsym   = sym[in_win]
                pvc_f.append(int(np.any(wsym == "V")))
                vf_f.append(int(np.any(np.isin(wsym, ["[", "!"]))))
            s += strd
        if Xs:
            out.append({
                "record": rec,
                "X":   np.asarray(Xs, np.float32).reshape(-1, 5000),
                "pvc": np.asarray(pvc_f, np.int64),
                "vf":  np.asarray(vf_f,  np.int64),
            })
    return out


@torch.no_grad()
def fig_concept_annotation_consistency(models, device, out_dir, cudb_dir=None):
    """PVC_Ectopy concept vs annotated 'V' beats; VF risk vs annotated VF onset."""
    os.makedirs(out_dir, exist_ok=True)
    if cudb_dir is None:
        from data import CU_DATASET_DIR
        cudb_dir = CU_DATASET_DIR
    if not os.path.isdir(cudb_dir):
        print(f"[fig] CUDB dir not found: {cudb_dir} — skipping"); return {}

    recs = _parse_cudb_gt(cudb_dir)

    # The CUDB 'V'-beat annotation validates a ventricular-ectopy concept.
    # If that concept is no longer in the schema (e.g. replaced by
    # Fragmented_QRS), skip the concept panel and keep the VF-onset panel.
    pvc_idx = CONCEPT_NAMES.index("PVC_Ectopy") if "PVC_Ectopy" in CONCEPT_NAMES else None
    pvc_pred, pvc_gt, vf_pred, vf_gt = [], [], [], []

    for r in recs:
        Xt = torch.from_numpy(r["X"]).float().to(device)
        cp_sum = vf_sum = None
        for m in models:
            emb    = m.getEmbedding(Xt)
            tau    = getattr(m.cbm, "tau", 1.0)
            cp     = torch.sigmoid(m.cbm.concept_head(emb) / tau)
            clsp   = F.softmax(m.cbm.classifier(cp), -1).cpu().numpy()
            cp     = cp.cpu().numpy()
            cp_sum = cp if cp_sum is None else cp_sum + cp
            vf_sum = clsp[:, VF] if vf_sum is None else vf_sum + clsp[:, VF]
        cp_mean  = cp_sum / len(models)
        vf_mean  = vf_sum / len(models)
        if pvc_idx is not None:
            pvc_pred.append(cp_mean[:, pvc_idx]); pvc_gt.append(r["pvc"])
        vf_pred.append(vf_mean);              vf_gt.append(r["vf"])

    vf_pred  = np.concatenate(vf_pred);  vf_gt  = np.concatenate(vf_gt)

    def _auc(y, p):
        return float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else float("nan")

    panels = []
    if pvc_idx is not None:
        pvc_pred = np.concatenate(pvc_pred); pvc_gt = np.concatenate(pvc_gt)
        pvc_auc  = _auc(pvc_gt, pvc_pred)
        panels.append((pvc_gt, pvc_pred, "PVC_Ectopy vs annotated 'V' beats", pvc_auc))
    else:
        pvc_auc = float("nan")
    vf_auc  = _auc(vf_gt,  vf_pred)
    panels.append((vf_gt, vf_pred, "VF risk vs annotated VF onset", vf_auc))

    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 4.3), dpi=170)
    axes = np.atleast_1d(axes)
    for ax, (y, p, title, a) in zip(axes, panels):
        if len(np.unique(y)) > 1:
            fpr, tpr, _ = roc_curve(y, p)
            ax.plot(fpr, tpr, lw=2, color="#DC2626", label=f"AUC={a:.3f}")
        ax.plot([0, 1], [0, 1], ls="--", color=GRAY)
        ax.set(xlabel="FPR", ylabel="TPR", title=title)
        ax.legend(fontsize=9, loc="lower right")
    fig.suptitle("Concept ↔ CUDB annotation consistency", fontweight="bold")

    path = os.path.join(out_dir, "fig_concept_annotation_consistency.png")
    fig.tight_layout(); fig.savefig(path, dpi=170, bbox_inches="tight"); plt.close(fig)
    pd.DataFrame([{"pvc_vs_Vbeat_auc": pvc_auc, "vf_vs_onset_auc": vf_auc}]).to_csv(
        os.path.join(out_dir, "concept_annotation_consistency.csv"), index=False)
    print(f"[fig] CUDB annotation consistency -> {path}  (PVC={pvc_auc:.3f}, VF={vf_auc:.3f})")
    return {"pvc_auc": pvc_auc, "vf_auc": vf_auc}


# ---------------------------------------------------------------------------
# Figure 5 — Concept intervention
# ---------------------------------------------------------------------------

def _sort_intervention_df(df: pd.DataFrame) -> pd.DataFrame:
    """Order intervention rows for clinical readability.

    1st key — misclassified samples first (true_label != pred_label).
    2nd key — within a sample, the concept whose intervention most strongly
              pushes probability toward the TRUE class, i.e. the largest
              ΔP(true_label) = max_{c∈{0,1}} P_after(true) − P_original(true).
              This surfaces "which concept can most correct a wrong call" at
              the top of the file.
    """
    if df.empty:
        return df
    # BUG-FIX: np.choose requires integer indices. When the DataFrame is
    # reloaded from CSV (pd.read_csv), true_label becomes float64 → ValueError.
    true_lbl = df["true_label"].to_numpy().astype(np.int32)
    orig = np.choose(true_lbl, [df["original_prob_normal"].to_numpy(),
                                df["original_prob_pre_vf"].to_numpy(),
                                df["original_prob_vf"].to_numpy()])
    after1 = np.choose(true_lbl, [df["after_concept_1_normal"].to_numpy(),
                                  df["after_concept_1_pre_vf"].to_numpy(),
                                  df["after_concept_1_vf"].to_numpy()])
    after0 = np.choose(true_lbl, [df["after_concept_0_normal"].to_numpy(),
                                  df["after_concept_0_pre_vf"].to_numpy(),
                                  df["after_concept_0_vf"].to_numpy()])
    df = df.copy()
    df["delta_p_true"] = np.maximum(after1, after0) - orig
    df["is_misclassified"] = (df["true_label"] != df["pred_label"]).astype(int)
    df = df.sort_values(
        ["is_misclassified", "delta_p_true"],
        ascending=[False, False],
        kind="mergesort",          # stable: keeps per-sample grouping otherwise
    ).reset_index(drop=True)
    return df


def fig_concept_intervention_targeted(
    ensembles, cache, train_cache, raw_ds, device, out_dir,
    split="testData", top_k=3, bottom_k=3, n_samples=100, seed=42,
    n_representative=10,
):
    """Sample-level concept intervention with explicit selection metadata.

    Two CSVs per model:

    (1) intervention_{model}.csv — every sample (stratified subsample) × concept.
        Each row carries selection metadata so any subset (TP VF, high-conf,
        decision-boundary) can be filtered post-hoc:
          is_correct (TP), prediction_confidence, rank_within_class,
          decision_margin (top1−top2 prob).

    (2) intervention_representative_{model}.csv — per-class TRUE-POSITIVE samples
        ranked by prediction confidence (top `n_representative` each). These are
        the canonical "why did the model call this VF/Pre-VF" cases.

    Selection is deterministic given `seed`; nothing is randomly hidden.
    """
    os.makedirs(out_dir, exist_ok=True)

    rec_names = sorted(raw_ds[split].keys())
    fname_map, widx_map = [], []
    for fname in rec_names:
        T = len(np.asarray(raw_ds[split][fname]["Y"]).ravel())
        fname_map.extend([fname] * T)
        widx_map.extend(range(T))
    fname_map = np.array(fname_map)
    widx_map  = np.array(widx_map, dtype=np.int32)

    X_all = np.concatenate([
        np.asarray(raw_ds[split][f]["X"], np.float32).reshape(-1, 5000)
        for f in rec_names
    ])

    rng         = np.random.default_rng(seed)
    all_results = {}

    for mn, models in ensembles.items():
        labels   = cache[mn][2]
        clsp     = cache[mn][1]                       # (N, 3)
        cp_vals  = cache[mn][0]                       # (N, C)
        pred_lbl = clsp.argmax(axis=1)
        N        = len(labels)

        # ── per-sample selection metadata (computed on the full set) ──────────
        confidence = clsp.max(axis=1)                                  # top-1 prob
        sorted_p   = np.sort(clsp, axis=1)
        margin     = sorted_p[:, -1] - sorted_p[:, -2]                 # decision margin
        is_correct = (pred_lbl == labels).astype(int)
        # rank within each TRUE class by confidence (1 = most confident)
        rank_in_class = np.full(N, -1, dtype=int)
        for cls in range(3):
            idx_c = np.where(labels == cls)[0]
            order = idx_c[np.argsort(-confidence[idx_c])]
            rank_in_class[order] = np.arange(1, len(order) + 1)

        # ── (2) representative set: per-class TP, top confidence ──────────────
        rep_idx = []
        for cls in range(3):
            tp_c = np.where((labels == cls) & (pred_lbl == cls))[0]
            tp_c = tp_c[np.argsort(-confidence[tp_c])][:n_representative]
            rep_idx.extend(tp_c.tolist())
        rep_idx = np.array(sorted(rep_idx), dtype=int)

        # ── subsample for the full CSV (stratified, deterministic) ────────────
        if n_samples is not None and N > n_samples:
            chosen = []
            for cls in range(3):
                idx_c = np.where(labels == cls)[0]
                k     = max(1, round(n_samples * len(idx_c) / N))
                chosen.append(rng.choice(idx_c, min(k, len(idx_c)), replace=False))
            sub = np.sort(np.concatenate(chosen))
        else:
            sub = np.arange(N)
        # always include representative samples in the full CSV
        sub = np.union1d(sub, rep_idx)

        print(f"\n[intervention] {mn}  N_total={N}  N_sampled={len(sub)}  "
              f"N_representative={len(rep_idx)}")

        def _build_rows(idx_set, tag):
            M = len(idx_set)
            X_sub = X_all[idx_set]
            prob_p1 = np.zeros((NUM_CONCEPTS, M, 3), np.float32)
            prob_p0 = np.zeros((NUM_CONCEPTS, M, 3), np.float32)
            for ci in range(NUM_CONCEPTS):
                _, i1 = _batch_intervention(models, X_sub, ci, 1.0, device)
                _, i0 = _batch_intervention(models, X_sub, ci, 0.0, device)
                prob_p1[ci] = i1
                prob_p0[ci] = i0
            rows = []
            for ci in range(NUM_CONCEPTS):
                cname = CONCEPT_NAMES[ci]
                for j, n in enumerate(idx_set):
                    rows.append({
                        "file_name":              fname_map[n],
                        "window_idx":             int(widx_map[n]),
                        "true_label":             int(labels[n]),
                        "pred_label":             int(pred_lbl[n]),
                        # ── selection metadata ───────────────────────────────
                        "is_correct":             int(is_correct[n]),
                        "prediction_confidence":  round(float(confidence[n]), 4),
                        "decision_margin":        round(float(margin[n]),     4),
                        "rank_within_class":      int(rank_in_class[n]),
                        "selection_set":          tag,
                        # ── concept + probabilities ──────────────────────────
                        "concept_name":           cname,
                        "original_concept_value": round(float(cp_vals[n, ci]), 4),
                        "original_prob_normal":   round(float(clsp[n, 0]),     4),
                        "original_prob_pre_vf":   round(float(clsp[n, 1]),     4),
                        "original_prob_vf":       round(float(clsp[n, 2]),     4),
                        "prob_if_concept_1":      round(float(prob_p1[ci, j, VF]), 4),
                        "prob_if_concept_0":      round(float(prob_p0[ci, j, VF]), 4),
                        "after_concept_1_normal": round(float(prob_p1[ci, j, 0]), 4),
                        "after_concept_1_pre_vf": round(float(prob_p1[ci, j, 1]), 4),
                        "after_concept_1_vf":     round(float(prob_p1[ci, j, 2]), 4),
                        "after_concept_0_normal": round(float(prob_p0[ci, j, 0]), 4),
                        "after_concept_0_pre_vf": round(float(prob_p0[ci, j, 1]), 4),
                        "after_concept_0_vf":     round(float(prob_p0[ci, j, 2]), 4),
                    })
            return rows

        # (1) full CSV
        full_rows = _build_rows(sub, tag="stratified_subsample")
        df_full   = pd.DataFrame(full_rows)
        df_full   = _sort_intervention_df(df_full)
        out_full  = os.path.join(out_dir, f"intervention_{mn}.csv")
        df_full.to_csv(out_full, index=False)
        print(f"[csv] intervention {mn} ({len(df_full):,} rows) -> {out_full}")

        # (1b) VF MISS-CASE summary: True=VF but Pred!=VF, ranked by how much
        #      intervening on a concept raises P(VF). Surfaces "which concept
        #      would have rescued a missed VF".
        miss = df_full[(df_full["true_label"] == VF) &
                       (df_full["pred_label"] != VF)].copy()
        if len(miss):
            miss["delta_p_vf"] = (
                np.maximum(miss["after_concept_1_vf"], miss["after_concept_0_vf"])
                - miss["original_prob_vf"]
            )
            miss = miss.sort_values("delta_p_vf", ascending=False)
            cols = ["file_name", "window_idx", "true_label", "pred_label",
                    "concept_name", "original_prob_vf",
                    "after_concept_1_vf", "after_concept_0_vf", "delta_p_vf"]
            out_miss = os.path.join(out_dir, f"vf_miss_intervention_{mn}.csv")
            miss[cols].to_csv(out_miss, index=False)
            n_cases = miss[["file_name", "window_idx"]].drop_duplicates().shape[0]
            print(f"[csv] VF miss-case intervention {mn}: {n_cases} missed-VF "
                  f"windows, {len(miss)} rows -> {out_miss}")

        # (2) representative CSV (per-class TP, top confidence)
        if len(rep_idx):
            rep_rows = _build_rows(
                rep_idx, tag="representative_TP_high_confidence"
            )
            df_rep  = _sort_intervention_df(pd.DataFrame(rep_rows))
            df_rep["intervention_type"] = df_rep["true_label"].map(
                {0: "TP_Normal", 1: "TP_Pre-VF", 2: "TP_VF"}
            )
            df_rep["selection_reason"] = (
                "per-class true-positive, ranked by prediction confidence "
                f"(top {n_representative})"
            )
            out_rep = os.path.join(out_dir, f"intervention_representative_{mn}.csv")
            df_rep.to_csv(out_rep, index=False)
            print(f"[csv] representative intervention {mn} "
                  f"({len(df_rep):,} rows) -> {out_rep}")

        all_results[mn] = df_full

    return all_results


# ---------------------------------------------------------------------------
# Table — baselines with multi-seed mean ± std
# ---------------------------------------------------------------------------





# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def make_all_figures(config_path="config.yaml"):
    import json as _json
    from utils import load_config, resolve
    from utils import Paths, load_vf_dataset
    from train import _load_e2e_models

    cfg              = load_config(config_path)
    base_dir, model_list, seeds, hp = resolve(cfg)
    device           = torch.device(hp.device if torch.cuda.is_available() else "cpu")
    fig_cfg          = cfg.get("figures", {})
    split            = fig_cfg.get("split", "testData")
    risk_cfg         = fig_cfg.get("risk", {})

    run = {k: fig_cfg.get(k, default) for k, default in [
        ("auroc_auprc",                    True),
        ("risk_curves",                    True),
        ("concept_heatmap_shap",           True),
        ("concept_annotation_consistency", True),
        ("intervention",                   True),
        ("table_baselines",                True),
        ("concept_accuracy",               True),
    ]}

    paths   = Paths.from_base(base_dir)
    raw_ds  = load_vf_dataset(paths)
    fig_dir = os.path.join(paths.log_dir, "paper_figures")
    os.makedirs(fig_dir, exist_ok=True)

    # Load thresholds pre-computed by step4_test_e2e (avoids re-running on trainData)
    stored_thresholds = {}
    for mn in model_list:
        metrics_path = os.path.join(
            paths.log_dir, "risk_value_results_e2e", mn, "test_metrics.json"
        )
        if os.path.isfile(metrics_path):
            with open(metrics_path) as _f:
                stored_thresholds[mn] = _json.load(_f).get("threshold")
            print(f"[threshold] {mn}: loaded thr={stored_thresholds[mn]:.4f} from {metrics_path}")
        else:
            print(f"[threshold] {mn}: test_metrics.json not found — will recompute from trainData")

    # ── Load per-seed ensembles ───────────────────────────────────────────────
    # seed_ensembles[seed][model] = list of fold models for that seed
    seed_ensembles = {}
    for s in seeds:
        seed_ensembles[s] = {}
        for mn in model_list:
            seed_ensembles[s][mn] = _load_e2e_models(mn, paths, device, seed=s)

    # Primary ensemble for figures = first seed (representative single run)
    primary_seed = seeds[0]
    ensembles    = seed_ensembles[primary_seed]

    # collect outputs once per model (primary seed) for figures
    cache       = {mn: _collect_outputs(models, raw_ds, split,       device)
                   for mn, models in ensembles.items()}
    train_cache = {mn: _collect_outputs(models, raw_ds, "trainData", device)
                   for mn, models in ensembles.items()}

    print(f"\n[write_figure] output dir : {fig_dir}")
    print(f"[write_figure] seeds       : {seeds}  (figures use seed={primary_seed})")
    print(f"[write_figure] enabled    : {[k for k, v in run.items() if v]}\n")

    # ── Concept GT-label diagnostic (model-independent; runs once) ───────────
    # Answers whether reversed concept importance stems from label generation
    # (R-peak failure on VF) rather than the importance computation.
    from concepts import diagnose_concept_labels
    diagnose_concept_labels(
        raw_ds, out_csv=os.path.join(fig_dir, "concept_label_diagnostic.csv")
    )

    if run["auroc_auprc"]:
        fig_auroc_auprc(cache, fig_dir, model_order=model_list)

    if run["table_baselines"]:
        if len(seeds) > 1:
            # multi-seed: compute per-seed caches → mean ± std
            # (reuse primary-seed cache to avoid recomputation)
            seed_caches = {primary_seed: cache}
            for s in seeds:
                if s == primary_seed:
                    continue
                seed_caches[s] = {
                    mn: _collect_outputs(ms, raw_ds, split, device)
                    for mn, ms in seed_ensembles[s].items()
                }
            table_baselines_multiseed(
                seed_caches, raw_ds,
                os.path.join(fig_dir, "table_baselines_mean_std.csv"),
                split=split, model_order=model_list,
            )
        else:
            table_baselines(
                cache, raw_ds,
                os.path.join(fig_dir, "table_baselines.csv"), split=split,
            )

    # ── Per-model figures (risk curves, annotation consistency) ─────────────
    for mn, models in ensembles.items():
        sub          = os.path.join(fig_dir, mn)
        has_concepts = getattr(models[0], "has_concepts", True)
        if not has_concepts:
            print(f"[write_figure] {mn}: no concept bottleneck — skipping concept figures")

        if run["risk_curves"]:
            fig_risk_curves(models, raw_ds, hp, device,
                            out_dir    = os.path.join(sub, "risk_curves"),
                            split      = split,
                            threshold  = stored_thresholds.get(mn),
                            fp_limit   = risk_cfg.get("fp_limit",   0.01),
                            thr_min    = risk_cfg.get("thr_min",    0.05),
                            thr_max    = risk_cfg.get("thr_max",    0.72),
                            thr_step   = risk_cfg.get("thr_step",   0.02),
                            stride_sec = risk_cfg.get("stride_sec", 5.0),
                            max_plots  = risk_cfg.get("max_plots",  20))

        # concept_annotation_consistency disabled — uncomment to re-enable
        # if has_concepts and run["concept_annotation_consistency"]:
        #     fig_concept_annotation_consistency(models, device, sub)

    # ── Multi-model concept figures (called once for all CBM models) ─────────
    concept_ensembles = {mn: ms for mn, ms in ensembles.items()
                         if getattr(ms[0], "has_concepts", True)}
    concept_cache       = {mn: cache[mn]       for mn in concept_ensembles}
    concept_train_cache = {mn: train_cache[mn] for mn in concept_ensembles}

    concept_dir = os.path.join(fig_dir, "concept_analysis")

    # Concept prediction accuracy (ĉ vs GT c) + train/test GT prevalence.
    # Prevalence is model-independent; accuracy needs the CBM concept heads.
    if run["concept_accuracy"]:
        fig_concept_prevalence_train_test(raw_ds, concept_dir)        # GT label prevalence
        if concept_ensembles:
            fig_concept_accuracy(concept_ensembles, concept_cache, raw_ds,
                                 concept_dir, split=split)            # ĉ vs GT AUROC
            fig_predicted_concept_activation(concept_ensembles, concept_cache,
                                             concept_dir, split=split)  # inferred ĉ by class

    if concept_ensembles:
        if run["concept_heatmap_shap"]:
            fig_concept_importance_heatmap(
                concept_ensembles, concept_cache, concept_train_cache,
                out_dir  = concept_dir,
                top_k    = fig_cfg.get("concept_top_k",    3),
                bottom_k = fig_cfg.get("concept_bottom_k", 3),
            )
        if run["intervention"]:
            fig_concept_intervention_targeted(
                concept_ensembles, concept_cache, concept_train_cache,
                raw_ds, device,
                out_dir    = concept_dir,
                split      = split,
                top_k      = fig_cfg.get("concept_top_k",    3),
                bottom_k   = fig_cfg.get("concept_bottom_k", 3),
                n_samples  = fig_cfg.get("intervention_n_samples", 100),
                seed       = fig_cfg.get("intervention_seed",      42),
            )

    print(f"\n[done] all figures under {fig_dir}")


if __name__ == "__main__":
    _parser = argparse.ArgumentParser(
        description="Generate paper figures/tables from config.yaml")
    _parser.add_argument("--config", default="config.yaml")
    make_all_figures(_parser.parse_args().config)
