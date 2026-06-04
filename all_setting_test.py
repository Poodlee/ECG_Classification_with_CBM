"""all_setting_test.py — unified eCBM experiment runner.

통합 목적
---------
기존 run_parallel.py / analyze_epochs.py / sweep_ecbm.py 를 하나로 합침.
모든 eCBM 변종을 긴 epoch (max_epochs)으로 병렬 학습하고,
Early stopping으로 적정 epoch을 자동 결정한 다음,
학습 곡선 분석 → 최적 세팅 권고 → 평가 결과 CSV 까지 한 파이프라인에서 수행.

모드
----
    (기본)          모든 등록 모델 병렬 학습 + 곡선 분석 + 평가
    --ecbm_only     eCBM 변종 14개만 학습
    --eval_only     기존 체크포인트로 평가/figure만
    --analyze_only  기존 로그 파일에서 학습 곡선 분석만 (재학습 없음)
    --sweep_cw      concept_loss_weight 스윕 (2-stage 캐시 기반, 빠름)

GPU 환경
--------
H100 80 GB / FP16 AMP / batch=128 → 모델당 ~4 GB
기본 N_PARALLEL=18 → ~72 GB 사용

Usage
-----
    # eCBM 변종 14개, 최대 80 epoch, early stopping
    python all_setting_test.py --ecbm_only --max_epochs 80

    # 전체 모델 (baselines 포함)
    python all_setting_test.py --max_epochs 80

    # 기존 체크포인트로 평가만
    python all_setting_test.py --eval_only

    # 로그 파싱 + 학습 곡선 분석만 (학습 없음)
    python all_setting_test.py --analyze_only

    # concept_loss_weight 스윕
    python all_setting_test.py --sweep_cw --cw 0,0.05,0.1,0.2,0.3,0.5,1 --seeds 42
"""
from __future__ import annotations

import argparse
import contextlib
import multiprocessing as mp
import os
import re
import sys
import time
import traceback
import types
import warnings
from dataclasses import dataclass, field
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ── GPU 모니터링 ─────────────────────────────────────────────────────────
try:
    import pynvml
    pynvml.nvmlInit()
    _NVML = pynvml.nvmlDeviceGetHandleByIndex(0)
    NVML_OK = True
except Exception:
    NVML_OK = False


def _gpu_used_gb() -> float:
    return pynvml.nvmlDeviceGetMemoryInfo(_NVML).used / 1024**3 if NVML_OK else float("nan")


def _gpu_util_pct() -> int:
    return pynvml.nvmlDeviceGetUtilizationRates(_NVML).gpu if NVML_OK else -1


# ── Rich ─────────────────────────────────────────────────────────────────
try:
    from rich.console import Console
    from rich.live import Live
    from rich.table import Table
    from rich.text import Text
    RICH = True
except ImportError:
    RICH = False

DEVICE = "cuda:0"
LOG_DIR = os.path.join("logs", "parallel")
CURVE_DIR = os.path.join("logs", "epoch_analysis")
RESULTS_CSV = os.path.join("logs", "paper_figures", "parallel_run_results.csv")

# ── 모델 목록 ─────────────────────────────────────────────────────────────
ECBM_VARIANTS = [
    "ecbm", "ecbm_shallow",                              # baseline
    "ecbm_lite", "ecbm_residual", "ecbm_skip",           # topology
    "ecbm_deep", "ecbm_wide", "ecbm_gate",               # depth / width / gate
    "ecbm_bn", "ecbm_noema", "ecbm_dropout",             # norm / temporal / regularization
    "ecbm_attn", "ecbm_sparse", "ecbm_orth",             # CBM literature
]
BASELINE_MODELS = [
    "resnet", "vit", "ecgfounder_lstm",
    "resnet_concept", "vit_concept",
    "ecgfounder_linear",
]


# ==========================================================================
# 학습 로그 파서 — 학습 곡선 추출 + 최적 epoch 분석
# ==========================================================================

def _smooth(arr: np.ndarray, w: int = 5) -> np.ndarray:
    if len(arr) < w:
        return arr.copy()
    pad = np.pad(arr, (w // 2, w // 2), mode="edge")
    return np.convolve(pad, np.ones(w) / w, mode="valid")[: len(arr)]


def parse_training_log(log_path: str) -> pd.DataFrame:
    """worker 로그 파일 → fold × epoch 학습 곡선 DataFrame."""
    records = []
    early_stops: dict[int, int] = {}  # fold → stopped epoch

    for line in open(log_path, errors="replace"):
        # 일반 epoch 행
        m = re.search(
            r"fold\s*(\d+)\].*ep=(\d+)\s+tr=([\d.]+)\s+va=([\d.]+)", line
        )
        if m:
            records.append({
                "fold": int(m.group(1)), "epoch": int(m.group(2)),
                "tr": float(m.group(3)), "va": float(m.group(4)),
            })
        # early stop 행
        es = re.search(r"Early stop ep=(\d+).*fold\s*(\d+)\]|fold\s*(\d+).*Early stop ep=(\d+)", line)
        if es:
            ep_ = int(es.group(1) or es.group(4))
            fo_ = int(es.group(2) or es.group(3))
            early_stops[fo_] = ep_

    df = pd.DataFrame(records)
    if df.empty:
        return df
    df["early_stopped"] = df.apply(
        lambda r: early_stops.get(int(r["fold"]), None) == r["epoch"], axis=1
    )
    return df


def analyze_curves(df: pd.DataFrame, model_name: str,
                   overfit_delta: float = 0.005) -> dict:
    """fold-평균 학습 곡선에서 best / overfit / recommended epoch 자동 판정."""
    if df.empty:
        return {"model": model_name, "best_epoch": None,
                "overfit_epoch": None, "recommended": None,
                "actual_stop_epoch": None}

    agg = (df.groupby("epoch")
             .agg(va_mean=("va", "mean"), va_std=("va", "std"),
                  tr_mean=("tr", "mean"), tr_std=("tr", "std"))
             .reset_index())

    epochs    = agg["epoch"].values
    va_smooth = _smooth(agg["va_mean"].values)
    best_idx  = int(np.nanargmin(agg["va_mean"].values))
    best_ep   = int(epochs[best_idx])
    best_val  = float(agg["va_mean"].values[best_idx])
    actual_stop = int(epochs[-1])

    overfit_ep = None
    for i in range(best_idx, len(epochs)):
        if va_smooth[i] > best_val * (1 + overfit_delta):
            overfit_ep = int(epochs[i])
            break

    recommended = max(1, best_ep + 3)  # 약간의 여유 추가

    return {
        "model": model_name,
        "best_epoch": best_ep,
        "overfit_epoch": overfit_ep,
        "recommended": recommended,
        "actual_stop_epoch": actual_stop,
        "best_va_loss": round(best_val, 4),
        "final_tr_loss": round(float(agg["tr_mean"].values[-1]), 4),
        "train_val_gap": round(
            float(agg["tr_mean"].values[-1] - agg["va_mean"].values[-1]), 4
        ),
        "_agg": agg,
    }


def plot_curves(result: dict, out_dir: str):
    """모델별 train/val 손실 곡선 2-panel 저장."""
    agg = result.get("_agg")
    if agg is None or len(agg) == 0:
        return

    mn     = result["model"]
    best   = result["best_epoch"]
    ofit   = result["overfit_epoch"]
    rec    = result["recommended"]
    epochs = agg["epoch"].values

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0), dpi=150)
    for ax, (y_col, s_col, label, color, title) in zip(axes, [
        ("tr_mean", "tr_std", "Train", "#2563EB", "Training loss"),
        ("va_mean", "va_std", "Val",   "#DC2626", "Validation loss"),
    ]):
        ym, ys = agg[y_col].values, agg[s_col].fillna(0).values
        ax.plot(epochs, ym, lw=2, color=color, label=label)
        ax.fill_between(epochs, ym - ys, ym + ys, alpha=0.18, color=color)

        if best:
            ax.axvline(best, ls="--", lw=1.3, color="#059669",
                       label=f"best ep={best}")
        if ofit:
            ax.axvline(ofit, ls="--", lw=1.3, color="#EA580C",
                       label=f"overfit ep={ofit}")
        if rec and rec != best:
            ax.axvline(rec, ls=":", lw=1.5, color="#7C3AED",
                       label=f"rec ep={rec}")

        ax.set_xlabel("Epoch"); ax.set_title(title, fontweight="bold")
        ax.legend(fontsize=7); ax.grid(True, alpha=0.3, ls="--")

    fig.suptitle(
        f"{mn}  |  best_ep={best}  overfit={ofit}  → rec={rec}",
        fontweight="bold", fontsize=9,
    )
    fig.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    fig.savefig(os.path.join(out_dir, f"{mn}_curves.png"), bbox_inches="tight")
    plt.close(fig)


def run_analyze_only(model_list: list, overfit_delta: float = 0.005):
    """기존 로그 파일을 파싱해서 학습 곡선 분석 + 권고 epoch 출력."""
    os.makedirs(CURVE_DIR, exist_ok=True)
    results = []

    for mn in model_list:
        log_path = os.path.join(LOG_DIR, f"{mn}.log")
        if not os.path.isfile(log_path):
            print(f"  [skip] {mn}: log not found ({log_path})")
            continue

        df = parse_training_log(log_path)
        if df.empty:
            print(f"  [skip] {mn}: empty log")
            continue

        res = analyze_curves(df, mn, overfit_delta)
        plot_curves(res, CURVE_DIR)
        res_clean = {k: v for k, v in res.items() if k != "_agg"}
        results.append(res_clean)
        print(
            f"  {mn:<18}  best_ep={res['best_epoch']:<4}  "
            f"overfit={res['overfit_epoch'] or 'N/A':<5}  "
            f"→ recommended={res['recommended']:<4}  "
            f"(stopped_at={res['actual_stop_epoch']})"
        )

    if results:
        df_rec = pd.DataFrame(results).drop(columns=["_agg"], errors="ignore")
        rec_csv = os.path.join(CURVE_DIR, "epoch_recommendations.csv")
        df_rec.to_csv(rec_csv, index=False)
        print(f"\n[curves] recommendations → {rec_csv}")
        print(f"[curves] plots → {CURVE_DIR}/")

        if RICH:
            from rich.console import Console
            from rich.table import Table as RTable
            con = Console()
            rt = RTable(title="Epoch Analysis: Recommendations", show_lines=True)
            rec_cols = ["model", "best_epoch", "overfit_epoch", "recommended",
                        "actual_stop_epoch", "best_va_loss", "train_val_gap"]
            for c in rec_cols:
                rt.add_column(c, justify="right" if c != "model" else "left")
            for r in results:
                rt.add_row(*[str(r.get(c, "—")) for c in rec_cols])
            con.print(rt)

    return results


# ==========================================================================
# Worker — 서브 프로세스에서 모델 하나 학습
# ==========================================================================

def _worker(model_name: str, config_path: str, seeds: list,
            max_epochs: int, queue: mp.Queue):
    import builtins, copy

    os.makedirs(LOG_DIR, exist_ok=True)
    log_path = os.path.join(LOG_DIR, f"{model_name}.log")
    open(log_path, "w").close()  # 로그 초기화

    orig_print = builtins.print

    def _send(status, fold=0, epoch=0, tr=0.0, va=0.0, seed=None):
        queue.put(dict(model=model_name, status=status,
                       fold=fold, epoch=epoch, tr=tr, va=va, seed=seed))

    def _patched_print(*args, **kw):
        msg = " ".join(str(a) for a in args)
        m = re.search(r"fold\s*(\d+)\].*ep=(\d+)\s+tr=([\d.]+)\s+va=([\d.]+)", msg)
        if m:
            _send("training",
                  fold=int(m.group(1)), epoch=int(m.group(2)),
                  tr=float(m.group(3)), va=float(m.group(4)))
        with open(log_path, "a") as f:
            orig_print(*args, **kw, file=f)

    builtins.print = _patched_print

    try:
        from utils import load_config, resolve
        cfg = load_config(config_path)
        cfg = copy.deepcopy(cfg)
        cfg["models"]                         = [model_name]
        cfg["seeds"]                          = seeds
        cfg["hparams"]["warning_epochs"]      = max_epochs
        cfg["hparams"]["device"]              = DEVICE
        cfg["hparams"]["num_workers"]         = 0    # subprocess + CUDA 안전
        _, _, seed_list, hp = resolve(cfg)

        from train import step1_e2e
        _send("starting")
        base_dir = os.path.abspath(os.environ.get("VF_CBM_BASE_DIR", "."))
        for s in seed_list:
            hp_s               = types.SimpleNamespace(**vars(hp))
            hp_s.seed          = s
            hp_s.device        = DEVICE
            hp_s.warning_epochs = max_epochs
            _send("training", seed=s)
            step1_e2e(base_dir, [model_name], hp_s)

        _send("done")

    except Exception:
        tb = traceback.format_exc()
        with open(log_path, "a") as f:
            f.write(f"\n=== TRACEBACK ===\n{tb}\n")
        queue.put(dict(model=model_name, status="ERROR",
                       fold=0, epoch=0, tr=0.0, va=0.0, error=tb))
    finally:
        builtins.print = orig_print


# ==========================================================================
# 실시간 Rich 테이블
# ==========================================================================

STATUS_STYLE = {
    "queued":   "dim",
    "starting": "yellow",
    "training": "cyan",
    "done":     "bold green",
    "ERROR":    "bold red",
}


@dataclass
class ModelState:
    model:  str
    status: str = "queued"
    fold:   int = 0
    epoch:  int = 0
    tr:     float = 0.0
    va:     float = 0.0
    seed:   Optional[int] = None
    error:  str = ""
    start:  float = field(default_factory=time.time)

    @property
    def elapsed(self) -> str:
        s = time.time() - self.start
        return f"{int(s//60)}m{int(s%60):02d}s"


def _make_table(states: dict, max_epochs: int) -> "Table":
    used = _gpu_used_gb()
    util = _gpu_util_pct()
    gpu_s = f"{used:.1f}/{80:.0f}GB ({util}%)" if NVML_OK else "n/a"

    t = Table(
        title=f"[bold]eCBM Structure Search[/bold]  GPU {gpu_s}  "
              f"[dim](early stopping: patience from config)[/dim]",
        show_lines=False, header_style="bold white",
    )
    t.add_column("Model",            min_width=18)
    t.add_column("Status",           min_width=9)
    t.add_column("Seed",             justify="right", min_width=5)
    t.add_column("Fold",             justify="right", min_width=5)
    t.add_column(f"Ep/max",          justify="right", min_width=7)
    t.add_column("Train ↓",          justify="right", min_width=8)
    t.add_column("Val ↓",            justify="right", min_width=8)
    t.add_column("Elapsed",          justify="right", min_width=8)

    for mn, s in sorted(states.items()):
        style = STATUS_STYLE.get(s.status, "white")
        t.add_row(
            mn,
            Text(s.status, style=style),
            str(s.seed) if s.seed else "—",
            str(s.fold) if s.fold else "—",
            str(s.epoch) if s.epoch else "—",
            f"{s.tr:.4f}" if s.epoch else "—",
            f"{s.va:.4f}" if s.epoch else "—",
            s.elapsed,
            style="dim" if s.status == "queued" else "",
        )

    done = sum(1 for s in states.values() if s.status == "done")
    err  = sum(1 for s in states.values() if s.status == "ERROR")
    t.caption = f"{done}/{len(states)} done · {err} errors · {time.strftime('%H:%M:%S')}"
    return t


# ==========================================================================
# 병렬 학습 디스패처
# ==========================================================================

def run_training(model_list: list, config_path: str, seeds: list,
                 max_epochs: int, n_parallel: int) -> dict:

    ctx       = mp.get_context("spawn")
    queue     = ctx.Queue()
    states    = {mn: ModelState(mn) for mn in model_list}
    remaining = list(model_list)
    running: dict[str, mp.Process] = {}

    def _launch():
        while remaining and len(running) < n_parallel:
            mn = remaining.pop(0)
            p  = ctx.Process(
                target=_worker,
                args=(mn, config_path, seeds, max_epochs, queue),
                daemon=True,
            )
            p.start()
            running[mn] = p
            states[mn].status = "starting"
            states[mn].start  = time.time()

    _launch()

    def _drain():
        while not queue.empty():
            msg = queue.get_nowait()
            mn  = msg["model"]
            s   = states[mn]
            s.status = msg["status"]
            if msg.get("fold"):  s.fold  = msg["fold"]
            if msg.get("epoch"): s.epoch = msg["epoch"]
            if msg.get("tr"):    s.tr    = msg["tr"]
            if msg.get("va"):    s.va    = msg["va"]
            if msg.get("seed"):  s.seed  = msg["seed"]
            if msg.get("error"): s.error = msg["error"]
            if s.status in ("done", "ERROR"):
                p = running.pop(mn, None)
                if p: p.join(timeout=10)
                _launch()

    if RICH:
        con = Console()
        with Live(console=con, refresh_per_second=2) as live:
            while running or remaining:
                _drain()
                live.update(_make_table(states, max_epochs))
                time.sleep(0.4)
            _drain()
            live.update(_make_table(states, max_epochs))
    else:
        while running or remaining:
            _drain()
            done = sum(1 for s in states.values() if s.status == "done")
            print(f"\r[{time.strftime('%H:%M:%S')}] "
                  f"{done}/{len(model_list)} done  "
                  f"running: {list(running)[:4]}   ",
                  end="", flush=True)
            time.sleep(2)
        print()

    errors = {mn: s.error for mn, s in states.items() if s.status == "ERROR"}
    if errors:
        print("\n=== ERRORS ===")
        for mn, tb in errors.items():
            print(f"  {mn}: {tb[:300]}")
            print(f"  → 전체 로그: {LOG_DIR}/{mn}.log")

    return states


# ==========================================================================
# 평가 + 결과 CSV (paper-ready, Mean ± Std)
# ==========================================================================

def run_eval_and_figures(config_path: str,
                         out_csv: str = RESULTS_CSV):
    import torch
    import analysis
    import evaluate
    from utils import Paths, load_vf_dataset
    from utils import load_config, resolve
    from train import _load_e2e_models

    cfg = load_config(config_path)
    _, model_list, seeds, hp = resolve(cfg)
    hp.device = DEVICE

    print(f"\n{'='*60}")
    print("평가 (step4_test_e2e) + 결과 저장")
    print(f"{'='*60}")

    from train import step4_test_e2e
    step4_test_e2e(os.path.abspath("."), model_list, hp, seeds=seeds)

    device = torch.device(DEVICE)
    paths  = Paths.from_base(os.path.abspath("."))
    raw_ds = load_vf_dataset(paths)
    split  = cfg.get("figures", {}).get("split", "testData")

    seed_ensembles: dict[int, dict] = {}
    for s in seeds:
        seed_ensembles[s] = {}
        for mn in model_list:
            try:
                seed_ensembles[s][mn] = _load_e2e_models(mn, paths, device, seed=s)
            except Exception as e:
                print(f"  [warn] {mn} seed={s}: {e}")

    seed_caches: dict[int, dict] = {}
    for s, ens in seed_ensembles.items():
        seed_caches[s] = {
            mn: evaluate._collect_outputs(ms, raw_ds, split, device)
            for mn, ms in ens.items()
        }

    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    evaluate.table_baselines_multiseed(
        seed_caches, raw_ds,
        out_csv=out_csv,
        split=split,
        model_order=model_list,
    )
    print(f"\n[결과] → {out_csv}")

    if RICH:
        df = pd.read_csv(out_csv)
        con = Console()
        rt = Table(title="parallel_run_results.csv (핵심 지표)", show_lines=True)
        cols = ["Model", "Accuracy", "Macro F1", "Macro AUROC", "Macro AUPRC"]
        for c in cols:
            rt.add_column(c, min_width=14, justify="right" if c != "Model" else "left")
        for _, row in df.iterrows():
            rt.add_row(*[str(row.get(c, "—")) for c in cols])
        con.print(rt)

    print("\nFigure 생성 (analysis.py) ...")
    analysis.make_all_figures(config_path)


# ==========================================================================
# Concept-loss-weight 스윕 (2-stage 캐시 기반, 빠른 상대 비교)
# ==========================================================================

def run_sweep_cw(cw_list: list, seeds: list, epochs: int,
                 backbone: str = "ecgfounder_linear_probe",
                 out_csv: str = "logs/paper_figures/sweep_cw_results.csv"):
    """concept_loss_weight 스윕 — 2-stage 캐시 임베딩 사용, 빠른 실행."""
    import torch, torch.nn.functional as F
    from sklearn.metrics import (
        accuracy_score, f1_score, roc_auc_score, average_precision_score,
    )
    from train import WarningDataset
    from models.cbm_heads import ConfigurableCBM
    from concepts import NUM_CONCEPTS
    import glob

    PROC = "processed_data"
    device = torch.device(DEVICE)

    def _load_cache():
        sta = np.load(os.path.join(PROC, f"cbm_status_{backbone}.npy"),
                      allow_pickle=True).item()
        ext = np.load(os.path.join(PROC, f"cbm_ext_{backbone}.npy"),
                      allow_pickle=True).item()
        lab = np.load(os.path.join(PROC, f"cbm_label_{backbone}.npy"),
                      allow_pickle=True).item()
        return sta, ext, lab

    def _metrics(probs, y):
        pred = probs.argmax(1)
        aus, aps = [], []
        for c in range(3):
            yc = (y == c).astype(int)
            if yc.min() == yc.max():
                continue
            aus.append(roc_auc_score(yc, probs[:, c]))
            aps.append(average_precision_score(yc, probs[:, c]))
        return {
            "acc":   round(accuracy_score(y, pred), 4),
            "f1":    round(f1_score(y, pred, average="macro", zero_division=0), 4),
            "auroc": round(float(np.mean(aus)), 4) if aus else float("nan"),
            "auprc": round(float(np.mean(aps)), 4) if aps else float("nan"),
        }

    def _run_one(cw, tr_ds, te_ds, sdim, seed):
        torch.manual_seed(seed); np.random.seed(seed)
        cfg = dict(concept_hidden=128, concept_dropout=0.1,
                   head="linear", head_hidden=64, tau_init=1.0)
        m = ConfigurableCBM(sdim, NUM_CONCEPTS, **cfg).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=5e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            opt, T_0=max(5, epochs // 3), eta_min=1e-5)
        dl  = torch.utils.data.DataLoader(tr_ds, 128, shuffle=True)
        scaler  = torch.cuda.amp.GradScaler()
        amp_ctx = torch.cuda.amp.autocast(dtype=torch.float16)
        # Same two-variable early stopping as train_e2e_kfold.
        # best_va   → absolute best, triggers param save.
        # pat_va    → patience anchor, resets only when Δ > min_delta.
        best_va, best_params = float("inf"), None
        pat_va    = float("inf")
        patience  = 12
        min_delta = 0.01    # calibrated epsilon (see training.py comments)
        no_imp    = 0

        for ep in range(1, epochs + 1):
            m.train()
            for sta, cgt, y in dl:
                sta, cgt, y = (sta.to(device), cgt.to(device), y.to(device))
                opt.zero_grad(set_to_none=True)
                with amp_ctx:
                    rlo, clo = m(sta)
                    loss = F.cross_entropy(rlo, y)
                    if clo is not None and cw > 0:
                        loss = loss + cw * F.binary_cross_entropy_with_logits(clo, cgt)
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            # quick val loss
            m.eval(); va_l = 0.0
            with torch.no_grad():
                for sta, cgt, y in torch.utils.data.DataLoader(te_ds, 256):
                    with amp_ctx:
                        rlo, _ = m(sta.to(device))
                        va_l += F.cross_entropy(rlo, y.to(device)).item()
            sch.step()
            # checkpoint: always save absolute best
            if va_l < best_va:
                best_va     = va_l
                best_params = {k: v.cpu().clone() for k, v in m.state_dict().items()}
            # patience: reset only on meaningful improvement
            if va_l < pat_va - min_delta:
                pat_va = va_l; no_imp = 0
            else:
                no_imp += 1
                if no_imp >= patience:
                    break

        m.load_state_dict({k: v.to(device) for k, v in best_params.items()})
        m.eval()
        dl_te = torch.utils.data.DataLoader(te_ds, 256)
        ps, ys = [], []
        with torch.no_grad():
            for sta, _, y in dl_te:
                with amp_ctx:
                    p = F.softmax(m(sta.to(device))[0].float(), -1).cpu().numpy()
                ps.append(p); ys.append(y.numpy())
        return _metrics(np.concatenate(ps), np.concatenate(ys))

    try:
        sta, ext, lab = _load_cache()
    except FileNotFoundError:
        print("[sweep_cw] 2-stage 캐시 없음 — regen_concept_labels.py 먼저 실행")
        return

    tr_ds = WarningDataset(
        [sta["trainData"][k] for k in sorted(sta["trainData"])],
        [ext["trainData"][k] for k in sorted(ext["trainData"])],
        [lab["trainData"][k] for k in sorted(lab["trainData"])],
        5, train=True,
    )
    te_ds = WarningDataset(
        [sta["testData"][k] for k in sorted(sta["testData"])],
        [ext["testData"][k] for k in sorted(ext["testData"])],
        [lab["testData"][k] for k in sorted(lab["testData"])],
        5, train=False,
    )
    sdim = tr_ds.x_sta.shape[-1]

    rows = []
    print(f"\n{'='*55}")
    print(f"concept_loss_weight 스윕  (backbone={backbone})")
    print(f"{'='*55}")
    print(f"{'cw':<6} {'acc':>7} {'f1':>7} {'auroc':>8} {'auprc':>8}")
    print("-" * 45)

    for cw in cw_list:
        seed_mets = [_run_one(cw, tr_ds, te_ds, sdim, s) for s in seeds]
        agg = {k: f"{np.mean([m[k] for m in seed_mets]):.4f} ± "
                  f"{np.std([m[k] for m in seed_mets]):.4f}"
               for k in ["acc", "f1", "auroc", "auprc"]}
        rows.append({"concept_w": cw, **agg})
        m0 = seed_mets[0]
        print(f"{cw:<6} {m0['acc']:>7.4f} {m0['f1']:>7.4f} "
              f"{m0['auroc']:>8.4f} {m0['auprc']:>8.4f}")

    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"\n[sweep_cw] → {out_csv}")


# ==========================================================================
# CLI
# ==========================================================================

def main():
    ap = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=__doc__,
    )
    ap.add_argument("--config",      default="config.yaml")
    ap.add_argument("--models",      default=None,
                    help="콤마 구분 모델명 (기본: config 전체)")
    ap.add_argument("--ecbm_only",   action="store_true",
                    help=f"eCBM 변종 {len(ECBM_VARIANTS)}개만 학습")

    # epoch 설정
    ap.add_argument("--max_epochs",  type=int, default=None,
                    help="최대 epoch (기본: config의 warning_epochs). "
                         "Early stopping이 실제 종료 시점을 결정함")

    # 병렬 설정
    ap.add_argument("--seeds",       default=None,
                    help="콤마 구분 시드 (기본: config)")
    ap.add_argument("--n_parallel",  type=int, default=18,
                    help="동시 학습 job 수 (기본=18, ~72GB on H100)")

    # 실행 모드
    ap.add_argument("--train_only",   action="store_true",
                    help="학습만, 평가/figure 건너뜀")
    ap.add_argument("--eval_only",    action="store_true",
                    help="평가/figure만, 학습 건너뜀")
    ap.add_argument("--analyze_only", action="store_true",
                    help="기존 로그에서 학습 곡선 분석만")

    # concept_loss_weight 스윕
    ap.add_argument("--sweep_cw",    action="store_true",
                    help="concept_loss_weight 스윕 (2-stage 캐시, 빠름)")
    ap.add_argument("--cw",          default="0,0.05,0.1,0.2,0.3,0.5,1.0",
                    help="--sweep_cw 시 스윕할 값들 (콤마 구분)")

    # 결과 출력 경로
    ap.add_argument("--out_csv",     default=RESULTS_CSV)
    ap.add_argument("--overfit_delta", type=float, default=0.005,
                    help="overfit 판정 임계값 (기본 0.005 = 0.5%%)")

    args = ap.parse_args()

    # ── concept_loss_weight 스윕 모드 ──────────────────────────────────────
    if args.sweep_cw:
        from utils import load_config, resolve
        cfg  = load_config(args.config)
        _, _, cfg_seeds, hp = resolve(cfg)
        seeds  = [int(s) for s in args.seeds.split(",")] if args.seeds else cfg_seeds
        epochs = args.max_epochs or hp.warning_epochs
        cw_list = [float(c) for c in args.cw.split(",")]
        run_sweep_cw(cw_list, seeds, epochs)
        return

    # ── 공통 설정 ──────────────────────────────────────────────────────────
    from utils import load_config, resolve
    cfg = load_config(args.config)
    base_dir, cfg_models, cfg_seeds, hp = resolve(cfg)

    if args.ecbm_only:
        model_list = ECBM_VARIANTS
    elif args.models:
        model_list = [m.strip() for m in args.models.split(",")]
    else:
        model_list = cfg_models

    seeds      = [int(s) for s in args.seeds.split(",")] if args.seeds else cfg_seeds
    max_epochs = args.max_epochs or hp.warning_epochs

    print(f"\n{'='*60}")
    print(f"  Models ({len(model_list)}): {model_list}")
    print(f"  Seeds: {seeds}   Max epochs: {max_epochs}   "
          f"Early stop patience: {getattr(hp, 'early_stop_patience', 12)}")
    print(f"  Parallel: {args.n_parallel}   Batch: {getattr(hp, 'warning_batch_size', 128)}")
    if NVML_OK:
        print(f"  GPU: {_gpu_used_gb():.1f} GB used / 80 GB total")
    print(f"{'='*60}\n")

    # ── 학습 곡선 분석만 ──────────────────────────────────────────────────
    if args.analyze_only:
        print("=== 학습 곡선 분석 (기존 로그) ===")
        run_analyze_only(model_list, args.overfit_delta)
        return

    # ── 병렬 학습 ─────────────────────────────────────────────────────────
    if not args.eval_only:
        t0     = time.time()
        states = run_training(model_list, args.config, seeds,
                              max_epochs, args.n_parallel)
        elapsed = time.time() - t0
        print(f"\n학습 완료: {elapsed/60:.1f}분")

        # 학습 직후 자동으로 학습 곡선 분석
        print("\n=== 학습 곡선 분석 ===")
        run_analyze_only(model_list, args.overfit_delta)

    # ── 평가 + 결과 CSV ───────────────────────────────────────────────────
    if not args.train_only:
        run_eval_and_figures(args.config, out_csv=args.out_csv)


if __name__ == "__main__":
    mp.freeze_support()
    main()
