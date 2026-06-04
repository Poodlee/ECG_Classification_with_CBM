# =============================================================================
# clinical.py — Clinical ECG feature extraction & Concept label generation
#
# Source (single):
#   2022 ESC Clinical Practice Guidelines for the Management of Patients
#   with Ventricular Arrhythmias and the Prevention of Sudden Cardiac Death
#   Zeppenfeld K, et al. Eur Heart J. 2022;43(40):3997–4126.
#   doi: 10.1093/eurheartj/ehac262
#
#   The ESC 2022 guideline is the primary reference. Not every threshold below
#   is an explicit guideline statement: each concept's rationale is tagged
#   [ESC 2022] (verified guideline content) or [EP] (general electrophysiology).
#   See _CONCEPT_RATIONALE for the per-concept attribution.
#
# Design philosophy:
#   6 general ECG axes (rate / rhythm / conduction / ischaemia / repolarisation)
#   + 3 ventricular-arrhythmia-specific findings (scar / ectopy / QT substrate).
#   Each concept carries independent clinical validity, enabling meaningful
#   intervention and completeness analyses (not a post-hoc decomposition of a
#   black-box VF detector).
# =============================================================================

import numpy as np
from typing import Dict, List, Tuple
from scipy.signal import find_peaks
from scipy.stats import kurtosis as _kurtosis


# =============================================================================
# Label constants
# =============================================================================

NORMAL, PRE_VF, VF = 0, 1, 2


# =============================================================================
# Concepts — 6 general ECG axes + 3 VA-specific findings (see _CONCEPT_RATIONALE)
# =============================================================================

# Threshold source key (see _CONCEPT_RATIONALE for full citations):
#
#   [GUIDELINE]  — threshold taken directly from a named clinical guideline.
#   [ALGORITHM]  — threshold from the algorithm/signal-processing literature;
#                  no direct guideline equivalent for this computational proxy.
#   [NORMALISED] — threshold applied to z-score-normalised signal; the
#                  clinical mV reference value is stated, but the actual
#                  decision boundary is a normalised-amplitude proxy because
#                  the raw signal is not amplitude-calibrated (no mV/unit).
#                  Direction (positive/negative) is preserved; magnitude is
#                  an approximation that must be validated per dataset.
#
# Single-lead constraints intentionally respected:
#   • PR interval (P-wave onset) is NOT included — P-waves are frequently
#     invisible or polarity-inverted on a single unspecified lead, making
#     systematic PR measurement unreliable.
#   • ST / T-wave amplitudes are computed on normalised signal and labelled
#     [NORMALISED] to make this limitation explicit.
CONCEPT_NAMES: List[str] = [
    # -- Rate  [GUIDELINE thresholds] ----------------------------------------
    "Tachycardia",        # 0  HR > 100 bpm      — tachycardia (ESC 2022 VA)
    "Bradycardia",        # 1  HR < 60 bpm        — bradycardia (ESC 2021 Pacing)
    # -- Rhythm  [ALGORITHM threshold] ----------------------------------------
    "Irregular_Rhythm",   # 2  RR CV > 0.156      — irregular RR (Tateno & Glass 2001)
    # -- Intervals  [GUIDELINE thresholds] ------------------------------------
    "QRS_Wide",           # 3  QRS >= 120 ms      — BBB/IVCD/ventricular (ESC 2022 VA)
    "QTc_Prolonged",      # 4  QTc(Bazett) >= 450 ms — prolonged QT (ESC 2022 VA / AHA)
    # -- ST segment  [GUIDELINE concept; NORMALISED threshold] ----------------
    "ST_Elevation",       # 5  norm-ST >= +0.10   — elevation proxy (guideline: >= +0.1 mV)
    "ST_Depression",      # 6  norm-ST <= -0.10   — depression proxy (guideline: <= -0.05 mV)
    # -- T wave  [GUIDELINE concept; NORMALISED threshold] --------------------
    "T_Wave_Inversion",   # 7  norm-T <= -0.10    — inversion proxy (negative T-peak)
    # -- Waveform organisation (VF/VT-specific)  [ALGORITHM threshold] --------
    "Loss_of_Sharpness",  # 8  signal kurtosis < 5.0 — loss of distinct sharp QRS peaks (VF/VT fibrillatory waveform)
]

NUM_CONCEPTS: int = len(CONCEPT_NAMES)

# Concepts most associated with elevated ventricular-arrhythmia / SCD risk
# (used only for display highlighting and intervention-candidate selection).
VF_CONCEPT_IDX: List[int] = [0, 3, 4, 5, 6, 7, 8]
#   0: Tachycardia      — rapid ventricular rate
#   3: QRS_Wide         — conduction delay / ventricular origin
#   4: QTc_Prolonged    — repolarisation prolongation (TdP risk)
#   5: ST_Elevation     — acute injury / ischaemia
#   6: ST_Depression    — ischaemia / strain
#   7: T_Wave_Inversion — repolarisation abnormality
#   8: Loss_of_Sharpness — loss of organised sharp QRS peaks (VF/VT waveform)


# ---------------------------------------------------------------------------
# Clinical rationale — threshold sources, confirmed quotes, and single-lead
# limitations explicitly stated per concept.
#
# Each threshold is tagged:
#   [GUIDELINE]  — value taken directly from a named clinical guideline.
#   [ALGORITHM]  — value from signal-processing / AF-detection literature;
#                  no direct guideline for this computed proxy.
#   [NORMALISED] — clinical concept is guideline-supported, but the numeric
#                  decision boundary is applied to z-score-normalised signal
#                  (not in physical mV units). Direction is preserved; magnitude
#                  is a tunable approximation requiring per-dataset validation.
#
# References (all verified publications):
#
# [R1] Zeppenfeld K, Tfelt-Hansen J, de Riva M, et al.
#      2022 ESC Guidelines — Ventricular Arrhythmias and Prevention of SCD.
#      Eur Heart J. 2022;43(40):3997-4126. doi:10.1093/eurheartj/ehac262
#
# [R2] Glikson M, Nielsen JC, Kronborg MB, et al.
#      2021 ESC Guidelines on Cardiac Pacing and Cardiac Resynchronization
#      Therapy. Eur Heart J. 2021;42(35):3427-3520.
#      doi:10.1093/eurheartj/ehab364
#
# [R3] Van Gelder IC, Rienstra M, Crijns HJGM, et al.
#      2024 ESC Guidelines for the Management of Atrial Fibrillation.
#      Eur Heart J. 2024;45(36):3314-3414. doi:10.1093/eurheartj/ehae176
#
# [R4] Byrne RA, Rossello X, Coughlan JJ, et al.
#      2023 ESC Guidelines for the Management of Acute Coronary Syndromes.
#      Eur Heart J. 2023;44(38):3720-3826. doi:10.1093/eurheartj/ehad191
#
# [R5] Thygesen K, Alpert JS, Jaffe AS, et al. (Joint ESC/ACC/AHA/WHF)
#      Fourth Universal Definition of Myocardial Infarction (2018).
#      Eur Heart J. 2019;40(3):237-269. doi:10.1093/eurheartj/ehy462
#
# [R6] Tateno K, Glass L.
#      Automatic detection of atrial fibrillation using the coefficient of
#      variation and density histograms of RR and deltaRR intervals.
#      Med Biol Eng Comput. 2001;39(6):664-671.
#      doi:10.1007/BF02345439
#      → RR CV of 0.156–0.324 observed during AF episodes; 0.156 is the
#        lower boundary separating AF from other rhythms.
#
# [R7] Amann A, Tratnig R, Unterkofler K.
#      Detecting ventricular fibrillation by time-delay methods.
#      IEEE Trans Biomed Eng. 2007;54(1):174-177.
#      doi:10.1109/TBME.2006.880909
#      → Organised ECG (sharp, impulsive QRS complexes) is strongly leptokurtic
#        (high kurtosis); VF/VT degenerates toward a disorganised, sinusoidal,
#        near-Gaussian waveform with markedly lower kurtosis. Kurtosis of the
#        raw signal is a standard, single-lead VF/VT shock-advisory feature
#        (also used in AED detection algorithms). The 5.0 cut-off is an
#        algorithm convention separating impulsive (organised) from
#        non-impulsive (fibrillatory) morphology on this dataset.
# ---------------------------------------------------------------------------
_CONCEPT_RATIONALE: Dict[str, Tuple[str, str]] = {

    "Tachycardia"       : (
        "HR > 100 bpm  [GUIDELINE]",
        "2022 ESC VA Guideline [R1] (Zeppenfeld K et al., Eur Heart J\n"
        "2022;43:3997) defines VT as: '>=3 consecutive beats with a rate\n"
        ">100 b.p.m. originating from the ventricles.' HR > 100 bpm is the\n"
        "universal tachycardia threshold; rate is computed from R-R intervals\n"
        "and is fully reliable on a single lead."),

    "Bradycardia"       : (
        "HR < 60 bpm  [GUIDELINE]",
        "2021 ESC Pacing Guideline [R2] (Glikson M et al., Eur Heart J\n"
        "2021;42:3427) covers sinus node dysfunction and bradyarrhythmias with\n"
        "HR < 60 bpm as the defining threshold. Rate derived from R-R intervals\n"
        "is reliable on a single lead."),

    "Irregular_Rhythm"  : (
        "RR interval CV > 0.156  [ALGORITHM]",
        "Clinical concept: 2024 ESC AF Guideline [R3] (Van Gelder IC et al.,\n"
        "Eur Heart J 2024;45:3314) defines AF as: 'absence of discernible and\n"
        "regular P waves, and irregular activation of the ventricles, resulting\n"
        "in no specific pattern to RR intervals.'\n"
        "Threshold: Tateno & Glass [R6] (Med Biol Eng Comput 2001;39:664)\n"
        "measured RR coefficient-of-variation of 0.156-0.324 during AF episodes,\n"
        "establishing 0.156 as the lower boundary separating AF from normal\n"
        "and other rhythms. CV is computed entirely from R-R intervals and is\n"
        "fully reliable on a single lead."),

    "QRS_Wide"          : (
        "QRS duration >= 120 ms  [GUIDELINE]",
        "2022 ESC VA Guideline [R1] (Zeppenfeld K et al., Eur Heart J\n"
        "2022;43:3997) defines a PVC as: 'premature occurrence of an abnormal\n"
        "QRS complex (duration typically >=120 ms)' and uses QRS width as the\n"
        "primary criterion to differentiate VT from SVT with aberrancy in the\n"
        "wide-complex tachycardia algorithm. QRS duration is measured from the\n"
        "half-amplitude width of the dominant deflection and is usable on a\n"
        "single lead (direction-independent)."),

    "QTc_Prolonged"     : (
        "QTc (Bazett) >= 450 ms  [GUIDELINE]",
        "2022 ESC VA Guideline [R1] (Zeppenfeld K et al., Eur Heart J\n"
        "2022;43:3997): 'LQTS is diagnosed with either QTc >=480 ms in\n"
        "repeated 12-lead ECGs with or without symptoms or LQTS diagnostic\n"
        "score >3.' 450 ms is used as the clinical reporting threshold for\n"
        "males (460 ms for females; sex-neutral 450 ms applied here because\n"
        "the single-lead signal carries no sex information). QT interval\n"
        "measurement from R-peak to T-wave end is feasible on a single lead."),

    "ST_Elevation"      : (
        "ST at per-beat J-point (R + QRS-offset), PR-baseline-relative >= +0.10  [NORMALISED]",
        "Clinical concept [GUIDELINE]: 2023 ESC ACS Guideline [R4] (Byrne RA\n"
        "et al., Eur Heart J 2023;44:3720) identifies ST elevation as the\n"
        "primary ECG marker for acute coronary artery occlusion. Fourth\n"
        "Universal Definition of MI [R5] (Thygesen K et al., Eur Heart J\n"
        "2019;40:237) specifies: 'new ST elevation at J point >=0.1 mV in\n"
        ">=2 contiguous leads (>=0.2 mV in V2-V3 men; >=0.15 mV women).'\n"
        "Threshold [NORMALISED]: the signal is z-score normalised, not in mV.\n"
        "The +0.10 boundary is a tunable proxy for positive ST deviation;\n"
        "direction (elevation) is preserved but magnitude requires per-dataset\n"
        "calibration against the guideline 0.1 mV criterion."),

    "ST_Depression"     : (
        "ST at per-beat J-point (R + QRS-offset), PR-baseline-relative <= -0.10  [NORMALISED]",
        "Clinical concept [GUIDELINE]: 2023 ESC ACS Guideline [R4] lists\n"
        "ST depression as a characteristic finding in NSTE-ACS. Fourth\n"
        "Universal Definition of MI [R5] specifies: 'new horizontal or\n"
        "downsloping ST depression >=0.05 mV in >=2 contiguous leads.'\n"
        "Threshold [NORMALISED]: -0.10 on the normalised signal is a proxy\n"
        "for negative ST deviation. Stricter than the guideline 0.05 mV\n"
        "minimum to reduce false positives on the normalised scale; requires\n"
        "per-dataset validation. Kept separate from elevation (distinct\n"
        "clinical meaning: ischaemia type and localisation differ)."),

    "T_Wave_Inversion"  : (
        "normalised T-peak <= -0.10  [NORMALISED]",
        "Clinical concept [GUIDELINE]: 2023 ESC ACS Guideline [R4] lists\n"
        "T-wave inversion (incl. Wellens' sign) as an ECG marker of severe\n"
        "ischaemia in NSTE-ACS. 2022 ESC VA Guideline [R1] includes\n"
        "T-wave inversion in V1-V3 without complete RBBB as a diagnostic\n"
        "criterion for ARVC (lead-specific; cannot be verified on a single\n"
        "unspecified lead).\n"
        "Threshold [NORMALISED]: a negative T-peak on the normalised signal\n"
        "indicates T-wave inversion. The -0.10 boundary filters noise; a\n"
        "T-peak below this value is treated as abnormal. Requires per-dataset\n"
        "validation against calibrated mV measurements."),

    "Loss_of_Sharpness" : (
        "signal kurtosis < 5.0 (Pearson, normal=3)  [ALGORITHM]",
        "Clinical concept [ALGORITHM]: an organised ECG is dominated by sharp,\n"
        "impulsive QRS spikes, making the amplitude distribution strongly\n"
        "leptokurtic (high kurtosis). As rhythm degenerates toward VT/VF the\n"
        "waveform loses these distinct peaks and becomes disorganised and\n"
        "quasi-sinusoidal, so kurtosis falls sharply. Kurtosis is a classic\n"
        "single-lead VF/VT shock-advisory feature (Amann et al. [R7], IEEE\n"
        "TBME 2007; widely used in AED detection). It captures *waveform\n"
        "disorganisation* — an axis orthogonal to the rate / RR-variability /\n"
        "interval / ST / T-wave concepts above.\n"
        "Detection rule [ALGORITHM]: Pearson kurtosis of the raw 10-s window\n"
        "(normal distribution = 3). A value < 5.0 indicates loss of the sharp,\n"
        "impulsive QRS morphology characteristic of organised rhythm. Fully\n"
        "computable on a single lead; the 5.0 cut-off is an algorithm\n"
        "convention requiring per-dataset validation."),
}


# =============================================================================
# Clinical feature extraction
# =============================================================================

def _autocorr_hr(s: np.ndarray, fs: int) -> float:
    """Robust heart-rate estimate from signal autocorrelation.

    Independent of fiducial R-peak detection: finds the dominant periodicity
    in the physiological RR range (0.3-1.5 s → 40-200 bpm). Used as a fallback
    when discrete R-peak detection is unreliable (low-amplitude / noisy beats).
    """
    n = len(s)
    ac = np.correlate(s, s, mode="full")[n - 1:]
    lo, hi = int(0.3 * fs), min(int(1.5 * fs), len(ac) - 1)
    if hi <= lo:
        return float("nan")
    lag = lo + int(np.argmax(ac[lo:hi]))
    return 60_000.0 / (lag / fs * 1000.0)


def _qrs_width_ms(s: np.ndarray, p: int, fs: int) -> float:
    """Energy-envelope QRS width around R-peak `p` (more robust than the
    amplitude-50%-crossing method, which underestimates wide/notched QRS).

    Uses the squared first derivative (QRS = high-slope region), smoothed,
    and measures the span exceeding 20% of the local peak energy.
    """
    half   = int(0.07 * fs)
    lo, hi = max(0, p - half), min(len(s) - 1, p + half)
    seg    = s[lo:hi + 1]
    if seg.size < 5:
        return 100.0
    e = np.gradient(seg) ** 2
    k = max(1, int(0.012 * fs))                         # ~12 ms smoothing
    e = np.convolve(e, np.ones(k) / k, mode="same")
    pk = float(e.max())
    if pk < 1e-9:
        return 100.0
    above = np.where(e > 0.20 * pk)[0]
    if above.size < 2:
        return 100.0
    return float((above[-1] - above[0]) / fs * 1000.0)


def _extract_clinical(sig: np.ndarray, fs: int = 500) -> dict:
    """Extract clinical ECG features from a single-lead 10-s window.

    Robustness design (single lead, rhythm may be disorganised):
      • HR / rhythm rely only on R-peak timing (+ autocorrelation fallback).
      • QRS width uses a derivative-energy envelope, not amplitude crossing.
      • ST is sampled at a per-beat J-point (R + QRS-offset), not a fixed
        80 ms after R.
      • The T-wave search window is RR-adaptive (scales with heart rate),
        not a fixed 250 ms after R.
      • `organized` flags whether beat-aligned morphology is trustworthy
        (kurtosis-based): in fibrillatory / disorganised windows the
        beat-fiducial concepts (QRS/QT/ST/T) are NOT computable and are gated
        off by make_concept_labels.

    Returns
    -------
    dict with keys: mean_hr, rr_cv, qrs_dur_ms, qtc_ms, st_dev_mv, t_peak_mv,
                    kurtosis, organized (+ debug: fqrs, ectopy).
    """
    sig = sig.flatten().astype(np.float64)
    sig_norm = (sig - sig.mean()) / (sig.std() + 1e-8)
    N = len(sig_norm)

    # CONCEPT 8 — Loss_of_Sharpness (drives lbl[8]).
    #   Pearson kurtosis of the raw window (normal distribution = 3).
    #   Evidence: organised ECG is dominated by sharp, impulsive QRS spikes
    #   → strongly leptokurtic; VF/VT degenerates to a disorganised, quasi-
    #   sinusoidal waveform with markedly lower kurtosis. Kurtosis is a
    #   standard single-lead VF/VT shock-advisory feature used in AED
    #   detection algorithms. [R7] Amann A, Tratnig R, Unterkofler K.
    #   "Detecting ventricular fibrillation by time-delay methods."
    #   IEEE Trans Biomed Eng 2007;54(1):174-177. Scale-invariant.
    kurt = float(_kurtosis(sig, fisher=False))

    # --- R-peak detection --------------------------------------------------
    peaks, _ = find_peaks(
        sig_norm, height=sig_norm.std() * 0.5, distance=int(0.3 * fs)
    )

    # --- Heart rate / RR (R-peaks; autocorrelation fallback) --------------
    # CONCEPTS 0 & 1 — Tachycardia (HR > 100) / Bradycardia (HR < 60).
    #   Heart rate derived from R-R intervals (fully reliable on a single
    #   lead). Thresholds are guideline-defined:
    #   • Tachycardia: 2022 ESC VA Guideline [R1] (Zeppenfeld K et al., Eur
    #     Heart J 2022;43:3997) defines VT as ">=3 consecutive ventricular
    #     beats at a rate >100 b.p.m." → HR > 100 is the universal
    #     tachycardia boundary.
    #   • Bradycardia: 2021 ESC Pacing Guideline [R2] (Glikson M et al., Eur
    #     Heart J 2021;42:3427) uses HR < 60 b.p.m. as the defining threshold.
    if len(peaks) >= 3:
        rr_ms   = np.diff(peaks) / fs * 1000.0
        mean_rr = float(np.clip(rr_ms.mean(), 200.0, 3000.0))
        mean_hr = 60_000.0 / mean_rr
        # CONCEPT 2 — Irregular_Rhythm (RR CV > 0.156).
        #   Coefficient of variation of R-R intervals. Evidence: [R6] Tateno
        #   K, Glass L. Med Biol Eng Comput 2001;39:664 observed RR CV of
        #   0.156-0.324 during atrial fibrillation; 0.156 is the lower bound
        #   separating AF/irregular rhythm from regular rhythm. Echoed by the
        #   2024 ESC AF Guideline [R3] (irregularly irregular RR = AF hallmark).
        rr_cv   = float(rr_ms.std() / (rr_ms.mean() + 1e-8))
    else:
        ac_hr = _autocorr_hr(sig_norm, fs)
        mean_hr = float(ac_hr) if np.isfinite(ac_hr) else 80.0
        mean_hr = float(np.clip(mean_hr, 20.0, 300.0))
        mean_rr = 60_000.0 / mean_hr
        rr_cv   = 0.05
        rr_ms   = np.array([mean_rr])

    # --- "organized" gate: are beat-aligned fiducials trustworthy? --------
    #   Disorganised (low-kurtosis / too few beats) windows → fiducial
    #   morphology (QRS width, QT, ST, T) is an artifact, so we flag it.
    organized = bool(kurt >= 5.0 and len(peaks) >= 4)

    # --- QRS width (energy-envelope, per-beat) ----------------------------
    # CONCEPT 3 — QRS_Wide (QRS >= 120 ms).
    #   Evidence: 2022 ESC VA Guideline [R1] defines a wide QRS as >=120 ms
    #   (bundle-branch block / intraventricular conduction delay / ventricular
    #   origin) — the fundamental narrow-vs-wide complex dichotomy. Width is
    #   estimated from the squared-derivative (slope) energy envelope rather
    #   than amplitude crossing, which is more robust to notched/wide QRS on a
    #   single lead. [LIMITATION] single-lead width still tends to
    #   under-estimate true 12-lead QRS duration.
    qrs_dur_ms        = 100.0
    qrs_width_by_peak = np.full(len(peaks), 100.0)
    for k, p in enumerate(peaks):
        qrs_width_by_peak[k] = _qrs_width_ms(sig_norm, p, fs)
    valid = qrs_width_by_peak[(qrs_width_by_peak > 40.0) & (qrs_width_by_peak < 300.0)]
    if valid.size:
        qrs_dur_ms = float(np.clip(np.median(valid), 40.0, 300.0))

    # --- per-beat isoelectric baseline (PR segment: 90-50 ms before R) -----
    #   ST and T are measured RELATIVE to this baseline (clinically the
    #   isoelectric PR/TP line), not relative to the whole-window z-score mean
    #   — otherwise the R-peak's dominance biases every J-point below 0.
    def _baseline(p):
        b0, b1 = p - int(0.09 * fs), p - int(0.05 * fs)
        if b0 < 0:
            return 0.0
        return float(np.median(sig_norm[b0:b1])) if b1 > b0 else float(sig_norm[b0])

    # --- ST deviation at per-beat J-point (R + QRS offset) ----------------
    # CONCEPTS 5 & 6 — ST_Elevation (>= +0.10) / ST_Depression (<= -0.10).
    #   ST is sampled at the J-point (J ≈ R + half QRS width, +40 ms), measured
    #   relative to the per-beat PR isoelectric baseline. Evidence:
    #   • 4th Universal Definition of MI [R5] (Thygesen K et al., Eur Heart J
    #     2019;40:237): "new ST elevation at the J point >=0.1 mV"; "horizontal/
    #     downsloping ST depression >=0.05 mV".
    #   • 2023 ESC ACS Guideline [R4] (Byrne RA et al., Eur Heart J
    #     2023;44:3720): ST elevation = acute occlusion marker; ST depression =
    #     NSTE-ACS finding.
    #   [NORMALISED] applied to a z-scored single lead, so +/-0.10 is a tunable
    #   proxy for the guideline mV thresholds (direction preserved, magnitude
    #   needs per-dataset calibration).
    st_off = int(0.04 * fs)
    st_values = []
    for k, p in enumerate(peaks):
        j_idx = p + int(qrs_width_by_peak[k] / 2.0 / 1000.0 * fs) + st_off
        if j_idx < N:
            st_values.append(float(sig_norm[j_idx]) - _baseline(p))
    st_dev_mv = float(np.median(st_values)) if st_values else 0.0

    # --- T-wave peak in an RR-adaptive search window ----------------------
    # CONCEPT 7 — T_Wave_Inversion (PR-baseline-relative T-peak <= -0.10).
    #   Evidence: 2023 ESC ACS Guideline [R4] lists T-wave inversion among
    #   ischaemic repolarisation findings (e.g. Wellens' sign); the 2022 ESC VA
    #   Guideline [R1] notes inverted T waves in ARVC/repolarisation disease.
    #   The search window scales with heart rate so T is located correctly
    #   across rates: [max(120 ms, 0.10·RR), min(0.55·RR, 500 ms)] after R.
    #   [NORMALISED] amplitude on the z-scored lead, baseline-subtracted.
    rr_s = max(mean_rr / 1000.0, 0.30)
    t_lo = int(max(0.12 * fs, 0.10 * rr_s * fs))
    t_hi = int(min(0.55 * rr_s * fs, 0.50 * fs))
    t_vals = []
    for p in peaks:
        a, b = p + t_lo, min(N, p + t_hi)
        if b - a < 3:
            continue
        seg = sig_norm[a:b] - _baseline(p)
        t_vals.append(float(seg[int(np.argmax(np.abs(seg)))]))   # signed T-peak
    t_peak_mv = float(np.median(t_vals)) if t_vals else 0.0

    # --- QTc (Bazett): QRS onset → T-end, RR-adaptive T window ------------
    # CONCEPT 4 — QTc_Prolonged (QTc >= 450 ms).
    #   QT measured from QRS onset (R - 40 ms) to T-end (return to baseline in
    #   the RR-adaptive T window), rate-corrected by Bazett: QTc = QT/sqrt(RR).
    #   Evidence: 2022 ESC VA Guideline [R1] (LQTS diagnosed at QTc >=480 ms);
    #   450 ms is the widely used sex-neutral reporting/screening threshold for
    #   prolonged QT (drug-safety & SCD/TdP risk, ESC/AHA-ACCF-HRS). Gated by
    #   `organized` since QT is unmeasurable in fibrillatory rhythm.
    qrs_onset_off = int(0.04 * fs)
    qt_list = []
    for p in peaks:
        onset, a, b = p - qrs_onset_off, p + t_lo, min(N, p + t_hi)
        if onset < 0 or b - a < int(0.05 * fs):
            continue
        seg = sig_norm[a:b]
        if seg.size < 3:
            continue
        tpk_rel   = int(np.argmax(np.abs(seg)))
        tail      = seg[tpk_rel:]
        below     = np.where(np.abs(tail) < 0.10)[0]
        t_end_rel = (tpk_rel + int(below[0])) if below.size else (seg.size - 1)
        t_end     = a + t_end_rel
        qt_list.append((t_end - onset) / fs * 1000.0)
    if qt_list:
        qt_ms  = float(np.clip(np.median(qt_list), 200.0, 700.0))
        qtc_ms = float(np.clip(qt_ms / np.sqrt(rr_s), 250.0, 800.0))
    else:
        qtc_ms = 400.0

    # --- debug-only ectopy / fragmentation (not concepts) -----------------
    ectopy = 0.0
    if len(peaks) >= 3:
        median_rr = float(np.median(rr_ms))
        for j in range(1, len(peaks)):
            if float(rr_ms[j - 1]) < 0.80 * median_rr and qrs_width_by_peak[j] > 120.0:
                ectopy = 1.0
                break

    return {
        "mean_hr":    float(mean_hr),
        "rr_cv":      float(rr_cv),
        "qrs_dur_ms": float(qrs_dur_ms),
        "qtc_ms":     float(qtc_ms),
        "st_dev_mv":  float(st_dev_mv),   # signed: + = elevation, - = depression
        "t_peak_mv":  float(t_peak_mv),
        "kurtosis":   float(kurt),        # concept 8 driver (scale-invariant)
        "organized":  float(organized),   # 1.0 if beat-fiducial concepts trustworthy
        "ectopy":     float(ectopy),      # debug only
    }


def make_concept_labels(sig: np.ndarray, fs: int = 500) -> np.ndarray:
    """Convert raw ECG features into binary concept labels.

    Parameters
    ----------
    sig : np.ndarray
        1-D ECG waveform.
    fs  : int
        Sampling frequency in Hz.

    Returns
    -------
    np.ndarray
        Shape (NUM_CONCEPTS,), dtype float32, values 0 or 1.
    """
    c   = _extract_clinical(sig, fs)
    lbl = np.zeros(NUM_CONCEPTS, dtype=np.float32)

    # 0: Tachycardia — HR > 100 bpm [GUIDELINE: ESC 2022 VA, R1]
    lbl[0] = float(c["mean_hr"]    >   100.0)

    # 1: Bradycardia — HR < 60 bpm [GUIDELINE: ESC 2021 Pacing, R2]
    lbl[1] = float(c["mean_hr"]    <    60.0)

    # 2: Irregular_Rhythm — RR CV > 0.156 [ALGORITHM: Tateno & Glass 2001, R6]
    #    Lower bound of AF CV range (0.156-0.324) from Tateno & Glass.
    lbl[2] = float(c["rr_cv"]      >     0.156)

    # Beat-fiducial concepts (3-7) require an organised waveform: on a
    # disorganised / fibrillatory window R-peak-aligned QRS/QT/ST/T are
    # artifacts, so they are gated to 0 (= "not assessable / absent").
    organized = c["organized"] > 0.5

    # 3: QRS_Wide — QRS >= 120 ms [GUIDELINE: ESC 2022 VA, R1]
    lbl[3] = float(organized and c["qrs_dur_ms"] >=  120.0)

    # 4: QTc_Prolonged — QTc(Bazett) >= 450 ms [GUIDELINE: ESC 2022 VA, R1]
    #    ESC 2022: LQTS >=480 ms; 450 ms used as sex-neutral reporting threshold.
    lbl[4] = float(organized and c["qtc_ms"]     >=  450.0)

    # 5: ST_Elevation — normalised ST(J-point) >= +0.10 [NORMALISED]
    #    Concept: ESC 2023 ACS (R4) + 4th UDMI (R5) >= +0.1 mV guideline.
    #    Applied to z-score signal: proxy for positive ST deviation.
    lbl[5] = float(organized and c["st_dev_mv"]  >=    0.10)

    # 6: ST_Depression — normalised ST(J-point) <= -0.10 [NORMALISED]
    #    Concept: ESC 2023 ACS (R4) + 4th UDMI (R5) <= -0.05 mV guideline.
    #    Applied to z-score signal: proxy for negative ST deviation.
    lbl[6] = float(organized and c["st_dev_mv"]  <=   -0.10)

    # 7: T_Wave_Inversion — normalised T-peak <= -0.10 [NORMALISED]
    #    Concept: ESC 2023 ACS (R4) Wellens' sign / ESC 2022 VA (R1) ARVC.
    #    Applied to z-score signal: negative T-peak below noise floor.
    lbl[7] = float(organized and c["t_peak_mv"]  <=   -0.10)

    # 8: Loss_of_Sharpness — signal kurtosis < 5.0 (Pearson, normal=3)
    #    [ALGORITHM: Amann 2007 R7]. Organised rhythm → sharp impulsive QRS →
    #    high kurtosis; VF/VT fibrillatory waveform → low kurtosis.
    lbl[8] = float(c["kurtosis"]   <     5.0)

    return lbl


# =============================================================================
# Diagnostic: concept GT-label distribution by class
# =============================================================================

def diagnose_concept_labels(dataset, fs: int = 500, out_csv: str = None):
    """Measure the *ground-truth* concept-label distribution per class.

    This answers the critical question behind "reversed" concept importance:
    is it a computation bug, or are the GT concept labels themselves
    clinically inconsistent (e.g. Tachycardia GT higher in Normal than VF
    because R-peak detection fails on collapsed VF morphology)?

    For every (class, concept) it reports prevalence = mean GT label, plus the
    raw clinical feature means, so you can see *why* a concept fires.

    Parameters
    ----------
    dataset : dict
        Loaded VF dataset (load_vf_dataset output). Uses trainData + testData.
    out_csv : str | None
        If given, writes a tidy CSV: class_name, concept_name, prevalence, n.

    Returns
    -------
    pandas.DataFrame
    """
    import pandas as pd

    class_names = ["Normal", "Pre-VF", "VF"]
    # accumulate concept labels and raw features per class
    per_class_lbls = {k: [] for k in range(3)}
    per_class_feat = {k: [] for k in range(3)}

    splits = [s for s in ("trainData", "testData") if s in dataset]
    for split in splits:
        for fname in sorted(dataset[split].keys()):
            X = np.asarray(dataset[split][fname]["X"], np.float32).reshape(-1, 5000)
            Y = np.asarray(dataset[split][fname]["Y"]).ravel().astype(np.int64)
            for t in range(len(Y)):
                cls = int(Y[t])
                if cls not in per_class_lbls:
                    continue
                per_class_lbls[cls].append(make_concept_labels(X[t], fs))
                feat = _extract_clinical(X[t], fs)
                per_class_feat[cls].append(
                    [feat["mean_hr"], feat["rr_cv"], feat["qrs_dur_ms"],
                     feat["qtc_ms"], feat["st_dev_mv"], feat["t_peak_mv"],
                     feat["kurtosis"]]
                )

    feat_names = ["mean_hr", "rr_cv", "qrs_dur_ms", "qtc_ms",
                  "st_dev_mv", "t_peak_mv", "kurtosis"]

    rows = []
    for k in range(3):
        if not per_class_lbls[k]:
            continue
        L = np.vstack(per_class_lbls[k])        # (n_k, C)
        F_ = np.vstack(per_class_feat[k])       # (n_k, 7)
        n_k = len(L)
        for ci in range(NUM_CONCEPTS):
            rows.append({
                "class_name":   class_names[k],
                "concept_name": CONCEPT_NAMES[ci],
                "prevalence":   round(float(L[:, ci].mean()), 4),
                "n":            n_k,
            })
        # attach raw feature means as separate concept_name="_feat_*" rows
        for fi, fn in enumerate(feat_names):
            rows.append({
                "class_name":   class_names[k],
                "concept_name": f"_feat_{fn}",
                "prevalence":   round(float(F_[:, fi].mean()), 4),
                "n":            n_k,
            })

    df = pd.DataFrame(rows)

    # console: prevalence matrix (concepts × class) for quick clinical sanity check
    print("\n[concept-label diagnostic] GT prevalence by class")
    pivot = df[~df.concept_name.str.startswith("_feat_")].pivot(
        index="concept_name", columns="class_name", values="prevalence"
    )
    cols = [c for c in class_names if c in pivot.columns]
    print(pivot[cols].to_string())
    print("\n[raw clinical feature means by class]")
    fpivot = df[df.concept_name.str.startswith("_feat_")].pivot(
        index="concept_name", columns="class_name", values="prevalence"
    )
    print(fpivot[cols].to_string())

    if out_csv:
        import os
        os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
        df.to_csv(out_csv, index=False)
        print(f"\n[csv] concept-label diagnostic -> {out_csv}")

    return df
