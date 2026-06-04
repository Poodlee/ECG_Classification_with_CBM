# make_dataset.py
import os
import pickle
import random

import wfdb
import numpy as np
import matplotlib.pyplot as plt

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__)))

DATASET_DIR = os.path.join(BASE_DIR, "dataset")
CU_DATASET_DIR = os.path.join(DATASET_DIR, "cu-ventricular-tachyarrhythmia-database-1.0.0")
SCD_DATASET_DIR = os.path.join(DATASET_DIR, "sudden-cardiac-death-holter-database-1.0.0")
MITBIH_DATASET_DIR = os.path.join(DATASET_DIR, "mit-bih-normal-sinus-rhythm-database-1.0.0")

OUTPUT_DIR = os.path.join(BASE_DIR, "processed_data")
os.makedirs(OUTPUT_DIR, exist_ok=True)

VF_NPY_PATH = os.path.join(OUTPUT_DIR, "VF_all_data.npy")
VF_PKL_PATH = os.path.join(OUTPUT_DIR, "VF_all_data.pkl")

LABEL_NAME = {
    0: "Normal",
    1: "Pre-VF",
    2: "VF"
}

RESAMPLED_FS = 500 
WINDOW_SEC = 10
RESAMPLED_POINTS = RESAMPLED_FS * WINDOW_SEC

def set_seed(seed: int = 7):
    random.seed(seed)
    np.random.seed(seed)
    print(f"[INFO] Global random seed set to {seed}")

# -------------------------
# helper functions
# -------------------------
from scipy.signal import butter, filtfilt, iirnotch

def butter_highpass(cutoff, fs, order=2):
    """
    Create a Butterworth high-pass filter.
    
    Parameters:
        cutoff (float): Cutoff frequency in Hz.
        fs (int/float): Sampling frequency of the signal.
        order (int): Filter order.
        
    Returns:
        (b, a): Filter numerator and denominator coefficients.
    """
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype='highpass')
    return b, a

def butter_lowpass(cutoff, fs, order=2):
    """
    Create a Butterworth low-pass filter.
    
    Parameters:
        cutoff (float): Cutoff frequency in Hz.
        fs (int/float): Sampling frequency of the signal.
        order (int): Filter order.
        
    Returns:
        (b, a): Filter numerator and denominator coefficients.
    """
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype='lowpass')
    return b, a

def apply_ecg_filters(x, fs):
    """
    Apply ECGFounder-style filtering:
      - 0.5 Hz high-pass filter
      - 50 Hz 2nd-order low-pass filter
      - 50 Hz and 60 Hz notch filters (if within Nyquist)
      
    Parameters:
        x (array): Raw ECG segment.
        fs (int/float): Original sampling frequency.
        
    Returns:
        Filtered ECG segment.
    """
    x = np.asarray(x, dtype=float)

    # High-pass filter at 0.5 Hz
    bh, ah = butter_highpass(0.5, fs, order=2)
    x = filtfilt(bh, ah, x)

    # Low-pass filter at 50 Hz
    bl, al = butter_lowpass(50.0, fs, order=2)
    x = filtfilt(bl, al, x)

    # Apply notch filters at 50 Hz and 60 Hz to remove powerline interference
    for f0 in (50.0, 60.0):
        if f0 < fs / 2.0:   # Only apply if within Nyquist frequency
            q = 30.0        # Quality factor
            b, a = iirnotch(f0 / (fs / 2.0), Q=q)
            x = filtfilt(b, a, x)

    return x

def preprocess_segment(seg, fs):
    """
    Full ECGFounder-style preprocessing pipeline:
      - Trim or zero-pad the segment to exactly 10 seconds.
      - Apply HPF + LPF + notch filters.
      - Linearly resample to 500 Hz.
      - Normalize using z-score (mean/std).
      
    Parameters:
        seg (array): Raw ECG segment.
        fs (int/float): Original sampling rate.
        
    Returns:
        Preprocessed segment with length = 5000 samples (10 sec @ 500 Hz).
    """
    seg = np.asarray(seg, dtype=float)
    window_len = int(fs * WINDOW_SEC)  # expected segment length at original fs

    # Ensure fixed 10-second window: trim or pad with zeros
    if len(seg) < window_len:
        pad_len = window_len - len(seg)
        seg = np.pad(seg, (0, pad_len), mode="constant")
    elif len(seg) > window_len:
        seg = seg[:window_len]

    # Apply filtering chain
    seg = apply_ecg_filters(seg, fs)

    # Linear interpolation to 500 Hz
    t_old = np.linspace(0, WINDOW_SEC, num=len(seg), endpoint=False)
    t_new = np.linspace(0, WINDOW_SEC, num=RESAMPLED_POINTS, endpoint=False)
    seg = np.interp(t_new, t_old, seg)

    # Z-score normalization
    mean = seg.mean()
    std = seg.std()
    if std > 0:
        seg = (seg - mean) / std
    else:
        seg = seg - mean

    return seg


def get_label_map(labels):
    m = {'N': 'SN',  # Normal beat (displayed as "·" by the PhysioBank ATM, LightWAVE, pschart, and psfd)
         'L': 'LBBB',  # Left bundle branch block beat
         'R': 'RBBB',  # Right bundle branch block beat
         'B': 'IVB',  # Bundle branch block beat (unspecified)
         'A': 'PAC',  # Atrial premature beat
         'a': 'PAC',  # Aberrated atrial premature beat
         'J': 'PJC',  # Nodal (junctional) premature beat
         'S': 'PSC',  # Supraventricular premature or ectopic beat (atrial or nodal)
         'V': 'PVC',  # Premature ventricular contraction
         'r': 'PVC',  # R-on-T premature ventricular contraction
         'F': 'PVC',  # Fusion of ventricular and normal beat
         'e': 'AE',  # Atrial escape beat
         'j': 'JE',  # Nodal (junctional) escape beat
         'n': 'SE',  # Supraventricular escape beat (atrial or nodal)
         'E': 'VE',  # Ventricular escape beat
         '/': 'PACED',  # Paced beat
         'f': 'PACED',  # Fusion of paced and normal beat
         'Q': 'OTHER',  # Unclassifiable beat
         '?': 'OTHER',  # Beat not classified during learning
         '[': 'VF',  # Start of ventricular flutter/fibrillation
         '!': 'VF',  # Ventricular flutter wave
         ']': 'VF',  # End of ventricular flutter/fibrillation
         'x': 'PAC',  # Non-conducted P-wave (blocked APC)
         '(AB': 'PAC',  # Atrial bigeminy
         '(AFIB': 'AF',  # Atrial fibrillation
         '(AF': 'AF',  # Atrial fibrillation
         '(AFL': 'AFL',  # Atrial flutter
         '(ASYS': 'PAUSE',  # asystole
         '(B': 'PVC',  # Ventricular bigeminy
         '(BI': 'AVBI',  # 1° heart block
         '(BII': 'AVBII',  # 2° heart block
         '(HGEA': 'PVC',  # high grade ventricular ectopic activity
         '(IVR': 'VE',  # Idioventricular rhythm
         '(N': 'SN',  # Normal sinus rhythm
         '(NOD': 'JE',  # Nodal (A-V junctional) rhythm
         '(P': 'PACED',  # Paced rhythm
         '(PM': 'PACED',  # Paced rhythm
         '(PREX': 'WPW',  # Pre-excitation (WPW)
         '(SBR': 'SNB',  # Sinus bradycardia
         '(SVTA': 'SVT',  # Supraventricular tachyarrhythmia
         '(T': 'PVC',  # Ventricular trigeminy
         '(VER': 'VE',  # ventricular escape rhythm
         '(VF': 'VF',  # Ventricular fibrillation
         '(VFL': 'VFL',  # Ventricular flutter
         '(VT': 'VT'  # Ventricular tachycardia
         }
    out_labels = []
    for i in labels:
        if i in m:
            if m[i] in ['VF', 'VFL',  '(VF', '(VT', "VT"]:
                out_labels.append('VF/VT')
            else:
                out_labels.append("Others")
    out_labels = list(np.unique(out_labels))
    return out_labels

def normalize_linear(arr):
    arr = np.asarray(arr)
    row_min = np.min(arr, keepdims=True)
    row_max = np.max(arr, keepdims=True)
    normalize_flag = (row_max == row_min)
    row_max[normalize_flag] = 1
    row_min[normalize_flag] = 0
    arr_normalized = (arr - row_min) / (row_max - row_min)
    arr_normalized[normalize_flag.squeeze()] = arr[normalize_flag.squeeze()]
    return arr_normalized

def safe_folder_name(name: str) -> str:
    invalid = ['/', '\\', ':', '*', '?', '"', '<', '>', '|']
    out = name
    for ch in invalid:
        out = out.replace(ch, '_')
    return out

# -------------------------
# CUDB Read (CU ventricular tachyarrhythmia)
# -------------------------
def getCUDB(pre_vf_sec: int = 300):
    valid_lead = ['MLII', 'ECG', 'V5', 'V2', 'V1', 'ECG1', 'ECG2']
    window_size_t = 10  # seconds
    stride_t = 5        # seconds

    all_data = {}

    path = CU_DATASET_DIR
    recs_file = os.path.join(path, 'RECORDS')

    def is_vf_like(sym: str) -> bool:
        """Return True if the CUDB rhythm/aux_note symbol indicates VF/VT.

        full_aux_list entries look like '(VF', '(VFL', '(N', etc.
        """
        if sym is None:
            return False
        s = sym.strip()
        # rhythm/aux label matching
        if s.startswith('(VF') or s.startswith('(VFL') or s.startswith('(VT'):
            return True
        # fallback: raw symbol without parenthesis
        if s in ['VF', 'VFL', 'VT']:
            return True
        return False

    def beat_has_vf_marker(beat_syms: np.ndarray) -> bool:
        """Return True if any beat symbol in the window is a VF/flutter marker.

        CUDB atr annotations use '[' (VF/VFL onset), '!' (flutter wave),
        ']' (VF/VFL end). We treat '[' or '!' as strong VF evidence.
        A window containing only ']' is ambiguous — rhythm-based label
        takes precedence in that case.
        """
        if beat_syms is None or len(beat_syms) == 0:
            return False
        beat_set = set(beat_syms.tolist())
        if ('[' in beat_set) or ('!' in beat_set):
            return True
        return False

    with open(recs_file, 'r') as fin:
        all_record_name = fin.read().strip().split('\n')

    for record_name in all_record_name:
        if record_name in ["cu12", "cu15", "cu24", "cu25", "cu32"]:
            print("Skipping paced record:", record_name)
            continue

        tmp_ann = wfdb.rdann(os.path.join(path, record_name), 'atr')
        tmp_ann_res = tmp_ann.__dict__

        tmp_data_res = wfdb.rdsamp(os.path.join(path, record_name))
        fs = tmp_data_res[1]['fs']
        window_size = int(fs * window_size_t)
        stride_size = int(fs * stride_t)

        lead_in_data = tmp_data_res[1]['sig_name']
        my_lead_all = [ld for ld in valid_lead if ld in lead_in_data]
        if len(my_lead_all) == 0:
            continue

        # NOTE: channel is fixed to 0 (original behaviour). For proper lead
        # matching, look up my_lead_all[0] in lead_in_data instead.
        channel = 0
        tmp_data = tmp_data_res[0][:, channel]

        idx_list = np.array(tmp_ann_res['sample'])
        label_list = np.array(tmp_ann_res['symbol'])
        aux_list = np.array([i.strip('\x00') for i in tmp_ann_res['aux_note']])

        # Build full_aux_list (preserves original labelling logic)
        full_aux_list = [''] * tmp_data_res[1]['sig_len']
        for i in range(len(aux_list)):
            full_aux_list[idx_list[i]] = aux_list[i]
            if label_list[i] in ['[', '!']:
                full_aux_list[idx_list[i]] = '(VF'
            if label_list[i] in [']']:
                full_aux_list[idx_list[i]] = '(N'
        for i in range(1, len(full_aux_list)):
            if full_aux_list[i] == '':
                full_aux_list[i] = full_aux_list[i-1]

        # 2-pass labelling:
        #   Pass 1 — determine VF/non-VF per window.
        #   Pass 2 — overwrite windows before each VF onset with Pre-VF label.
        pp_data = []
        has_vf_per_window = []   # bool list
        valid_window_starts = [] # window start indices (used for onset timing)

        idx_start = 0
        while idx_start < len(tmp_data) - window_size:
            idx_end = idx_start + window_size
            raw_seg = tmp_data[idx_start:idx_end]

            if not -10 < np.mean(raw_seg) < 10 or np.std(raw_seg) == 0:
                idx_start += stride_size
                continue

            seg = preprocess_segment(raw_seg, fs)
            pp_data.append(seg)
            valid_window_starts.append(idx_start)

            # Extract beat / rhythm labels inside this window
            beat_syms   = label_list[np.logical_and(idx_list >= idx_start, idx_list <= idx_end)]
            rhythm_syms = np.array(full_aux_list[idx_start:idx_end], dtype=object)

            # VF decision: consider both beat markers and rhythm (aux) labels.
            # When only ']' (end marker) is present, vf_by_beat is False,
            # so rhythm-based detection is the decisive criterion.
            vf_by_beat   = beat_has_vf_marker(beat_syms)
            vf_by_rhythm = np.any([is_vf_like(x) for x in np.unique(rhythm_syms)])
            has_vf = bool(vf_by_beat or vf_by_rhythm)
            has_vf_per_window.append(has_vf)

            idx_start += stride_size

        # Pass 2: default label = Normal(0); VF windows = 2
        pp_label = np.zeros(len(pp_data), dtype=int)
        pp_label[np.array(has_vf_per_window, dtype=bool)] = 2

        # Find VF onset windows:
        # onset = current window is VF AND previous window is not VF
        vf_idx = np.where(pp_label == 2)[0]
        if len(vf_idx) > 0:
            onset_indices = []
            for i in vf_idx:
                if i == 0 or pp_label[i-1] != 2:
                    onset_indices.append(i)

            # Label windows in [onset - pre_vf_sec, onset) as Pre-VF(1).
            # Windows already labelled VF(2) are preserved.
            pre_vf_windows = int(np.ceil(pre_vf_sec / stride_t))  # number of stride-sized windows
            for onset_i in onset_indices:
                start_i = max(0, onset_i - pre_vf_windows)
                end_i   = onset_i  # up to but not including the onset window
                mask = (pp_label[start_i:end_i] == 0)
                pp_label[start_i:end_i][mask] = 1

        all_data["VF_" + record_name] = {"X": pp_data, "Y": pp_label}

    return all_data

# -------------------------
# VF Data (SCD + MIT-BIH NSR)
# -------------------------
def getVFData():
    window_size_t = 10  # second
    stride_t = 5  # second

    train_data = {}
    test_data = {}

    # 1) SCD dataset (sudden cardiac death holter) -> train (extract VF segments around terminal time)
    path = SCD_DATASET_DIR
    recs_file = os.path.join(path, 'RECORDS')
    if os.path.exists(recs_file):
        with open(recs_file, 'r') as fin:
            all_record_name = fin.read().strip().split('\n')
        for record_name in all_record_name:
            # skip those not in the original subset: original code had long list; keep same behavior
            if record_name in ["30", "31", "33", "34", "35", "36", "37", "38", "39", "41", "44", "45", "46", "47", "48", "50", "52"]:
                tmp_data_res = wfdb.rdsamp(os.path.join(path, record_name))
                fs = tmp_data_res[1]['fs']
                window_size = int(fs * window_size_t)
                stride = int(fs * stride_t)
                file = open(os.path.join(path, record_name + '.hea'))
                info = [int(i) for i in file.read().split()[-1].split(':')]
                time = (info[0] * 60 + info[1]) * 60 + info[2]
                time_list = [(time - 15*60, time + 5 * 60)] # 15 mins before terminal time, 5 mins after terminal time (if available)
            
                for (start_time, end_time) in time_list:
                    pp_data = []
                    pp_label = []
                    channel = 0
                    tmp_data = tmp_data_res[0][:, channel][start_time * fs: end_time * fs]

                    idx_start = 0
                    while idx_start <= len(tmp_data) - window_size:
                        idx_end = idx_start + window_size
                        tmpsegment = tmp_data[idx_start:idx_end]
                        if not -10 < np.mean(tmpsegment) < 10 or np.std(tmpsegment) == 0:
                            idx_start += stride
                            continue

                        tmpsegment = preprocess_segment(tmpsegment, fs)
                        pp_data.append(tmpsegment)
                        

                        if idx_end <= 10 * 60 * fs:
                            pp_label.append(0)
                        elif 10 * 60 * fs < idx_end <= 15 * 60 * fs:
                            pp_label.append(1)
                        else:
                            pp_label.append(2)
                            
                        idx_start += stride

                    train_data["VF_"+record_name] = {"X": pp_data, "Y": pp_label}
    else:
        print("SCD RECORDS X:", recs_file)

    # 2) MIT-BIH NSR dataset — split into train/test and append NSR samples
    path = MITBIH_DATASET_DIR
    recs_file = os.path.join(path, 'RECORDS')
    if os.path.exists(recs_file):
        with open(recs_file, 'r') as fin:
            all_record_name = fin.read().strip().split('\n')

        for key in ["train", "test"]:
            if key == "train":
                nsr_list = all_record_name[:10]
            else:
                nsr_list = all_record_name[10:]
            for record_name in nsr_list:
                tmp_data_res = wfdb.rdsamp(os.path.join(path, record_name))
                fs = tmp_data_res[1]['fs']
                window_size = int(fs * window_size_t)
                stride = int(fs * stride_t)

                segment_time_stamp = random.sample(list(range(24)), 5)

                for time_stamp in segment_time_stamp:
                    pp_data = []
                    pp_label = []
                    
                    channel = 0
                    raw = tmp_data_res[0][:, channel]
                    
                    start_idx = (time_stamp * 60) * fs
                    end_idx = (time_stamp * 60 + 20 * 60) * fs
                    tmp_data = raw[start_idx:end_idx]
                    
                    idx_start = 0
                    
                    while idx_start <= len(tmp_data) - window_size:
                        idx_end = idx_start + window_size
                        
                        raw_segment = tmp_data[idx_start:idx_end]
                        tmpsegment = preprocess_segment(raw_segment, fs)

                        if not -10 < np.mean(tmpsegment) < 10 or np.std(tmpsegment) == 0:
                            idx_start += stride
                            continue
                        
                        pp_data.append(tmpsegment)
                        pp_label.append(0)
                        idx_start += stride
                        
                    if key == "train":
                        train_data["NSR_{}_nsr_{}".format(record_name, time_stamp)] = {"X": pp_data, "Y": pp_label}
                    else:
                        test_data["NSR_{}_nsr_{}".format(record_name, time_stamp)] = {"X": pp_data, "Y": pp_label}
    else:
        print("MIT-BIH NSR RECORDS X:", recs_file)

    # 3) CUDB
    test_data.update(getCUDB())

    # Save
    data4save = {"trainData": train_data, "testData": test_data}
    return data4save

# -------------------------
# File saving (.npy and .pkl)
# -------------------------
def save_processed_data(data_dict, out_dir=OUTPUT_DIR):
    np.save(os.path.join(VF_NPY_PATH), data_dict)
    with open(os.path.join(VF_PKL_PATH), "wb") as f:
        pickle.dump(data_dict, f)
    print("Saved processed data to:", out_dir)

# -------------------------
# Dataset visualisation & preview image export
# -------------------------
def save_dataset_preview(data_dict, output_base=OUTPUT_DIR, max_per_class=None):
    """Save preview plots for each split.

    Parameters
    ----------
    data_dict     : {"trainData": {...}, "testData": {...}}
    output_base   : output directory (default: processed_data/)
    max_per_class : int or None. If set, save at most this many randomly sampled
                    images per class per record. None means save all.
    """
    for split in ["trainData", "testData"]:
        if split not in data_dict:
            continue
        split_dirname = "train" if split=="trainData" else "test"
        out_split_dir = os.path.join(output_base, split_dirname)
        os.makedirs(out_split_dir, exist_ok=True)

        records = data_dict[split]
        print(f"Processing {split} ({len(records)} records) -> {out_split_dir}")

        for rec_name, rec_dict in records.items():
            X = rec_dict.get("X", [])
            Y = rec_dict.get("Y", [])
            if not X:
                continue
            rec_folder = os.path.join(out_split_dir, safe_folder_name(rec_name))
            os.makedirs(rec_folder, exist_ok=True)

            if len(Y) == 1 and len(X) > 1:
                Y = np.repeat(Y, len(X))

            total = len(X)

            label_indices = {}
            for i, label in enumerate(Y):
                label_indices.setdefault(label, []).append(i)

            if max_per_class is None:
                selected_indices = list(range(total))
            else:
                selected_indices = []
                for idxs in label_indices.values():
                    selected_indices.extend(random.sample(idxs, min(max_per_class, len(idxs))))
                selected_indices.sort()

            for i in selected_indices:
                try:
                    arr = np.asarray(X[i]).squeeze()
                except Exception as e:
                    print(f"Failed to read sample {rec_name} idx {i} -> {e}")
                    continue
                label_val = int(Y[i]) if i < len(Y) else -1
                label_name = LABEL_NAME.get(label_val, "Unknown")

                time_axis = np.arange(len(arr)) / RESAMPLED_FS

                plt.figure(figsize=(6,2.5))
                plt.plot(time_axis, arr)
                plt.xlabel("Time (s)")
                plt.ylabel("Normalized amplitude")
                title = f"{rec_name} | idx:{i} | {label_name} ({label_val})"
                plt.title(title)
                plt.text(0.99, 0.95, f"{label_name}", transform=plt.gca().transAxes,
                         ha='right', va='top', fontsize=9, bbox=dict(boxstyle="round,pad=0.3", alpha=0.3))
                plt.tight_layout()

                fname = f"{i:04d}_label_{label_val}.png"
                fullpath = os.path.join(rec_folder, fname)
                plt.savefig(fullpath, dpi=150)
                plt.close()

            print(f"Saved {len(selected_indices)} images for '{rec_name}' (total={total})")

    print("All preview images saved under:", output_base)

# -------------------------
# Main
# -------------------------
if __name__ == "__main__":
    import argparse as _ap
    _parser = _ap.ArgumentParser(description="VF/VT dataset preprocessing")
    _parser.add_argument(
        "--all-figures",
        action="store_true",
        help="Save preview images for every sample. Default: 5 random samples per class.",
    )
    _args = _parser.parse_args()

    print("Start processing datasets...")
    set_seed(7891)
    data = getVFData()
    save_processed_data(data, OUTPUT_DIR)

    max_per_class = None if _args.all_figures else 5
    save_dataset_preview(data, OUTPUT_DIR, max_per_class=max_per_class)

    train_keys = list(data["trainData"].keys())
    test_keys = list(data["testData"].keys())
    print("Train records:", len(train_keys))
    print("Test records:", len(test_keys))
    print("Done.")



##### ECGFounder Pre processing ######
# We applied linear interpolation to resample ECG frequencies to 500 Hz. We used a high-pass filter with a
# cutoff frequency of 0.5 Hz to suppress residual baseline drift and a second-order 50 Hz Butterworth low-pass filter
# to reduce high-frequency noise. A 50/60-Hz notch filter was utilized to eliminate electrical interference. For ECG
# records longer than 10 seconds, we extracted 10-second windows in sequence. If a sequence was less than 10 seconds,
# we applied zero padding. We normalized all signals using the mean and standard deviation of each individual signal
# segment before inputting them into the model.
######################################




