"""
utils.py — Shared utility functions for the ICU Sepsis Early Warning Pipeline.

These helpers are imported by multiple notebooks to avoid code duplication.
"""

import os
import zipfile
import glob
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# COLUMN METADATA
# ─────────────────────────────────────────────

# Clinical bounds: (lower, upper) — values outside are physiologically implausible
CLINICAL_BOUNDS = {
    "HR":        (0,   300),
    "O2Sat":     (50,  100),
    "Temp":      (25,  45),
    "SBP":       (40,  300),
    "MAP":       (20,  200),
    "DBP":       (20,  200),
    "Resp":      (0,   60),
    "EtCO2":     (5,   80),
    "BaseExcess": (-30, 30),
    "HCO3":      (5,   60),
    "pH":        (6.5, 8.0),
    "PaCO2":     (10,  120),
    "SaO2":      (50,  100),
    "AST":       (0,   10000),
    "BUN":       (0,   300),
    "Alkalinephos": (0, 2000),
    "Calcium":   (3,   20),
    "Chloride":  (70,  130),
    "Creatinine": (0,  30),
    "Bilirubin_direct": (0, 50),
    "Glucose":   (20,  800),
    "Lactate":   (0,   30),
    "Magnesium": (0.5, 5),
    "Phosphate": (0.5, 15),
    "Potassium": (1.5, 9),
    "Bilirubin_total": (0, 50),
    "TroponinI": (0,   500),
    "Hct":       (10,  65),
    "Hgb":       (2,   25),
    "PTT":       (10,  200),
    "WBC":       (0,   200),
    "Fibrinogen": (50, 1500),
    "Platelets": (5,   1500),
    "Age":       (0,   120),
    "HospAdmTime": (-365, 0),   # days before ICU admit; negative means before
    "ICULOS":    (0,   500),
}

# Variable groups — drives differential imputation and feature engineering
VITALS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2"]

ROUTINE_LABS = [
    "BaseExcess", "HCO3", "pH", "PaCO2", "SaO2",
    "Glucose", "Potassium", "Sodium", "Chloride",
    "Hct", "Hgb", "WBC", "Platelets",
]

ACUITY_LABS = [
    "Lactate", "Creatinine", "BUN", "AST", "Bilirubin_total",
    "Bilirubin_direct", "Alkalinephos", "TroponinI", "PTT",
    "Fibrinogen", "Calcium", "Magnesium", "Phosphate",
]

# Variables where missingness itself may carry clinical meaning (MNAR)
MNAR_VARS = [
    "Lactate",         # ordered when sepsis suspected
    "TroponinI",       # ordered when cardiac event suspected
    "Bilirubin_total", # ordered when liver dysfunction suspected
    "PTT",             # ordered when coagulopathy suspected
    "EtCO2",           # often absent unless ventilated
]

# Forward-fill caps (in hours) per variable group
FFILL_CAPS = {
    "vitals":        24,   # vitals measured frequently; stale > 24h is rare
    "routine_labs":  48,   # routine labs may be every 12–24h
    "acuity_labs":   12,   # acuity labs: shorter staleness tolerance
    "mnar":          6,    # MNAR: do not over-propagate; keep missingness info
}


# ─────────────────────────────────────────────
# DATA INGESTION
# ─────────────────────────────────────────────

def extract_zip_if_needed(zip_path: str, extract_to: str) -> str:
    """
    If `zip_path` is a .zip file, extract it into `extract_to` and return the
    extraction directory.  If it is already a directory, return it unchanged.
    """
    zip_path = Path(zip_path)
    extract_to = Path(extract_to)

    if zip_path.is_dir():
        print(f"[extract_zip_if_needed] Input is already a directory: {zip_path}")
        return str(zip_path)

    if zip_path.suffix.lower() == ".zip":
        extract_to.mkdir(parents=True, exist_ok=True)
        print(f"[extract_zip_if_needed] Extracting {zip_path} → {extract_to} ...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_to)
        print(f"[extract_zip_if_needed] Done.")
        return str(extract_to)

    raise ValueError(f"Input path is neither a directory nor a .zip file: {zip_path}")


def discover_patient_files(root_dir: str, subsets: list = None) -> list:
    """
    Walk root_dir looking for .psv files.  Optionally restrict to specific
    subset folder names (e.g. ['training_setA', 'training_setB']).
    Returns a sorted list of (patient_id, filepath) tuples.
    """
    root_dir = Path(root_dir)
    if subsets:
        search_dirs = [root_dir / s for s in subsets if (root_dir / s).is_dir()]
    else:
        search_dirs = [root_dir]

    records = []
    for d in search_dirs:
        for fpath in sorted(d.glob("**/*.psv")):
            pid = fpath.stem  # e.g. "p000001"
            records.append((pid, str(fpath)))

    print(f"[discover_patient_files] Found {len(records)} patient files.")
    return records


def load_patient_psv(filepath: str, patient_id: str) -> pd.DataFrame:
    """
    Load a single patient .psv file.  Returns a DataFrame with a `patient_id`
    column prepended and rows sorted by ICULOS.
    """
    df = pd.read_csv(filepath, sep="|")
    df.insert(0, "patient_id", patient_id)
    if "ICULOS" in df.columns:
        df = df.sort_values("ICULOS").reset_index(drop=True)
    return df


def build_master_dataframe(patient_files: list, verbose: bool = True) -> pd.DataFrame:
    """
    Load all patient files and concatenate into one master DataFrame.
    Preserves patient-level sequence order.
    """
    frames = []
    for i, (pid, fpath) in enumerate(patient_files):
        try:
            df = load_patient_psv(fpath, pid)
            frames.append(df)
        except Exception as e:
            print(f"  [WARN] Could not load {fpath}: {e}")
        if verbose and (i + 1) % 2000 == 0:
            print(f"  Loaded {i+1}/{len(patient_files)} patients...")

    master = pd.concat(frames, ignore_index=True)
    print(f"[build_master_dataframe] Master shape: {master.shape}")
    return master


# ─────────────────────────────────────────────
# DATA CLEANING
# ─────────────────────────────────────────────

def apply_clinical_bounds(df: pd.DataFrame,
                           bounds: dict = None) -> pd.DataFrame:
    """
    Replace physiologically impossible values with NaN.
    Also adds a per-patient `bounds_violations` count column.
    """
    if bounds is None:
        bounds = CLINICAL_BOUNDS

    df = df.copy()
    violation_mask = pd.DataFrame(False, index=df.index, columns=list(bounds.keys()))

    for col, (lo, hi) in bounds.items():
        if col in df.columns:
            bad = ~df[col].between(lo, hi, inclusive="both") & df[col].notna()
            violation_mask[col] = bad
            df.loc[bad, col] = np.nan

    df["bounds_violations"] = violation_mask.sum(axis=1)
    return df


# ─────────────────────────────────────────────
# MISSINGNESS FEATURES
# ─────────────────────────────────────────────

def add_missingness_indicators(df: pd.DataFrame,
                                columns: list) -> pd.DataFrame:
    """
    For each column in `columns`, add a binary `<col>_is_missing` indicator
    BEFORE any imputation is applied.
    """
    df = df.copy()
    for col in columns:
        if col in df.columns:
            df[f"{col}_is_missing"] = df[col].isna().astype(np.int8)
    return df


def add_time_since_last_measurement(df: pd.DataFrame,
                                     columns: list) -> pd.DataFrame:
    """
    For each column, compute hours since the last actual measurement
    within each patient.  NaN if the variable has never been measured yet.
    Uses ICULOS as the time axis.
    """
    df = df.copy()
    for col in columns:
        if col not in df.columns:
            continue
        new_col = f"{col}_hrs_since_measured"
        df[new_col] = np.nan
        for pid, grp in df.groupby("patient_id", sort=False):
            idx = grp.index
            times = grp["ICULOS"].values
            vals = grp[col].values
            last_time = np.nan
            out = np.full(len(idx), np.nan)
            for i in range(len(idx)):
                if not np.isnan(vals[i]):
                    last_time = times[i]
                if not np.isnan(last_time):
                    out[i] = times[i] - last_time
            df.loc[idx, new_col] = out
    return df


# def add_measurement_frequency(df: pd.DataFrame,
#                                columns: list,
#                                windows_h: list = [4, 8, 12]) -> pd.DataFrame:
#     """
#     For each column and each window (in hours), count how many times the
#     variable was actually measured within the last `window` hours (exclusive
#     of current row, backward-looking).

#     Also adds:
#       - <col>_meas_velocity_4_8: count_last_4h / count_last_8h  (signal of acceleration)
#     """
#     df = df.copy()

#     for col in columns:
#         if col not in df.columns:
#             continue

#         for w in windows_h:
#             feat = f"{col}_n_meas_last{w}h"
#             df[feat] = 0

#         for pid, grp in df.groupby("patient_id", sort=False):
#             idx = grp.index.tolist()
#             times = grp["ICULOS"].values
#             measured = (~grp[col].isna()).values

#             for i in range(len(idx)):
#                 t = times[i]
#                 for w in windows_h:
#                     col_feat = f"{col}_n_meas_last{w}h"
#                     mask = (times[:i] >= (t - w)) & measured[:i]
#                     df.at[idx[i], col_feat] = int(mask.sum())

#         # velocity: ratio of 4h count to 8h count (clipped to avoid div-by-zero)
#         c4 = f"{col}_n_meas_last4h"
#         c8 = f"{col}_n_meas_last8h"
#         if c4 in df.columns and c8 in df.columns:
#             denom = df[c8].replace(0, np.nan)
#             df[f"{col}_meas_velocity"] = (df[c4] / denom).fillna(0).clip(0, 5)

#     return df

def add_measurement_frequency(df: pd.DataFrame,
                              columns: list,
                              windows_h: list = [4, 8, 12]) -> pd.DataFrame:
    """
    Faster measurement-frequency features.

    For each variable and each window, counts the number of prior measured
    observations within the last `window` ICU hours for each patient.

    Adds:
      - <col>_n_meas_last{w}h
      - <col>_meas_velocity   (4h / 8h ratio, if both windows exist)
    """
    import numpy as np
    import pandas as pd

    df = df.copy()

    id_col = "patient_id" if "patient_id" in df.columns else "PatientID"
    if id_col not in df.columns:
        raise KeyError("No patient id column found. Expected 'patient_id' or 'PatientID'.")
    if "ICULOS" not in df.columns:
        raise KeyError("ICULOS column not found.")

    # sort once
    df = df.sort_values([id_col, "ICULOS"]).reset_index(drop=True)

    # unique valid columns only
    columns = [c for c in dict.fromkeys(columns) if c in df.columns]

    for col in columns:
        measured_flag = df[col].notna().astype("int8")

        for w in windows_h:
            feat = f"{col}_n_meas_last{w}h"

            # rolling sum within patient, excluding current row
            df[feat] = (
                measured_flag
                .groupby(df[id_col])
                .transform(lambda s: s.shift(1).rolling(window=w, min_periods=1).sum())
                .fillna(0)
                .astype("float32")
            )

        c4 = f"{col}_n_meas_last4h"
        c8 = f"{col}_n_meas_last8h"
        if c4 in df.columns and c8 in df.columns:
            denom = df[c8].replace(0, np.nan)
            df[f"{col}_meas_velocity"] = (
                (df[c4] / denom).fillna(0).clip(0, 5).astype("float32")
            )

    return df

# ─────────────────────────────────────────────
# IMPUTATION
# ─────────────────────────────────────────────

def capped_forward_fill(df: pd.DataFrame,
                         columns: list,
                         cap_hours: int) -> pd.DataFrame:
    """
    Forward-fill within each patient, but zero out values where the last
    measurement was more than `cap_hours` ago (i.e., restore to NaN).

    Requires `add_time_since_last_measurement` to have been called first so
    that `<col>_hrs_since_measured` columns exist.
    """
    df = df.copy()
    for col in columns:
        if col not in df.columns:
            continue
        hrs_col = f"{col}_hrs_since_measured"
        # forward fill within patient
        df[col] = df.groupby("patient_id")[col].transform(
            lambda s: s.ffill()
        )
        # revert fill where staleness exceeds cap
        if hrs_col in df.columns:
            stale = df[hrs_col] > cap_hours
            df.loc[stale, col] = np.nan
    return df


def compute_stratified_medians(df: pd.DataFrame,
                                columns: list,
                                strata_col: str = "Age_bin") -> dict:
    """
    Compute per-stratum medians for remaining missingness.
    Falls back to global median if a stratum has no data.
    Returns a dict: {col: {stratum_value: median, 'global': global_median}}
    """
    result = {}
    for col in columns:
        if col not in df.columns:
            continue
        global_med = df[col].median()
        strat_med = {}
        if strata_col in df.columns:
            for stratum, grp in df.groupby(strata_col):
                m = grp[col].median()
                strat_med[stratum] = m if not np.isnan(m) else global_med
        result[col] = {"strata": strat_med, "global": global_med}
    return result


def apply_stratified_fill(df: pd.DataFrame,
                           medians: dict,
                           strata_col: str = "Age_bin") -> pd.DataFrame:
    """
    Fill remaining NaNs using stratified (or global fallback) medians.
    """
    df = df.copy()
    for col, info in medians.items():
        if col not in df.columns:
            continue
        if strata_col in df.columns:
            for stratum, med in info["strata"].items():
                mask = (df[strata_col] == stratum) & df[col].isna()
                df.loc[mask, col] = med
        # fill any still-missing with global median
        df[col] = df[col].fillna(info["global"])
    return df


# ─────────────────────────────────────────────
# FEATURE ENGINEERING
# ─────────────────────────────────────────────

def engineer_pre_icu_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Derive features related to pre-ICU hospital stay.
    HospAdmTime is typically negative (hours before ICU admit) or 0.
    """
    df = df.copy()
    if "HospAdmTime" in df.columns:
        # Convert to positive hours of pre-ICU hospital stay
        df["pre_icu_hospital_hours"] = (-df["HospAdmTime"]).clip(lower=0)
        df["direct_icu_admit"] = (df["pre_icu_hospital_hours"] < 1).astype(np.int8)
    return df


# def add_delta_features(df: pd.DataFrame,
#                         columns: list,
#                         windows_h: list = [1, 2, 4, 6]) -> pd.DataFrame:
#     """
#     Add backward-looking delta (change) features per patient.
#     delta_Xh = current_value - value X hours ago.
#     Only looks backward (no future leakage).
#     """
#     df = df.copy()
#     for col in columns:
#         if col not in df.columns:
#             continue
#         for w in windows_h:
#             feat = f"{col}_delta_{w}h"
#             df[feat] = np.nan
#             for pid, grp in df.groupby("patient_id", sort=False):
#                 idx = grp.index
#                 times = grp["ICULOS"].values
#                 vals = grp[col].values
#                 out = np.full(len(idx), np.nan)
#                 for i in range(len(idx)):
#                     t_target = times[i] - w
#                     # find closest past measurement within w±0.5h
#                     candidates = np.where(
#                         (times[:i] >= t_target - 0.5) & (times[:i] <= t_target + 0.5)
#                     )[0]
#                     if len(candidates) > 0:
#                         j = candidates[-1]
#                         if not np.isnan(vals[i]) and not np.isnan(vals[j]):
#                             out[i] = vals[i] - vals[j]
#                 df.loc[idx, feat] = out
#     return df

def add_delta_features(df, columns, windows_h=[1, 2, 4, 6]):
    """
    Add time-based delta features per patient:
    value at current hour - value N hours earlier.

    Assumes df has:
      - patient_id or PatientID
      - ICULOS
    """
    import numpy as np
    import pandas as pd

    df = df.copy()

    id_col = "patient_id" if "patient_id" in df.columns else "PatientID"
    if id_col not in df.columns:
        raise KeyError("Missing patient id column: expected 'patient_id' or 'PatientID'")
    if "ICULOS" not in df.columns:
        raise KeyError("Missing ICULOS column")

    # sort once only
    df = df.sort_values([id_col, "ICULOS"]).reset_index(drop=True)

    # keep only valid columns
    columns = [c for c in dict.fromkeys(columns) if c in df.columns]

    # work one source column at a time to avoid grouping the whole wide df
    for col in columns:
        s = df[[id_col, "ICULOS", col]].copy()

        for w in windows_h:
            prev = s[[id_col, "ICULOS", col]].copy()
            prev["ICULOS"] = prev["ICULOS"] + w
            prev = prev.rename(columns={col: f"{col}_prev_{w}h"})

            merged = s.merge(
                prev,
                on=[id_col, "ICULOS"],
                how="left"
            )

            df[f"{col}_delta_{w}h"] = (
                merged[col] - merged[f"{col}_prev_{w}h"]
            ).astype("float32")

    return df

def add_variability_features(df: pd.DataFrame,
                              columns: list,
                              windows_h: list = [4, 8]) -> pd.DataFrame:
    """
    Rolling standard deviation over backward windows for selected vitals.
    """
    df = df.copy()
    for col in columns:
        if col not in df.columns:
            continue
        for w in windows_h:
            feat = f"{col}_rollstd_{w}h"
            df[feat] = np.nan
            for pid, grp in df.groupby("patient_id", sort=False):
                idx = grp.index
                times = grp["ICULOS"].values
                vals = grp[col].values
                out = np.full(len(idx), np.nan)
                for i in range(len(idx)):
                    t = times[i]
                    mask = (times[:i+1] >= (t - w)) & (~np.isnan(vals[:i+1]))
                    if mask.sum() >= 2:
                        out[i] = np.std(vals[:i+1][mask], ddof=1)
                df.loc[idx, feat] = out
    return df


def compute_sofa_proxy(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute a partial SOFA proxy score from available PhysioNet columns.

    SOFA components approximated:
    - Respiratory:     PaO2/FiO2 proxy using O2Sat and Resp
    - Coagulation:     Platelets
    - Liver:           Bilirubin_total
    - Cardiovascular:  MAP
    - Renal:           Creatinine
    - CNS:             not available — skipped

    Each component is scored 0–4.  Composite sum added.
    Also adds SOFA delta over 4h.
    """
    df = df.copy()

    # Respiratory proxy: low O2Sat or high Resp rate
    if "O2Sat" in df.columns:
        df["sofa_resp"] = np.select(
            [df["O2Sat"] >= 95, df["O2Sat"] >= 90, df["O2Sat"] >= 85, df["O2Sat"] < 85],
            [0, 1, 2, 3], default=np.nan
        )
    else:
        df["sofa_resp"] = np.nan

    # Coagulation: Platelets (×10³/µL)
    if "Platelets" in df.columns:
        df["sofa_coag"] = np.select(
            [df["Platelets"] >= 150, df["Platelets"] >= 100,
             df["Platelets"] >= 50, df["Platelets"] < 50],
            [0, 1, 2, 3], default=np.nan
        )
    else:
        df["sofa_coag"] = np.nan

    # Liver: Bilirubin (mg/dL)
    if "Bilirubin_total" in df.columns:
        df["sofa_liver"] = np.select(
            [df["Bilirubin_total"] < 1.2, df["Bilirubin_total"] < 2.0,
             df["Bilirubin_total"] < 6.0, df["Bilirubin_total"] >= 6.0],
            [0, 1, 2, 3], default=np.nan
        )
    else:
        df["sofa_liver"] = np.nan

    # Cardiovascular: MAP
    if "MAP" in df.columns:
        df["sofa_cardio"] = np.where(df["MAP"] >= 70, 0,
                             np.where(df["MAP"] >= 65, 1, 2))
        df["sofa_cardio"] = df["sofa_cardio"].where(df["MAP"].notna(), np.nan)
    else:
        df["sofa_cardio"] = np.nan

    # Renal: Creatinine (mg/dL)
    if "Creatinine" in df.columns:
        df["sofa_renal"] = np.select(
            [df["Creatinine"] < 1.2, df["Creatinine"] < 2.0,
             df["Creatinine"] < 3.5, df["Creatinine"] >= 3.5],
            [0, 1, 2, 3], default=np.nan
        )
    else:
        df["sofa_renal"] = np.nan

    sofa_cols = ["sofa_resp", "sofa_coag", "sofa_liver", "sofa_cardio", "sofa_renal"]
    df["sofa_proxy"] = df[sofa_cols].mean(axis=1) * len(sofa_cols)  # sum with mean-based scaling

    # SOFA delta: change in composite over last 4h
    df["sofa_delta_4h"] = np.nan
    for pid, grp in df.groupby("patient_id", sort=False):
        idx = grp.index
        times = grp["ICULOS"].values
        vals = grp["sofa_proxy"].values
        out = np.full(len(idx), np.nan)
        for i in range(len(idx)):
            t_target = times[i] - 4
            candidates = np.where(
                (times[:i] >= t_target - 0.5) & (times[:i] <= t_target + 0.5)
            )[0]
            if len(candidates) > 0:
                j = candidates[-1]
                if not np.isnan(vals[i]) and not np.isnan(vals[j]):
                    out[i] = vals[i] - vals[j]
        df.loc[idx, "sofa_delta_4h"] = out

    return df


# ─────────────────────────────────────────────
# LABEL CONSTRUCTION
# ─────────────────────────────────────────────

def build_prediction_labels(df: pd.DataFrame,
                              horizon_h: int = 6) -> pd.DataFrame:
    """
    Construct early-warning label with `horizon_h`-hour lookahead.

    Rules:
      1. For each patient, find the hour when SepsisLabel first becomes 1.
      2. Label row at hour t = 1 if sepsis onset occurs within (t, t + horizon_h].
      3. Rows AT or AFTER true sepsis onset are EXCLUDED (set NaN, then dropped).
      4. Rows where SepsisLabel is already 1 are excluded to avoid leakage.

    Returns df with new column `label` and rows after onset removed.
    """
    df = df.copy()
    df["label"] = 0
    df["_exclude"] = False

    for pid, grp in df.groupby("patient_id", sort=False):
        idx = grp.index
        times = grp["ICULOS"].values
        sepsis = grp["SepsisLabel"].values

        onset_indices = np.where(sepsis == 1)[0]
        if len(onset_indices) == 0:
            # No sepsis: label = 0 for all rows; keep all
            continue

        onset_idx = onset_indices[0]
        onset_time = times[onset_idx]

        for i in range(len(idx)):
            t = times[i]
            if t >= onset_time:
                df.loc[idx[i], "_exclude"] = True
            elif onset_time - t <= horizon_h:
                df.loc[idx[i], "label"] = 1

    before = len(df)
    df = df[~df["_exclude"]].drop(columns=["_exclude"])
    after = len(df)
    print(f"[build_prediction_labels] Dropped {before - after} rows at/after onset.")
    print(f"[build_prediction_labels] Label distribution:\n{df['label'].value_counts()}")
    return df


# ─────────────────────────────────────────────
# TRAIN / TEST SPLIT
# ─────────────────────────────────────────────

def split_by_patient(df: pd.DataFrame,
                     val_frac: float = 0.15,
                     test_frac: float = 0.15,
                     seed: int = 42) -> tuple:
    """
    Split patients into train / val / test sets.
    Returns three DataFrames (train_df, val_df, test_df).
    Patient IDs never appear in more than one split.
    """
    rng = np.random.default_rng(seed)
    pids = df["patient_id"].unique()
    rng.shuffle(pids)

    n = len(pids)
    n_test = int(n * test_frac)
    n_val = int(n * val_frac)
    n_train = n - n_test - n_val

    train_ids = set(pids[:n_train])
    val_ids = set(pids[n_train:n_train + n_val])
    test_ids = set(pids[n_train + n_val:])

    train_df = df[df["patient_id"].isin(train_ids)].copy()
    val_df   = df[df["patient_id"].isin(val_ids)].copy()
    test_df  = df[df["patient_id"].isin(test_ids)].copy()

    print(f"[split_by_patient] Train: {len(train_ids)} patients | "
          f"Val: {len(val_ids)} patients | Test: {len(test_ids)} patients")
    print(f"  Train rows: {len(train_df)}, Val rows: {len(val_df)}, Test rows: {len(test_df)}")
    return train_df, val_df, test_df


# ─────────────────────────────────────────────
# MODEL EVALUATION
# ─────────────────────────────────────────────

def evaluate_model(y_true, y_prob, y_pred=None, threshold: float = 0.5,
                   model_name: str = "Model") -> dict:
    """
    Compute and print a full evaluation report for a binary classifier.
    Returns a dict of metrics.
    """
    from sklearn.metrics import (
        roc_auc_score, average_precision_score,
        confusion_matrix, classification_report,
        precision_recall_curve, roc_curve,
    )

    if y_pred is None:
        y_pred = (y_prob >= threshold).astype(int)

    auroc = roc_auc_score(y_true, y_prob)
    auprc = average_precision_score(y_true, y_prob)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1 = 2 * ppv * sensitivity / (ppv + sensitivity) if (ppv + sensitivity) > 0 else 0.0

    metrics = {
        "model": model_name, "threshold": threshold,
        "AUROC": auroc, "AUPRC": auprc,
        "Sensitivity": sensitivity, "Specificity": specificity,
        "PPV": ppv, "F1": f1,
        "TP": tp, "FP": fp, "TN": tn, "FN": fn,
    }

    print(f"\n{'='*50}")
    print(f"  {model_name} — Evaluation Report")
    print(f"{'='*50}")
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  {k:20s}: {v:.4f}")
        else:
            print(f"  {k:20s}: {v}")
    print(f"\n{classification_report(y_true, y_pred, target_names=['No Sepsis','Sepsis'])}")

    return metrics
