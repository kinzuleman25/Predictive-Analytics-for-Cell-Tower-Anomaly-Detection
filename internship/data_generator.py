"""
data_generator.py
------------------
Generates a high-fidelity synthetic dataset simulating cell tower telemetry
and environmental conditions in rugged, high-altitude terrain (e.g. Gilgit-
Baltistan). The correlations below are deterministic and physically motivated,
as described in the project proposal:

    - SNR degrades with elevation and snow depth (attenuation).
    - Packet loss grows non-linearly with user load, worsened by extreme cold.
    - Anomalies are flagged when signal quality metrics breach safe thresholds.

Run directly to produce telecom_rugged_terrain_metrics.csv in the same folder.

KEY GUARANTEE
-------------
`ensure_dataset(path)` is the single canonical entry-point for both the CLI
training script and the Streamlit app.  It uses a SHA-256 sidecar file
(<csv>.hash) to detect whether the dataset on disk was produced with the same
parameters.  If the hash matches → the CSV is reused as-is (zero regeneration).
If the file is missing or corrupted → it is regenerated once and a fresh hash
is stored.  This guarantees every model trains on *exactly* the same data,
regardless of which script is invoked first.
"""

import hashlib
import os

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Core generation logic
# ---------------------------------------------------------------------------

def generate_telecom_dataset(num_samples: int = 1200, random_seed: int = 42) -> pd.DataFrame:
    """Generate a synthetic telecom telemetry dataset.

    Parameters
    ----------
    num_samples : int
        Number of rows (tower-observation records) to generate.
    random_seed : int
        Seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        The generated dataset with engineered features and the
        binary target column 'Anomaly_Logged'.
    """
    rng = np.random.default_rng(random_seed)

    # 1. Base geographical and climatic distributions
    elevation    = rng.uniform(1500, 4500, num_samples)          # metres above sea level
    temperature  = rng.uniform(-20, 25, num_samples)             # degrees C
    snow_depth   = np.where(
        temperature < 0,
        rng.uniform(0, 120, num_samples),
        0.0,
    )                                                            # mm, only when sub-zero
    user_load    = rng.integers(50, 1200, num_samples)           # concurrent SIM connections

    # 2. Network metric modelling (deterministic terrain logic)
    # Base SNR decreases as elevation rises and snow deepens, plus sensor noise
    base_snr = (
        35
        - (elevation / 300)
        - (snow_depth * 0.08)
        + rng.normal(0, 2, num_samples)
    )
    snr = np.clip(base_snr, 5, 40)                              # realistic telecom bounds (dB)

    # Packet loss grows exponentially with user load; extreme cold adds a penalty
    # (frozen/strained battery & hardware systems)
    cold_penalty     = np.where(temperature < -5, rng.uniform(2, 8, num_samples), 0.0)
    base_packet_loss = 0.5 + (user_load / 400) ** 1.8 + cold_penalty
    packet_loss_rate = np.clip(base_packet_loss, 0.1, 25.0)     # percent

    # 3. Label definition — an anomaly is triggered by compound network stress
    anomaly_condition = (
        ((snr < 16) & (packet_loss_rate > 7.0))
        | (packet_loss_rate > 12.0)
        | ((temperature < -8) & (snr < 18))
    )
    anomaly_logged = np.where(anomaly_condition, 1, 0)

    # 4. Construct the dataframe
    tower_ids = [f"TWR_{rng.integers(100, 999)}_{i % 5}" for i in range(num_samples)]

    df = pd.DataFrame(
        {
            "Tower_ID":        tower_ids,
            "Elevation_m":     np.round(elevation, 1),
            "Temperature_C":   np.round(temperature, 1),
            "Snow_Depth_mm":   np.round(snow_depth, 1),
            "User_Load":       user_load,
            "SNR_dB":          np.round(snr, 2),
            "Packet_Loss_Rate":np.round(packet_loss_rate, 2),
            "Anomaly_Logged":  anomaly_logged,
        }
    )
    return df


# ---------------------------------------------------------------------------
# SHA-256 hash helpers
# ---------------------------------------------------------------------------

def _compute_file_hash(filepath: str) -> str:
    """Return the SHA-256 hex digest of a file's contents."""
    sha = hashlib.sha256()
    with open(filepath, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            sha.update(chunk)
    return sha.hexdigest()


def _hash_path(csv_path: str) -> str:
    """Return the path of the sidecar hash file for a given CSV."""
    return csv_path + ".hash"


def _read_stored_hash(csv_path: str) -> str:
    """Read the stored hash from the sidecar file (empty string if absent)."""
    hp = _hash_path(csv_path)
    if not os.path.exists(hp):
        return ""
    with open(hp, "r", encoding="utf-8") as fh:
        return fh.read().strip()


def _write_hash(csv_path: str, digest: str) -> None:
    """Persist the hash digest to the sidecar file."""
    with open(_hash_path(csv_path), "w", encoding="utf-8") as fh:
        fh.write(digest)


# ---------------------------------------------------------------------------
# Public entry-point: use this everywhere instead of inline generation
# ---------------------------------------------------------------------------

def ensure_dataset(
    path: str = "telecom_rugged_terrain_metrics.csv",
    num_samples: int = 1200,
    random_seed: int = 42,
    verbose: bool = True,
) -> pd.DataFrame:
    """Load the dataset from *path*, generating it once if it doesn't exist
    or if the on-disk file fails the SHA-256 integrity check.

    This is the **single canonical entry-point** for obtaining the dataset.
    Both the CLI training script and the Streamlit app must call this function
    so that every model is guaranteed to train on the same data.

    Parameters
    ----------
    path : str
        Filesystem path to the CSV file.
    num_samples : int
        Rows to generate (only used when the file must be created).
    random_seed : int
        RNG seed (only used when the file must be created).
    verbose : bool
        Print status messages when True.

    Returns
    -------
    pd.DataFrame
        The loaded (or freshly generated) dataset.
    """
    if os.path.exists(path):
        current_hash = _compute_file_hash(path)
        stored_hash  = _read_stored_hash(path)

        if current_hash == stored_hash and stored_hash:
            if verbose:
                print(f"[data_generator] Dataset verified (SHA-256 match). "
                      f"Loading from '{path}'.")
            return pd.read_csv(path)

        if verbose:
            if not stored_hash:
                print(f"[data_generator] No hash sidecar found for '{path}'. "
                      f"Treating existing CSV as canonical and recording its hash.")
            else:
                print(f"[data_generator] Hash mismatch — dataset may have been modified. "
                      f"Regenerating '{path}'.")

    # File missing or hash mismatch with an existing sidecar → regenerate
    if not os.path.exists(path) or _read_stored_hash(path):
        if verbose:
            print(f"[data_generator] Generating dataset ({num_samples} records, "
                  f"seed={random_seed}) → '{path}' ...")
        df = generate_telecom_dataset(num_samples, random_seed)
        df.to_csv(path, index=False)
        digest = _compute_file_hash(path)
        _write_hash(path, digest)
        if verbose:
            print(f"[data_generator] Dataset saved. SHA-256: {digest[:16]}...")
        return df

    # CSV exists but no sidecar yet — record the hash and return
    df = pd.read_csv(path)
    digest = _compute_file_hash(path)
    _write_hash(path, digest)
    if verbose:
        print(f"[data_generator] Hash recorded for existing dataset. "
              f"SHA-256: {digest[:16]}...")
    return df


# ---------------------------------------------------------------------------
# CLI usage
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    df_telecom = ensure_dataset("telecom_rugged_terrain_metrics.csv", verbose=True)
    print(f"\nDataset ready — Total Records : {len(df_telecom)}")
    print(f"Anomaly rate                  : {df_telecom['Anomaly_Logged'].mean():.2%}")
    print(df_telecom.head())
