"""
================================================================================
Neural Network Copulas for Synthetic Intelligence Test Data 
Preserving Psychometric Properties
================================================================================

Repository : https://github.com/[REPOSITORY]/nnc-psychometric
Authors    : Juyoung Jung, Minho Lee, and Won-Chan Lee

Description
-----------
Full replication pipeline for the Neural Network Copula (NNC) framework
described in the manuscript. The script covers:

  1.  Data loading and preprocessing
  2.  Pseudo-uniform probability integral transform (PIT)
  3.  NNC training (deep autoencoder + composite loss)
  4.  Synthetic data generation via Gaussian KDE latent sampling
  5.  2PL IRT parameter estimation (via girth)
  6.  Validation metrics:
        - Marginal probability fidelity  (MAD)
        - Inter-item correlation preservation  (RMSR)
        - IRT parameter consistency  (r, MAD, RMSD)
        - Test/conditional information functions  (TIF / CSEM)
        - Item fit statistics  (Infit / Outfit MNSQ, benchmarks [0.7, 1.3])
  7.  Monte Carlo SE estimation  (M = 500 replications)
  8.  Asymptotic SE estimation via item-level Fisher information
  9.  Confidence interval comparison and CI overlap plots
 10.  Hyperparameter sensitivity sweep  (latent_dim x KDE bandwidth)
 11.  Algorithmic stability / seed robustness check  (5 seeds)
 12.  Bootstrap CIs for marginal probability scatter  (R = 1,000 resamples)
 13.  All figures and tables exported

Data Disclaimer
---------------
Due to privacy protocols, the dataset provided in this public repository is a 
random sample consisting of 3,000 examinees across 20 items. The original 
research manuscript utilized the full operational dataset of 5,069 examinees. 
Because the sample size is smaller and the specific response records differ, 
running this pipeline will yield outcomes that vary from the exact results 
published in the paper.

Requirements
------------
    pip install torch numpy pandas scipy scikit-learn matplotlib seaborn girth openpyxl

Python >= 3.9, PyTorch >= 1.12

Usage
-----
    # Basic run (uses default hyperparameters):
    python nnc_psychometric.py

    # Point to your own data file:
    python nnc_psychometric.py --data path/to/responses.csv

Reproducibility
---------------
All stochastic operations are seeded via GLOBAL_SEED (default 42).
The KDE sampler inside generate_synthetic_data() accepts an explicit
rng argument so every Monte Carlo replication is independently seeded
and deterministic given the same GLOBAL_SEED.
================================================================================
"""

# ── Standard library ──────────────────────────────────────────────────────────
import argparse
import logging
import os
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

# ── Third-party ───────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg") 
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import seaborn as sns
from scipy import stats
from scipy.stats import norm as sp_norm

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.neighbors import KernelDensity

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")

# ── Optional IRT backend ──────────────────────────────────────────────────────
try:
    from girth import twopl_mml
    GIRTH_AVAILABLE = True
except ImportError:
    GIRTH_AVAILABLE = False

# =============================================================================
# CLI ARGUMENTS
# =============================================================================

# ---------------------------------------------------------------------------
# Edit WORKING_DIR to match your local project folder.
# ---------------------------------------------------------------------------
WORKING_DIR   = "."
DATA_FILENAME = "sample_dataset.csv"


def _resolve_paths(args: argparse.Namespace) -> tuple[str, Path]:
    """
    Return (data_path, outdir).

    Priority order for data file:
      1. --data flag (explicit, used as-is)
      2. <WORKING_DIR>/<DATA_FILENAME>  (if WORKING_DIR exists)
      3. <cwd>/<DATA_FILENAME>          (last resort)

    Priority order for output directory:
      1. --outdir flag
      2. <WORKING_DIR>/output
      3. <cwd>/output
    """
    base = Path(WORKING_DIR) if os.path.isdir(WORKING_DIR) else Path.cwd()

    if args.data is not None:
        data_path = args.data
    else:
        candidate = base / DATA_FILENAME
        data_path = str(candidate) if candidate.exists()                     else str(Path.cwd() / DATA_FILENAME)

    outdir = Path(args.outdir) if args.outdir is not None else base / "output"
    return data_path, outdir


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="NNC psychometric replication pipeline"
    )
    p.add_argument("--data",   default=None,
                   help="Path to the binary item-response CSV file.  "
                        "Defaults to <WORKING_DIR>/sample_dataset.csv.")
    p.add_argument("--outdir", default=None,
                   help="Root output directory.  "
                        "Defaults to <WORKING_DIR>/output.")
    p.add_argument("--seed",   type=int, default=42,
                   help="Global random seed (default: 42).")
    p.add_argument("--mc_reps", type=int, default=500,
                   help="Monte Carlo replications for MCSE (default: 500).")
    p.add_argument("--stability_seeds", type=int, default=5,
                   help="Number of retraining seeds for stability check "
                        "(0 = skip, default: 5).")
    p.add_argument("--sensitivity", action="store_true",
                   help="Run hyperparameter sensitivity sweep.")
    p.add_argument("--device", default="auto",
                   choices=["auto", "cpu", "cuda"],
                   help="Compute device (default: auto).")
    return p

# =============================================================================
# LOGGING
# =============================================================================

def _setup_logging(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("nnc")
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s  %(levelname)-8s  %(message)s",
                            datefmt="%H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    fh = logging.FileHandler(log_path)
    fh.setFormatter(fmt)
    logger.addHandler(sh)
    logger.addHandler(fh)
    return logger

# =============================================================================
# HYPERPARAMETER DEFAULTS
# =============================================================================

HPO_DEFAULT: dict = {
    "latent_dim":    20,
    "hidden_dims":   [256, 128, 64],
    "dropout_rate":  0.2,
    "learning_rate": 0.001,
    "batch_size":    64,
    "loss_weight":   0.1, 
    "n_epochs":      200,
    "patience":      20,
}

# Sensitivity grid
SENSITIVITY_LATENT_DIMS: list[int]   = [10, 20, 30, 50]
SENSITIVITY_BANDWIDTHS:  list[float] = [0.1, 0.2, 0.3, 0.5]
SENSITIVITY_MC_REPS:     int         = 50 

# Item-fit acceptability bounds
FIT_LB: float = 0.7
FIT_UB: float = 1.3

# =============================================================================
# DATA LOADING
# =============================================================================

def load_item_responses(
    csv_path: str,
    item_prefix: str = "I",
    n_items: int = 20,
    missing_threshold: float = 0.20,
    log: logging.Logger | None = None,
) -> tuple[np.ndarray, list[str]]:
    """
    Load a binary item-response CSV.

    The function expects columns named <prefix>01 … <prefix><n_items>
    (e.g. I01 … I20).  Rows with more than *missing_threshold* missing
    values are dropped; remaining missings are imputed with 0.

    Parameters
    ----------
    csv_path : str
        Path to the CSV file.
    item_prefix : str
        Column-name prefix (default "I").
    n_items : int
        Number of items (default 20).
    missing_threshold : float
        Maximum fraction of missing responses per row (default 0.20).

    Returns
    -------
    Y : np.ndarray, shape (N, K)
        Binary item-response matrix.
    item_names : list[str]
        Column labels (e.g. ["I01", ..., "I20"]).
    """
    def _info(msg):
        if log:
            log.info(msg)
        else:
            print(msg)

    df = pd.read_csv(csv_path)
    _info(f"Loaded CSV {df.shape[0]} rows × {df.shape[1]} columns")

    item_cols = [f"{item_prefix}{i:02d}" for i in range(1, n_items + 1)]
    available = [c for c in item_cols if c in df.columns]
    if not available:
        raise ValueError(
            f"No columns matching {item_prefix}01–{item_prefix}{n_items:02d} "
            f"found in {csv_path}."
        )

    Yi = df[available].copy()
    for col in available:
        Yi[col] = (
            Yi[col].astype(str)
                   .str.strip()
                   .replace({"00": 0, "01": 1, "0": 0, "1": 1})
        )
        Yi[col] = pd.to_numeric(Yi[col], errors="coerce")

    miss_frac = Yi.isnull().mean(axis=1)
    Yi = Yi[miss_frac < missing_threshold].fillna(0).astype(int)
    _info(f"Final matrix {Yi.shape[0]} students × {Yi.shape[1]} items")
    return Yi.values, available

# =============================================================================
# PSEUDO-UNIFORM PROBABILITY INTEGRAL TRANSFORM
# =============================================================================

def transform_to_uniform(
    Y: np.ndarray,
    p_values: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Randomised probability integral transform for binary data.

    Maps each binary response Y_{ij} to a pseudo-uniform variate U_{ij}:

        U_{ij} | Y_{ij}=1  ~  Uniform(1 − π_j,  1)
        U_{ij} | Y_{ij}=0  ~  Uniform(0,         1 − π_j)

    This is the standard discrete-copula technique for resolving the
    tie-breaking problem.
    
    It preserves the inter-item dependence structure while mapping
    marginals to Uniform(0, 1).

    Parameters
    ----------
    Y        : (N, K) binary array
    p_values : (K,) item pass-rates; computed from Y if None.
    rng      : numpy random generator; created from global seed if None.

    Returns
    -------
    U        : (N, K) pseudo-uniform matrix
    p_values : (K,) item pass-rates used for thresholding
    """
    if rng is None:
        rng = np.random.default_rng()
    if p_values is None:
        p_values = Y.mean(axis=0)

    N, K = Y.shape
    thresholds = 1.0 - p_values
    U = np.where(
        Y == 1,
        rng.uniform(thresholds, 1.0, size=(N, K)),
        rng.uniform(0.0, thresholds, size=(N, K)),
    )
    return U, p_values

# =============================================================================
# NEURAL NETWORK COPULA
# =============================================================================

class NeuralCopula(nn.Module):
    """
    Deep autoencoder that learns the copula (dependence structure) of
    binary item-response data in pseudo-uniform space.

    Architecture
    ------------
    Encoder : Input(K) → [256 → 128 → 64] → Latent(d)
              Each hidden layer: Linear → ReLU → BatchNorm → Dropout(p)
              Final layer: Linear (no activation — latent codes ∈ ℝ^d)

    Decoder : Latent(d) → [64 → 128 → 256] → Output(K)
              Mirror of encoder, ending with Sigmoid activation.
              The Sigmoid constrains outputs to (0, 1) for copula
              validity.
    """

    def __init__(
        self,
        input_dim:    int,
        latent_dim:   int,
        hidden_dims:  list[int],
        dropout_rate: float,
    ) -> None:
        super().__init__()
        self.input_dim  = input_dim
        self.latent_dim = latent_dim

        # ── Encoder ───────────────────────────────────────────────────
        enc_layers: list[nn.Module] = []
        prev = input_dim
        for h in hidden_dims:
            enc_layers += [
                nn.Linear(prev, h),
                nn.ReLU(),
                nn.BatchNorm1d(h),
                nn.Dropout(dropout_rate),
            ]
            prev = h
        enc_layers.append(nn.Linear(prev, latent_dim)) 
        self.encoder = nn.Sequential(*enc_layers)

        # ── Decoder ───────────────────────────────────────────────────
        dec_layers: list[nn.Module] = []
        prev = latent_dim
        for h in reversed(hidden_dims):
            dec_layers += [
                nn.Linear(prev, h),
                nn.ReLU(),
                nn.BatchNorm1d(h),
                nn.Dropout(dropout_rate),
            ]
            prev = h
        dec_layers += [nn.Linear(prev, input_dim), nn.Sigmoid()]
        self.decoder = nn.Sequential(*dec_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


def _copula_loss(
    output: torch.Tensor,
    target: torch.Tensor,
    lam: float,
) -> torch.Tensor:
    """
    Composite training loss:

        L = MSE(output, target)  +  λ · MSE(col_means(output), 0.5)

    The second term penalises marginal collapse — it keeps the decoded
    pseudo-uniform marginals centred at 0.5, consistent with a true
    Uniform(0, 1) distribution.
    """
    recon   = nn.functional.mse_loss(output, target)
    marginal = torch.mean((output.mean(dim=0) - 0.5) ** 2)
    return recon + lam * marginal


def train_neural_copula(
    U_train: np.ndarray,
    U_val:   np.ndarray,
    n_items: int,
    hpo:     dict,
    device:  torch.device,
    log:     logging.Logger | None = None,
) -> tuple[NeuralCopula, dict]:
    """
    Train the NNC autoencoder with early stopping.

    Parameters
    ----------
    U_train, U_val : pseudo-uniform matrices (N_train/val × K)
    n_items        : K
    hpo            : hyperparameter dict (see HPO_DEFAULT)
    device         : torch device
    log            : optional logger

    Returns
    -------
    model   : best NeuralCopula model (weights at best validation loss)
    history : dict with keys "train_loss" and "val_loss"
    """
    def _log(msg):
        if log:
            log.info(msg)

    model = NeuralCopula(
        n_items,
        hpo["latent_dim"],
        hpo["hidden_dims"],
        hpo["dropout_rate"],
    ).to(device)

    optimizer = optim.Adam(
        model.parameters(),
        lr=hpo["learning_rate"],
        betas=(0.9, 0.999),
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=hpo["patience"] // 2
    )

    U_tr = torch.FloatTensor(U_train).to(device)
    U_vl = torch.FloatTensor(U_val).to(device)

    loader = DataLoader(
        TensorDataset(U_tr, U_tr),
        batch_size=hpo["batch_size"],
        shuffle=True,
    )

    best_val   = float("inf")
    patience_c = 0
    best_state = None
    history    = {"train_loss": [], "val_loss": []}
    lam        = hpo["loss_weight"]

    for epoch in range(hpo["n_epochs"]):
        # ── Training ──────────────────────────────────────────────────
        model.train()
        running = 0.0
        for bx, by in loader:
            optimizer.zero_grad()
            loss = _copula_loss(model(bx), by, lam)
            loss.backward()
            optimizer.step()
            running += loss.item()
        avg_train = running / len(loader)
        history["train_loss"].append(avg_train)

        # ── Validation ────────────────────────────────────────────────
        model.eval()
        with torch.no_grad():
            val_loss = _copula_loss(model(U_vl), U_vl, lam).item()
        history["val_loss"].append(val_loss)
        scheduler.step(val_loss)

        if (epoch + 1) % 20 == 0:
            _log(
                f"  Epoch {epoch+1:3d}  "
                f"train={avg_train:.5f}  val={val_loss:.5f}"
            )

        # ── Early stopping ────────────────────────────────────────────
        if val_loss < best_val:
            best_val   = val_loss
            patience_c = 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            patience_c += 1
            if patience_c >= hpo["patience"]:
                _log(f"  Early stopping at epoch {epoch + 1}")
                break

    model.load_state_dict(best_state)
    return model, history

# =============================================================================
# SYNTHETIC DATA GENERATION
# =============================================================================

def generate_synthetic_data(
    model:       NeuralCopula,
    n_synthetic: int,
    p_values:    np.ndarray,
    U_train:     np.ndarray,
    device:      torch.device,
    bandwidth:   float = 0.2,
    rng:         np.random.Generator | None = None,
) -> np.ndarray:
    """
    Generate synthetic binary item responses.

    Pipeline
    --------
    1. Encode training pseudo-uniform data → latent codes Z_train.
    2. Fit a Gaussian KDE on Z_train with fixed bandwidth h.
    3. Draw N_syn synthetic latent codes from the KDE.
    4. Decode → pseudo-uniform synthetic responses U_syn ∈ (0, 1)^K.
    5. Inverse PIT (thresholding):
           Y_syn_{ij} = 1  iff  U_syn_{ij} > 1 − π_j

       This guarantees E[Y_syn_{ij}] = π_j by construction,
       preserving item difficulty.

    Parameters
    ----------
    bandwidth : float
        KDE bandwidth h (default: 0.2). See sensitivity sweep for
        results across h ∈ {0.1, 0.2, 0.3, 0.5}.
    rng : np.random.Generator
        Seeded generator for reproducible KDE sampling.
    """
    if rng is None:
        rng = np.random.default_rng()

    model.eval()
    with torch.no_grad():
        Z_train = model.encode(
            torch.FloatTensor(U_train).to(device)
        ).cpu().numpy()

    kde = KernelDensity(kernel="gaussian", bandwidth=bandwidth).fit(Z_train)

    # KDE sampling: draw a training code, add Gaussian noise ~ N(0, h²·I_d)
    seed_val   = int(rng.integers(0, 2**31))
    Z_syn      = kde.sample(n_synthetic, random_state=seed_val)

    with torch.no_grad():
        U_syn = model.decoder(
            torch.FloatTensor(Z_syn).to(device)
        ).cpu().numpy()

    U_syn    = np.clip(U_syn, 0.0, 1.0)
    Y_syn    = (U_syn > (1.0 - p_values)).astype(int)
    return Y_syn

# =============================================================================
# IRT ESTIMATION
# =============================================================================

def estimate_2pl(
    Y:       np.ndarray,
    log:     logging.Logger | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Estimate 2PL parameters via marginal maximum likelihood (MML)
    using the girth package.

    Returns
    -------
    theta : (N,) EAP ability estimates
    a     : (K,) discrimination parameters
    b     : (K,) difficulty parameters

    Falls back to zero/unit defaults if estimation fails.
    """
    if not GIRTH_AVAILABLE:
        raise RuntimeError(
            "The 'girth' package is required for IRT estimation.  "
            "Install it with: pip install girth"
        )
    try:
        res   = twopl_mml(Y.T.astype(int))
        return res["Ability"], res["Discrimination"], res["Difficulty"]
    except Exception as exc:
        msg = f"IRT estimation failed: {exc}"
        if log:
            log.warning(msg)
        else:
            print(f"WARNING: {msg}")
        N, K = Y.shape
        return np.zeros(N), np.ones(K), np.zeros(K)


def calculate_asymptotic_se_2pl(
    Y:     np.ndarray,
    theta: np.ndarray,
    a:     np.ndarray,
    b:     np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Item-level asymptotic standard errors for 2PL a and b parameters.

    Uses the observed Fisher information matrix evaluated at the
    (theta, a, b) point estimates. Because theta values are EAP
    estimates rather than the true abilities, the resulting SEs are
    approximations; they serve primarily as a benchmark against the
    Monte Carlo SEs from the NNC.

    For each item j the 2×2 information sub-matrix is:

        I_j = [[Σ_i W_ij (θ_i − b_j)²,   Σ_i W_ij a_j (θ_i − b_j)],
               [Σ_i W_ij a_j (θ_i − b_j), Σ_i W_ij a_j²           ]]

    where  W_ij = P_ij (1 − P_ij)  and  P_ij = σ(a_j(θ_i − b_j)).
    The diagonal of inv(I_j) gives the asymptotic variances.
    """
    N, K = Y.shape
    se_a = np.zeros(K)
    se_b = np.zeros(K)

    for j in range(K):
        P   = 1.0 / (1.0 + np.exp(-a[j] * (theta - b[j])))
        P   = np.clip(P, 1e-10, 1 - 1e-10)
        W   = P * (1.0 - P)

        I_aa = np.sum(W * (theta - b[j]) ** 2)
        I_bb = np.sum(W * a[j] ** 2)
        I_ab = np.sum(W * a[j] * (theta - b[j]))

        I_mat = np.array([[I_aa, I_ab], [I_ab, I_bb]])
        try:
            cov  = np.linalg.inv(I_mat)
            se_a[j] = np.sqrt(max(cov[0, 0], 0.0))
            se_b[j] = np.sqrt(max(cov[1, 1], 0.0))
        except np.linalg.LinAlgError:
            se_a[j] = 1.0 / np.sqrt(max(I_aa, 1e-10))
            se_b[j] = 1.0 / np.sqrt(max(I_bb, 1e-10))

    return se_a, se_b

# =============================================================================
# VALIDATION HELPERS
# =============================================================================

def validate_marginal_probabilities(
    Y_real: np.ndarray,
    Y_syn:  np.ndarray,
    item_names: list[str],
) -> tuple[pd.DataFrame, dict]:
    p_r = Y_real.mean(axis=0)
    p_s = Y_syn.mean(axis=0)
    abs_diff = np.abs(p_r - p_s)
    df = pd.DataFrame({
        "Item":                item_names,
        "P_Real":              p_r,
        "P_Synthetic":         p_s,
        "Absolute_Difference": abs_diff,
        "Relative_Diff_%":     abs_diff / (p_r + 1e-10) * 100,
    })
    summary = {
        "MAD":         np.mean(abs_diff),
        "Max_AbsDiff": np.max(abs_diff),
        "Correlation": np.corrcoef(p_r, p_s)[0, 1],
    }
    return df, summary


def calculate_infit_outfit(
    Y:     np.ndarray,
    theta: np.ndarray,
    a:     np.ndarray,
    b:     np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Infit and Outfit mean-square fit statistics.

    Acceptable range: [0.7, 1.3].

    Items with Outfit < 0.5 indicate severe under-dispersion.
    """
    K   = Y.shape[1]
    inf = np.zeros(K)
    out = np.zeros(K)
    for j in range(K):
        P  = np.clip(
            1.0 / (1.0 + np.exp(-a[j] * (theta - b[j]))), 1e-10, 1 - 1e-10
        )
        W  = P * (1.0 - P)
        z2 = (Y[:, j] - P) ** 2 / (W + 1e-10)
        inf[j] = np.sum(z2 * W) / np.sum(W)
        out[j] = np.mean(z2)
    return inf, out


def pairwise_rmsr(Y_real: np.ndarray, Y_syn: np.ndarray) -> tuple[float, np.ndarray]:
    """
    Root Mean Square Residual of inter-item Pearson correlations.

    Returns
    -------
    rmsr     : scalar RMSR
    residuals: (K*(K-1),) off-diagonal residuals
    """
    C_r  = np.corrcoef(Y_real.T)
    C_s  = np.corrcoef(Y_syn.T)
    diff = C_s - C_r
    mask = ~np.eye(diff.shape[0], dtype=bool)
    resid = diff[mask]
    return float(np.sqrt(np.mean(resid ** 2))), resid


def _ci(params: np.ndarray, se: np.ndarray, level: float = 0.95):
    z = sp_norm.ppf(1 - (1 - level) / 2)
    return params - z * se, params + z * se


def compare_cis(
    p_real, lo_r, hi_r,
    p_syn,  lo_s, hi_s,
) -> dict:
    w_r = hi_r - lo_r
    w_s = hi_s - lo_s
    ol  = np.maximum(0.0, np.minimum(hi_r, hi_s) - np.maximum(lo_r, lo_s))
    return {
        "width_real":     w_r,
        "width_syn":      w_s,
        "width_ratio":    w_s / (w_r + 1e-10),
        "syn_in_real":    (p_syn >= lo_r) & (p_syn <= hi_r),
        "real_in_syn":    (p_real >= lo_s) & (p_real <= hi_s),
        "overlap_ratio":  ol / ((w_r + w_s) / 2 + 1e-10),
    }

# =============================================================================
# MONTE CARLO SE
# =============================================================================

def montecarlo_se(
    model:       NeuralCopula,
    p_values:    np.ndarray,
    U_train:     np.ndarray,
    device:      torch.device,
    n_synthetic: int,
    R:           int,
    bandwidth:   float = 0.2,
    master_rng:  np.random.Generator | None = None,
    log:         logging.Logger | None = None,
) -> dict:
    """
    Estimate Monte Carlo standard errors (MCSE) for IRT parameters.

    Generates R synthetic datasets; estimates 2PL parameters for each;
    returns per-item and average MCSE plus the array of all estimates.

    Each replication uses a deterministic child seed derived from
    master_rng, so results are fully reproducible given GLOBAL_SEED.
    """
    if master_rng is None:
        master_rng = np.random.default_rng()

    a_list, b_list = [], []
    t0 = time.time()
    log_every = max(1, R // 10)

    for r in range(R):
        child_rng = np.random.default_rng(master_rng.integers(0, 2**31))
        try:
            Y_s = generate_synthetic_data(
                model, n_synthetic, p_values, U_train, device,
                bandwidth=bandwidth, rng=child_rng,
            )
            _, a_s, b_s = estimate_2pl(Y_s)
            a_list.append(a_s)
            b_list.append(b_s)
        except Exception as exc:
            if log:
                log.warning(f"MC replication {r+1} failed: {exc}")
            continue

        if (r + 1) % log_every == 0 and log:
            log.info(
                f"  MC progress: {r+1}/{R}  "
                f"elapsed={time.time()-t0:.1f}s"
            )

    if not a_list:
        K = len(p_values)
        nan_arr = np.full(K, np.nan)
        return dict(
            a_mcse_items=nan_arr, b_mcse_items=nan_arr,
            a_mc_mean=nan_arr,    b_mc_mean=nan_arr,
            a_mcse_avg=np.nan,    b_mcse_avg=np.nan,
            A_all=None,           B_all=None,
        )

    A = np.array(a_list)
    B = np.array(b_list)
    return dict(
        a_mcse_items = A.std(axis=0),
        b_mcse_items = B.std(axis=0),
        a_mc_mean    = A.mean(axis=0),
        b_mc_mean    = B.mean(axis=0),
        a_mcse_avg   = float(A.std(axis=0).mean()),
        b_mcse_avg   = float(B.std(axis=0).mean()),
        A_all        = A,
        B_all        = B,
    )

# =============================================================================
# SENSITIVITY SWEEP
# =============================================================================

def sensitivity_sweep(
    U_train:     np.ndarray,
    U_val:       np.ndarray,
    Y_train:     np.ndarray,
    p_values:    np.ndarray,
    n_items:     int,
    device:      torch.device,
    hpo_base:    dict,
    mc_reps:     int,
    master_rng:  np.random.Generator,
    log:         logging.Logger,
) -> pd.DataFrame:
    """
    Systematically vary latent_dim ∈ {10,20,30,50} and KDE bandwidth
    h ∈ {0.1,0.2,0.3,0.5}. For each configuration train the NNC,
    generate M=50 synthetic datasets, and record r_a, r_b,
    MAD_marginal, and RMSR.
    """
    records = []

    # --- latent_dim sweep ---
    for d in SENSITIVITY_LATENT_DIMS:
        log.info(f"  Sensitivity: latent_dim={d}")
        hpo = {**hpo_base, "latent_dim": d}
        rng_s = np.random.default_rng(master_rng.integers(0, 2**31))
        torch.manual_seed(int(rng_s.integers(0, 2**31)))

        model_s, _ = train_neural_copula(U_train, U_val, n_items, hpo, device)
        mc = montecarlo_se(
            model_s, p_values, U_train, device,
            n_synthetic=len(U_train), R=mc_reps,
            bandwidth=0.2, master_rng=rng_s, log=log,
        )

        # Representative synthetic dataset for MAD / RMSR
        rng_rep = np.random.default_rng(42)
        Y_s = generate_synthetic_data(
            model_s, len(U_train), p_values, U_train, device,
            bandwidth=0.2, rng=rng_rep,
        )
        _, a_s, b_s = estimate_2pl(Y_s)
        _, a_r, b_r = estimate_2pl(Y_train)

        _, marg_sum = validate_marginal_probabilities(Y_train, Y_s, [""]*n_items)
        rmsr, _     = pairwise_rmsr(Y_train, Y_s)

        records.append(dict(
            param="latent_dim", value=d,
            r_a=float(np.corrcoef(a_r, a_s)[0, 1]),
            r_b=float(np.corrcoef(b_r, b_s)[0, 1]),
            MAD_marginal=marg_sum["MAD"],
            RMSR=rmsr,
            selected=(d == hpo_base["latent_dim"]),
        ))

    # --- bandwidth sweep ---
    log.info("  Sensitivity: training base model for bandwidth sweep …")
    hpo_base_d = {**hpo_base}
    rng_bw = np.random.default_rng(master_rng.integers(0, 2**31))
    torch.manual_seed(int(rng_bw.integers(0, 2**31)))
    model_base, _ = train_neural_copula(U_train, U_val, n_items, hpo_base_d, device)

    for h in SENSITIVITY_BANDWIDTHS:
        log.info(f"  Sensitivity: bandwidth={h}")
        rng_h = np.random.default_rng(master_rng.integers(0, 2**31))
        mc = montecarlo_se(
            model_base, p_values, U_train, device,
            n_synthetic=len(U_train), R=mc_reps,
            bandwidth=h, master_rng=rng_h, log=log,
        )
        rng_rep = np.random.default_rng(42)
        Y_s = generate_synthetic_data(
            model_base, len(U_train), p_values, U_train, device,
            bandwidth=h, rng=rng_rep,
        )
        _, a_s, b_s = estimate_2pl(Y_s)
        _, a_r, b_r = estimate_2pl(Y_train)
        _, marg_sum = validate_marginal_probabilities(Y_train, Y_s, [""]*n_items)
        rmsr, _     = pairwise_rmsr(Y_train, Y_s)

        records.append(dict(
            param="bandwidth", value=h,
            r_a=float(np.corrcoef(a_r, a_s)[0, 1]),
            r_b=float(np.corrcoef(b_r, b_s)[0, 1]),
            MAD_marginal=marg_sum["MAD"],
            RMSR=rmsr,
            selected=(h == 0.2),
        ))

    return pd.DataFrame(records)

# =============================================================================
# BOOTSTRAP CIs FOR MARGINAL PROBABILITIES
# =============================================================================

def bootstrap_marginal_ci(
    Y:      np.ndarray,
    R:      int = 1000,
    level:  float = 0.95,
    rng:    np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Non-parametric bootstrap 95% CIs for item marginal probabilities.

    Parameters
    ----------
    Y     : (N, K) binary array
    R     : number of bootstrap resamples (default: 1 000)
    level : confidence level (default: 0.95)

    Returns
    -------
    ci_lo, ci_hi : (K,) lower and upper CI bounds
    """
    if rng is None:
        rng = np.random.default_rng()
    N, K  = Y.shape
    boot  = np.zeros((R, K))
    for r in range(R):
        idx      = rng.integers(0, N, size=N)
        boot[r]  = Y[idx].mean(axis=0)
    alpha = 1.0 - level
    return (
        np.percentile(boot, 100 * alpha / 2,     axis=0),
        np.percentile(boot, 100 * (1 - alpha / 2), axis=0),
    )

# =============================================================================
# FIGURE HELPERS
# =============================================================================

# Consistent style across all figures:
REAL_COLOR = "steelblue"
SYN_COLOR  = "firebrick"
REAL_LS    = "-"
SYN_LS     = "--"


def _save(fig: plt.Figure, path: Path, dpi: int = 300) -> None:
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def fig_training_history(history: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(history["train_loss"], color=REAL_COLOR, ls=REAL_LS,
            lw=2, label="Training loss")
    ax.plot(history["val_loss"],   color=SYN_COLOR,  ls=SYN_LS,
            lw=2, label="Validation loss")
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Loss",  fontsize=12)
    ax.set_title("NNC Training Progress", fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3)
    _save(fig, out)


def fig_parameter_scatter(
    a_r, a_s, b_r, b_s,
    a_lo_r, a_hi_r, a_lo_s, a_hi_s,
    b_lo_r, b_hi_r, b_lo_s, b_hi_s,
    out: Path,
) -> None:

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, r, s, lo_r, hi_r, lo_s, hi_s, lbl, xlim, ylim in [
        (axes[0], a_r, a_s, a_lo_r, a_hi_r, a_lo_s, a_hi_s,
         "Discrimination (a)", (0, 5), (0, 5)),
        (axes[1], b_r, b_s, b_lo_r, b_hi_r, b_lo_s, b_hi_s,
         "Difficulty (b)",     (-3, 3), (-3, 3)),
    ]:
        corr = float(np.corrcoef(r, s)[0, 1])
        ax.errorbar(
            r, s,
            xerr=[(r - lo_r), (hi_r - r)],
            yerr=[(s - lo_s), (hi_s - s)],
            fmt="o", color="black", ecolor="gray",
            alpha=0.7, capsize=3, ms=5,
        )
        lo, hi = xlim
        ax.plot([lo, hi], [lo, hi], color=SYN_COLOR, ls="--", lw=1.5,
                label="Perfect match")
        ax.set_xlim(xlim); ax.set_ylim(ylim)
        ax.set_xlabel(f"Real {lbl} ± 95% CI", fontsize=10)
        ax.set_ylabel(f"Synthetic {lbl} ± 95% CI", fontsize=10)
        ax.set_title(f"{lbl}\nr = {corr:.3f}", fontsize=11)
        ax.legend(fontsize=9); ax.grid(alpha=0.3)

    fig.tight_layout()
    _save(fig, out)


def fig_icc(icc_r, icc_s, theta_grid, n_items, out: Path) -> None:
    rows = (n_items + 4) // 5
    fig, axes = plt.subplots(rows, 5, figsize=(20, rows * 4))
    axes = axes.flatten()
    for j in range(n_items):
        axes[j].plot(theta_grid, icc_r[j], color=REAL_COLOR, ls=REAL_LS,
                     lw=2, label="Real")
        axes[j].plot(theta_grid, icc_s[j], color=SYN_COLOR,  ls=SYN_LS,
                     lw=2, label="Synthetic")
        axes[j].set_title(f"Item {j+1}", fontsize=9)
        axes[j].set_ylim(0, 1); axes[j].grid(alpha=0.3)
    for j in range(n_items, len(axes)):
        axes[j].set_visible(False)
    handles = [
        mlines.Line2D([], [], color=REAL_COLOR, ls=REAL_LS, lw=2, label="Real"),
        mlines.Line2D([], [], color=SYN_COLOR,  ls=SYN_LS,  lw=2, label="Synthetic"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, 0.01), fontsize=12)
    fig.tight_layout(); fig.subplots_adjust(bottom=0.06)
    _save(fig, out)


def fig_tif_sem(tif_r, tif_s, sem_r, sem_s, theta_grid, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, yr, ys, ylabel, title in [
        (axes[0], tif_r, tif_s, "Test Information",
         f"Test Information Function\nr = {np.corrcoef(tif_r, tif_s)[0,1]:.3f}"),
        (axes[1], sem_r, sem_s, "Conditional SEM",
         f"Conditional SEM\nr = {np.corrcoef(sem_r, sem_s)[0,1]:.3f}"),
    ]:
        ax.plot(theta_grid, yr, color=REAL_COLOR, ls=REAL_LS, lw=2.5, label="Real")
        ax.plot(theta_grid, ys, color=SYN_COLOR,  ls=SYN_LS,  lw=2.5, label="Synthetic")
        ax.set_xlabel("Ability (θ)", fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_title(title, fontsize=12)
        ax.legend(loc="upper left", fontsize=10); ax.grid(alpha=0.3)
    fig.tight_layout()
    _save(fig, out)


def fig_heatmaps(corr_r, corr_s, item_names, out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    diff = corr_s - corr_r
    ticks = [0, 5, 10, 15, 20]
    
    for ax, mat, title, vmin, vmax in [
        (axes[0], corr_r, "Real Data",    -1,    1),
        (axes[1], corr_s, "Synthetic Data",-1,   1),
        (axes[2], diff,   "Difference",   -0.5, 0.5),
    ]:
        im = ax.imshow(mat, cmap="RdBu_r", vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Item Number")
        ax.set_ylabel("Item Number")
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        plt.colorbar(im, ax=ax, fraction=0.046)
        
    fig.tight_layout()
    _save(fig, out)


def fig_total_score(Y_r, Y_s, out: Path) -> None:
    ts_r = Y_r.sum(axis=1)
    ts_s = Y_s.sum(axis=1)
    K    = Y_r.shape[1]
    bins = np.arange(-0.5, K + 1.5, 1)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(ts_r, bins=bins, density=True, alpha=0.55,
            color=REAL_COLOR, edgecolor="black", label="Real data")
    ax.hist(ts_s, bins=bins, density=True, alpha=0.55,
            color=SYN_COLOR,  edgecolor="black", label="Synthetic data",
            linestyle=SYN_LS)
    ax.set_xlabel("Total Score", fontsize=11)
    ax.set_ylabel("Density", fontsize=11)
    ax.set_title("Total Score Distribution", fontsize=13)
    ax.legend(fontsize=11)
    fig.tight_layout()
    _save(fig, out)


def fig_item_fit(
    infit_r, outfit_r, infit_s, outfit_s,
    n_items, out: Path,
) -> None:
    items = np.arange(1, n_items + 1)
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    w = 0.35
    for ax, yr, ys, label in [
        (axes[0], infit_r,  infit_s,  "Infit MNSQ"),
        (axes[1], outfit_r, outfit_s, "Outfit MNSQ"),
    ]:
        ax.bar(items - w/2, yr, w, label="Real",      color=REAL_COLOR, edgecolor="black", alpha=0.8)
        ax.bar(items + w/2, ys, w, label="Synthetic", color=SYN_COLOR,  edgecolor="black",
               alpha=0.8, linewidth=1.5, linestyle="--")
        ax.axhline(FIT_LB, color="black", ls=":", lw=1.5, label=f"Bound [{FIT_LB}, {FIT_UB}]")
        ax.axhline(FIT_UB, color="black", ls=":", lw=1.5)
        ax.set_xlabel("Item Number", fontsize=11)
        ax.set_ylabel(label, fontsize=11)
        ax.set_title(label, fontsize=12)
        ax.set_xticks(items)
        ax.legend(fontsize=10)
        ax.grid(axis="y", alpha=0.3)
    handles = axes[0].get_legend_handles_labels()[0]
    fig.legend(handles, ["Real", "Synthetic", f"Bounds [{FIT_LB}, {FIT_UB}]"],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.02), fontsize=12)
    fig.tight_layout(); fig.subplots_adjust(bottom=0.10)
    _save(fig, out)


def fig_se_comparison(
    se_a_real, se_b_real,
    mcse_a,    mcse_b,
    out: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    labels = ["Asymptotic\n(Real)", "Monte Carlo\n(Synthetic)"]
    for ax, r_val, s_val, title in [
        (axes[0], se_a_real, mcse_a, "Discrimination (a)"),
        (axes[1], se_b_real, mcse_b, "Difficulty (b)"),
    ]:
        ax.bar(labels, [r_val, s_val],
               color=[REAL_COLOR, SYN_COLOR], edgecolor="black", alpha=0.8)
        ax.set_ylabel("Mean Standard Error", fontsize=11)
        ax.set_title(title, fontsize=12)
        ax.set_ylim(0, max(r_val, s_val) * 1.4)
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    _save(fig, out)


def fig_ci_overlap(
    a_r, a_lo_r, a_hi_r, a_s, a_lo_s, a_hi_s,
    b_r, b_lo_r, b_hi_r, b_s, b_lo_s, b_hi_s,
    n_items, out: Path,
) -> None:
    items = np.arange(1, n_items + 1)
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    for ax, r, lo_r, hi_r, s, lo_s, hi_s, xlabel in [
        (axes[0], a_r, a_lo_r, a_hi_r, a_s, a_lo_s, a_hi_s,
         "Discrimination (a)"),
        (axes[1], b_r, b_lo_r, b_hi_r, b_s, b_lo_s, b_hi_s,
         "Difficulty (b)"),
    ]:
        for i, idx in enumerate(items - 1):
            ax.plot([lo_r[idx], hi_r[idx]], [i, i],
                    color=REAL_COLOR, ls=REAL_LS, lw=1.8, alpha=0.8)
            ax.plot(r[idx], i, "o", color=REAL_COLOR, ms=5)
            ax.plot([lo_s[idx], hi_s[idx]], [i, i],
                    color=SYN_COLOR, ls=SYN_LS, lw=1.8, alpha=0.8)
            ax.plot(s[idx], i, "o", color=SYN_COLOR, ms=5)
        ax.set_yticks(range(n_items))
        ax.set_yticklabels([str(i) for i in items])
        ax.set_xlabel(xlabel, fontsize=11)
        ax.set_ylabel("Item Number", fontsize=11)
        ax.set_title(f"{xlabel} — 95% CI Overlap", fontsize=12)
        ax.grid(alpha=0.3)
    handles = [
        mlines.Line2D([], [], color=REAL_COLOR, ls=REAL_LS, lw=2, label="Real"),
        mlines.Line2D([], [], color=SYN_COLOR,  ls=SYN_LS,  lw=2, label="Synthetic"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, 0.02), fontsize=12)
    fig.tight_layout(); fig.subplots_adjust(bottom=0.08)
    _save(fig, out)


def fig_marginal_validation(
    marg_df: pd.DataFrame,
    p_lo_r: np.ndarray, p_hi_r: np.ndarray,
    p_lo_s: np.ndarray, p_hi_s: np.ndarray,
    out: Path,
) -> None:

    n   = len(marg_df)
    items = np.arange(1, n + 1)
    p_r = marg_df["P_Real"].values
    p_s = marg_df["P_Synthetic"].values

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # Left: scatter with bootstrap CIs
    ax1.errorbar(
        p_r, p_s,
        xerr=[(p_r - p_lo_r), (p_hi_r - p_r)],
        yerr=[(p_s - p_lo_s), (p_hi_s - p_s)],
        fmt="o", color="black", ecolor="gray", alpha=0.7, capsize=3, ms=5,
    )
    ax1.plot([0, 1], [0, 1], color=SYN_COLOR, ls="--", lw=1.5)
    ax1.set_xlim(0, 1); ax1.set_ylim(0, 1)
    ax1.set_xlabel("Real P(X=1) ± 95% CI", fontsize=11)
    ax1.set_ylabel("Synthetic P(X=1) ± 95% CI", fontsize=11)
    ax1.set_title("Marginal Probability Preservation", fontsize=12)

    # Right: item-level absolute deviation bar chart
    mad = marg_df["Absolute_Difference"].values * 100
    ax2.bar(items, mad, color="gray", edgecolor="black", alpha=0.8)
    ax2.axhline(y=mad.mean(), color="black", ls="-",
                label=f"Mean = {mad.mean():.2f}%")
    ax2.set_xlabel("Item Number", fontsize=11)
    ax2.set_ylabel("Absolute Difference (%)", fontsize=11)
    ax2.set_title("Item-Level Marginal Deviations", fontsize=12)
    ax2.set_xticks(items)
    ax2.legend(fontsize=10)

    fig.tight_layout()
    _save(fig, out)


def fig_pairwise_residuals(residuals: np.ndarray, rmsr: float, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(residuals, bins=30, color="gray", edgecolor="black", alpha=0.8)
    ax.axvline(0, color=SYN_COLOR, ls="--", lw=2)
    ax.set_title(
        f"Pairwise Correlation Residuals\nRMSR = {rmsr:.4f}", fontsize=13
    )
    ax.set_xlabel("Synthetic r − Real r", fontsize=11)
    ax.set_ylabel("Frequency", fontsize=11)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    _save(fig, out)


def fig_ability_density(theta_r: np.ndarray, theta_s: np.ndarray, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.kdeplot(theta_r, color=REAL_COLOR, fill=True,  alpha=0.35,
                label="Real (EAP)", ax=ax)
    sns.kdeplot(theta_s, color=SYN_COLOR,  fill=True,  alpha=0.35,
                label="Synthetic (EAP)", linestyle=SYN_LS, ax=ax)
    ax.set_xlabel("Ability (θ)", fontsize=11)
    ax.set_ylabel("Density", fontsize=11)
    ax.set_title("Posterior Ability Distribution", fontsize=13)
    ax.set_xlim(-4, 4)
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    _save(fig, out)


def fig_mcse_bars(a_mcse: np.ndarray, b_mcse: np.ndarray, n_items: int, out: Path) -> None:
    items = np.arange(1, n_items + 1)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 9))
    for ax, vals, label in [
        (ax1, a_mcse, "Discrimination (a) — MCSE"),
        (ax2, b_mcse, "Difficulty (b) — MCSE"),
    ]:
        ax.bar(items, vals, color="gray", edgecolor="black", alpha=0.8)
        ax.set_xlabel("Item Number", fontsize=11)
        ax.set_ylabel("Monte Carlo SE", fontsize=11)
        ax.set_title(label, fontsize=12)
        ax.set_xticks(items)
        ax.set_ylim(0, max(vals.max(), 0.01) * 1.4)
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    _save(fig, out)

# =============================================================================
# MAIN PIPELINE
# =============================================================================

def main() -> None:
    args              = _build_parser().parse_args()
    data_path, outdir = _resolve_paths(args)

    # ── Directory structure ────────────────────────────────────────────
    dirs = {
        "data":    outdir / "01_Data",
        "tables":  outdir / "02_Tables",
        "figures": outdir / "03_Figures",
        "reports": outdir / "04_Reports",
    }
    for d in [outdir, *dirs.values()]:
        d.mkdir(parents=True, exist_ok=True)

    log = _setup_logging(outdir / "run.log")

    log.info("=" * 70)
    log.info("NNC PSYCHOMETRIC PIPELINE")
    log.info(f"  data       : {data_path}")
    log.info(f"  seed       : {args.seed}")
    log.info(f"  mc_reps    : {args.mc_reps}")
    log.info(f"  sensitivity: {args.sensitivity}")
    log.info("=" * 70)

    if not GIRTH_AVAILABLE:
        log.error("'girth' not found.  Install: pip install girth")
        sys.exit(1)

    # ── Seeding ───────────────────────────────────────────────────────
    SEED = args.seed
    master_rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    log.info(f"Device: {device}")

    # ── Figure style ──────────────────────────────────────────────────
    sns.set_style("whitegrid")
    plt.rcParams.update({"figure.dpi": 300, "font.size": 10})

    # =========================================================================
    # STEP 1: LOAD DATA
    # =========================================================================
    log.info("\nSTEP 1: Loading data …")
    Y_full, item_names = load_item_responses(data_path, log=log)
    N, K = Y_full.shape

    # =========================================================================
    # STEP 2: TRAIN / VAL / TEST SPLIT + PSEUDO-UNIFORM TRANSFORM
    # =========================================================================
    log.info("\nSTEP 2: Splitting data and applying pseudo-uniform PIT …")
    Y_train_full, Y_test = train_test_split(Y_full, test_size=0.20, random_state=SEED)
    Y_train,      Y_val  = train_test_split(Y_train_full, test_size=0.20, random_state=SEED)

    rng_pit_tr = np.random.default_rng(master_rng.integers(0, 2**31))
    rng_pit_vl = np.random.default_rng(master_rng.integers(0, 2**31))
    U_train, p_values = transform_to_uniform(Y_train, rng=rng_pit_tr)
    U_val,   _        = transform_to_uniform(Y_val, p_values=p_values, rng=rng_pit_vl)

    log.info(f"  Train: {Y_train.shape}, Val: {Y_val.shape}, Test: {Y_test.shape}")

    # =========================================================================
    # STEP 3: TRAIN NNC
    # =========================================================================
    log.info("\nSTEP 3: Training NNC …")
    torch.manual_seed(SEED)
    t_train_start = time.time()
    model, history = train_neural_copula(
        U_train, U_val, K, HPO_DEFAULT, device, log=log
    )
    t_train = time.time() - t_train_start
    log.info(f"  Training time: {t_train:.1f} s")

    fig_training_history(history, dirs["figures"] / "Fig_S1_Training_History.png")

    # =========================================================================
    # STEP 4: GENERATE PRIMARY SYNTHETIC DATASET (seed = 42)
    # =========================================================================
    log.info("\nSTEP 4: Generating primary synthetic dataset (seed=42) …")
    rng_gen = np.random.default_rng(42)
    t_gen_start = time.time()
    Y_syn = generate_synthetic_data(
        model, len(Y_train), p_values, U_train, device, rng=rng_gen
    )
    t_gen = time.time() - t_gen_start
    log.info(f"  Generation time: {t_gen:.2f} s")

    pd.DataFrame(Y_syn, columns=item_names).to_csv(
        dirs["data"] / "Synthetic_Response_Data.csv", index=False
    )

    # =========================================================================
    # STEP 5: 2PL IRT ESTIMATION
    # =========================================================================
    log.info("\nSTEP 5: 2PL IRT estimation …")
    theta_r, a_r, b_r = estimate_2pl(Y_train, log)
    theta_s, a_s, b_s = estimate_2pl(Y_syn,   log)

    min_n = min(len(theta_r), len(theta_s))
    theta_r_c, theta_s_c = theta_r[:min_n], theta_s[:min_n]

    # IRT-derived curves
    theta_grid = np.linspace(-4, 4, 100)
    icc_r, icc_s, iif_r, iif_s = [], [], [], []
    for j in range(K):
        P_r = 1 / (1 + np.exp(-a_r[j] * (theta_grid - b_r[j])))
        P_s = 1 / (1 + np.exp(-a_s[j] * (theta_grid - b_s[j])))
        icc_r.append(P_r); icc_s.append(P_s)
        iif_r.append(a_r[j]**2 * P_r * (1 - P_r))
        iif_s.append(a_s[j]**2 * P_s * (1 - P_s))
    icc_r  = np.array(icc_r);  icc_s  = np.array(icc_s)
    tif_r  = np.sum(iif_r, axis=0); tif_s  = np.sum(iif_s, axis=0)
    sem_r  = 1 / np.sqrt(tif_r + 1e-10)
    sem_s  = 1 / np.sqrt(tif_s + 1e-10)

    infit_r, outfit_r = calculate_infit_outfit(Y_train, theta_r, a_r, b_r)
    infit_s, outfit_s = calculate_infit_outfit(Y_syn,   theta_s, a_s, b_s)

    # =========================================================================
    # STEP 6: ASYMPTOTIC SE (REAL)
    # =========================================================================
    log.info("\nSTEP 6: Asymptotic SE (real data) …")
    se_a_asy, se_b_asy = calculate_asymptotic_se_2pl(Y_train, theta_r, a_r, b_r)
    log.info(f"  Mean ASE: a={se_a_asy.mean():.4f}, b={se_b_asy.mean():.4f}")

    # =========================================================================
    # STEP 7: BOOTSTRAP CIs FOR MARGINAL PROBABILITIES
    # =========================================================================
    log.info("\nSTEP 7: Bootstrap CIs for marginal probabilities …")
    rng_boot = np.random.default_rng(master_rng.integers(0, 2**31))
    p_lo_r, p_hi_r = bootstrap_marginal_ci(Y_train, R=1000, rng=rng_boot)
    p_lo_s, p_hi_s = bootstrap_marginal_ci(Y_syn,   R=1000, rng=rng_boot)

    # =========================================================================
    # STEP 8: MONTE CARLO SE (SYNTHETIC)
    # =========================================================================
    log.info(f"\nSTEP 8: Monte Carlo SE (M={args.mc_reps}) …")
    rng_mc = np.random.default_rng(master_rng.integers(0, 2**31))
    t_mc_start = time.time()
    mc = montecarlo_se(
        model, p_values, U_train, device,
        n_synthetic=len(Y_train),
        R=args.mc_reps,
        bandwidth=HPO_DEFAULT.get("kde_bandwidth", 0.2),
        master_rng=rng_mc,
        log=log,
    )
    t_mc = time.time() - t_mc_start
    log.info(f"  MC total time: {t_mc:.1f} s  (M={args.mc_reps})")
    log.info(f"  Mean MCSE: a={mc['a_mcse_avg']:.4f}, b={mc['b_mcse_avg']:.4f}")

    # =========================================================================
    # STEP 9: CONFIDENCE INTERVALS + CI COMPARISON
    # =========================================================================
    log.info("\nSTEP 9: CIs and overlap analysis …")
    a_lo_r, a_hi_r = _ci(a_r, se_a_asy)
    b_lo_r, b_hi_r = _ci(b_r, se_b_asy)
    a_lo_s, a_hi_s = _ci(a_s, mc["a_mcse_items"])
    b_lo_s, b_hi_s = _ci(b_s, mc["b_mcse_items"])
    ci_a = compare_cis(a_r, a_lo_r, a_hi_r, a_s, a_lo_s, a_hi_s)
    ci_b = compare_cis(b_r, b_lo_r, b_hi_r, b_s, b_lo_s, b_hi_s)

    # =========================================================================
    # STEP 10: VALIDATION METRICS
    # =========================================================================
    log.info("\nSTEP 10: Validation metrics …")
    marg_df, marg_sum = validate_marginal_probabilities(Y_train, Y_syn, item_names)
    rmsr, resid       = pairwise_rmsr(Y_train, Y_syn)
    log.info(f"  MAD_marginal={marg_sum['MAD']:.4f}  RMSR={rmsr:.4f}")
    log.info(f"  r_a={np.corrcoef(a_r,a_s)[0,1]:.4f}  "
             f"r_b={np.corrcoef(b_r,b_s)[0,1]:.4f}")

    # =========================================================================
    # STEP 11: SENSITIVITY SWEEP
    # =========================================================================
    log.info("\nSTEP 11: Hyperparameter sensitivity sweep …")
    rng_sen = np.random.default_rng(master_rng.integers(0, 2**31))
    sens_df = sensitivity_sweep(
    U_train, U_val, Y_train, p_values, K, device,
    HPO_DEFAULT, SENSITIVITY_MC_REPS, rng_sen, log,
    )
    sens_df.to_excel(dirs["tables"] / "Table_Sensitivity.xlsx", index=False)
    log.info("Saved Table_Sensitivity.xlsx")

    # =========================================================================
    # STEP 12: ALGORITHMIC STABILITY (seed robustness)
    # =========================================================================
    stability_seeds = [101, 202, 303, 404, 505][: args.stability_seeds]
    stab_records    = []
    if stability_seeds:
        log.info(f"\nSTEP 12: Stability check ({len(stability_seeds)} seeds) …")
        for seed_s in stability_seeds:
            log.info(f"  Seed {seed_s} …")
            torch.manual_seed(seed_s)
            rng_s   = np.random.default_rng(seed_s)
            U_tr_s, p_s = transform_to_uniform(
                Y_train, rng=np.random.default_rng(seed_s)
            )
            U_vl_s, _   = transform_to_uniform(
                Y_val, p_values=p_s, rng=np.random.default_rng(seed_s + 1)
            )
            m_s, _ = train_neural_copula(U_tr_s, U_vl_s, K, HPO_DEFAULT, device)
            Y_rep  = generate_synthetic_data(
                m_s, len(Y_train), p_s, U_tr_s, device, rng=rng_s
            )
            try:
                _, a_rep, b_rep = estimate_2pl(Y_rep)
                n_c = min(len(theta_r), len(Y_rep))
                _, a_rep_r, b_rep_r = estimate_2pl(Y_train)
                _, marg_s = validate_marginal_probabilities(Y_train, Y_rep, item_names)
                stab_records.append({
                    "Seed":        seed_s,
                    "r_a":         float(np.corrcoef(a_rep_r, a_rep)[0, 1]),
                    "r_b":         float(np.corrcoef(b_rep_r, b_rep)[0, 1]),
                    "MAD_marginal": marg_s["MAD"],
                })
                log.info(
                    f"    r_a={stab_records[-1]['r_a']:.3f}  "
                    f"r_b={stab_records[-1]['r_b']:.3f}  "
                    f"MAD={stab_records[-1]['MAD_marginal']:.4f}"
                )
            except Exception as exc:
                log.warning(f"  Seed {seed_s} failed: {exc}")

        if stab_records:
            df_stab = pd.DataFrame(stab_records)
            df_sum  = df_stab.describe().loc[["mean", "std", "min", "max"]]
            with pd.ExcelWriter(dirs["tables"] / "Table_Seed_Stability.xlsx") as xw:
                df_stab.to_excel(xw, sheet_name="Per_Seed",    index=False)
                df_sum.to_excel( xw, sheet_name="Summary_Stats")
            log.info("  Saved Table_Seed_Stability.xlsx")
    else:
        log.info("\nSTEP 12: Stability check skipped.")

    # =========================================================================
    # STEP 13: EXPORT TABLES
    # =========================================================================
    log.info("\nSTEP 13: Exporting tables …")

    # Table 1 — Summary statistics
    pd.DataFrame({
        "Metric": [
            "r_theta", "MAD_theta", "RMSD_theta",
            "r_a",     "MAD_a",     "RMSD_a",
            "r_b",     "MAD_b",     "RMSD_b",
            "r_TIF",   "r_SEM",
            "MAD_marginal", "RMSR",
            "MCSE_a_avg",   "MCSE_b_avg",
            "MCSE_ASE_ratio_a", "MCSE_ASE_ratio_b",
        ],
        "Value": [
            np.corrcoef(theta_r_c, theta_s_c)[0, 1],
            mean_absolute_error(theta_r_c, theta_s_c),
            np.sqrt(mean_squared_error(theta_r_c, theta_s_c)),
            np.corrcoef(a_r, a_s)[0, 1],
            mean_absolute_error(a_r, a_s),
            np.sqrt(mean_squared_error(a_r, a_s)),
            np.corrcoef(b_r, b_s)[0, 1],
            mean_absolute_error(b_r, b_s),
            np.sqrt(mean_squared_error(b_r, b_s)),
            np.corrcoef(tif_r, tif_s)[0, 1],
            np.corrcoef(sem_r, sem_s)[0, 1],
            marg_sum["MAD"],
            rmsr,
            mc["a_mcse_avg"],
            mc["b_mcse_avg"],
            mc["a_mcse_avg"] / (se_a_asy.mean() + 1e-10),
            mc["b_mcse_avg"] / (se_b_asy.mean() + 1e-10),
        ],
    }).to_excel(dirs["tables"] / "Table1_Summary_Statistics.xlsx", index=False)

    # Table 2 — Item-level parameters + SE/CI
    pd.DataFrame({
        "Item":          item_names,
        "a_Real":        a_r,
        "a_Synthetic":   a_s,
        "a_MC_Mean":     mc["a_mc_mean"],
        "a_SE_Asymp":    se_a_asy,
        "a_SE_MC":       mc["a_mcse_items"],
        "a_MCSE_ASE":    mc["a_mcse_items"] / (se_a_asy + 1e-10),
        "b_Real":        b_r,
        "b_Synthetic":   b_s,
        "b_MC_Mean":     mc["b_mc_mean"],
        "b_SE_Asymp":    se_b_asy,
        "b_SE_MC":       mc["b_mcse_items"],
        "b_MCSE_ASE":    mc["b_mcse_items"] / (se_b_asy + 1e-10),
        "Infit_Real":    infit_r,
        "Infit_Syn":     infit_s,
        "Outfit_Real":   outfit_r,
        "Outfit_Syn":    outfit_s,
        "Outfit_flag":   (outfit_s < 0.5).astype(int),
    }).to_excel(dirs["tables"] / "Table2_Item_Parameters.xlsx", index=False)

    # Table 3 — MC mean vs real (single-dataset disambiguation)
    pd.DataFrame({
        "Item":        item_names,
        "a_Real":      a_r,
        "a_Syn_seed42": a_s,                 
        "a_MC_Mean":   mc["a_mc_mean"],     
        "a_Diff_seed42": a_s - a_r,
        "a_Diff_MC":   mc["a_mc_mean"] - a_r,
        "b_Real":      b_r,
        "b_Syn_seed42": b_s,
        "b_MC_Mean":   mc["b_mc_mean"],
        "b_Diff_seed42": b_s - b_r,
        "b_Diff_MC":   mc["b_mc_mean"] - b_r,
    }).to_excel(dirs["tables"] / "Table3_MC_Mean_Comparison.xlsx", index=False)

    # Table 4 — Inter-item correlations
    C_r = np.corrcoef(Y_train.T)
    C_s = np.corrcoef(Y_syn.T)
    with pd.ExcelWriter(dirs["tables"] / "Table4_InterItem_Correlations.xlsx") as xw:
        pd.DataFrame(C_r, columns=item_names, index=item_names).to_excel(
            xw, sheet_name="Real")
        pd.DataFrame(C_s, columns=item_names, index=item_names).to_excel(
            xw, sheet_name="Synthetic")
        pd.DataFrame(C_s - C_r, columns=item_names, index=item_names).to_excel(
            xw, sheet_name="Residuals")

    # Table 5 — Marginal probabilities
    marg_df.to_excel(dirs["tables"] / "Table5_Marginal_Probabilities.xlsx", index=False)

    # Table 6 — CI coverage
    pd.DataFrame({
        "Parameter":          ["Discrimination (a)", "Difficulty (b)"],
        "Syn_in_Real_CI_%":   [ci_a["syn_in_real"].mean()*100, ci_b["syn_in_real"].mean()*100],
        "Real_in_Syn_CI_%":   [ci_a["real_in_syn"].mean()*100, ci_b["real_in_syn"].mean()*100],
        "Mean_Overlap_Ratio": [ci_a["overlap_ratio"].mean(), ci_b["overlap_ratio"].mean()],
        "Mean_Width_Ratio":   [ci_a["width_ratio"].mean(),   ci_b["width_ratio"].mean()],
    }).to_excel(dirs["tables"] / "Table6_CI_Coverage.xlsx", index=False)

    # Table 7 — Total score descriptives
    ts_r = Y_train.sum(axis=1)
    ts_s = Y_syn.sum(axis=1)
    pd.DataFrame({
        "Statistic":    ["Mean", "SD", "Skewness", "Kurtosis", "Min", "Max"],
        "Real":         [ts_r.mean(), ts_r.std(), stats.skew(ts_r), stats.kurtosis(ts_r), ts_r.min(), ts_r.max()],
        "Synthetic":    [ts_s.mean(), ts_s.std(), stats.skew(ts_s), stats.kurtosis(ts_s), ts_s.min(), ts_s.max()],
    }).to_excel(dirs["tables"] / "Table7_Total_Score_Stats.xlsx", index=False)

    # Table 8 — SE summary
    pd.DataFrame({
        "Parameter":     ["Discrimination (a)", "Difficulty (b)"],
        "ASE_Real_avg":  [se_a_asy.mean(), se_b_asy.mean()],
        "MCSE_Syn_avg":  [mc["a_mcse_avg"], mc["b_mcse_avg"]],
        "MCSE_ASE_ratio":[mc["a_mcse_avg"] / (se_a_asy.mean() + 1e-10),
                          mc["b_mcse_avg"] / (se_b_asy.mean() + 1e-10)],
    }).to_excel(dirs["tables"] / "Table8_SE_Summary.xlsx", index=False)

    log.info("  All tables saved.")

    # =========================================================================
    # STEP 14: GENERATE FIGURES
    # =========================================================================
    log.info("\nSTEP 14: Generating figures …")
    F = dirs["figures"]

    fig_parameter_scatter(
        a_r, a_s, b_r, b_s,
        a_lo_r, a_hi_r, a_lo_s, a_hi_s,
        b_lo_r, b_hi_r, b_lo_s, b_hi_s,
        F / "Fig1_Parameter_Scatter.png",
    )
    fig_icc(icc_r, icc_s, theta_grid, K, F / "Fig2_ICC.png")
    fig_tif_sem(tif_r, tif_s, sem_r, sem_s, theta_grid, F / "Fig3_TIF_SEM.png")
    fig_heatmaps(C_r, C_s, item_names, F / "Fig4_Heatmaps.png")
    fig_total_score(Y_train, Y_syn, F / "Fig5_Total_Score.png")
    fig_item_fit(infit_r, outfit_r, infit_s, outfit_s, K, F / "Fig6_Item_Fit.png")
    fig_se_comparison(
        float(se_a_asy.mean()), float(se_b_asy.mean()),
        mc["a_mcse_avg"],       mc["b_mcse_avg"],
        F / "Fig7_SE_Comparison.png",
    )
    fig_marginal_validation(
        marg_df, p_lo_r, p_hi_r, p_lo_s, p_hi_s,
        F / "Fig8_Marginal_Validation.png",
    )
    fig_pairwise_residuals(resid, rmsr, F / "Fig9_Pairwise_Residuals.png")
    fig_ability_density(theta_r, theta_s, F / "Fig10_Ability_Density.png")
    fig_mcse_bars(mc["a_mcse_items"], mc["b_mcse_items"], K, F / "Fig11_MCSE_Bars.png")
    fig_ci_overlap(
        a_r, a_lo_r, a_hi_r, a_s, a_lo_s, a_hi_s,
        b_r, b_lo_r, b_hi_r, b_s, b_lo_s, b_hi_s,
        K, F / "Fig12_CI_Overlap.png",
    )
    log.info("  All figures saved.")

    # =========================================================================
    # FINAL SUMMARY
    # =========================================================================
    log.info("\n" + "=" * 70)
    log.info("PIPELINE COMPLETE")
    log.info(f"  Training time      : {t_train:.1f} s")
    log.info(f"  Generation time    : {t_gen:.2f} s  (N={len(Y_train)})")
    log.info(f"  MC SE time (M={args.mc_reps}): {t_mc:.1f} s")
    log.info(f"  r_a = {np.corrcoef(a_r,a_s)[0,1]:.4f}   "
             f"r_b = {np.corrcoef(b_r,b_s)[0,1]:.4f}")
    log.info(f"  MAD_marginal = {marg_sum['MAD']:.4f}   RMSR = {rmsr:.4f}")
    log.info(f"  Outputs → {outdir.resolve()}")
    log.info("=" * 70)


if __name__ == "__main__":
    main()