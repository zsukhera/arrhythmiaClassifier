# %% [markdown]
# ## features.py: per-beat feature vector (RR + morphology + PCA) for the plain KAN
#
# paper10: Simple KAN (pure Kolmogorov-Arnold network on beat features). No inter-patient
#   KAN paper exists; method from Z. Liu et al., "KAN: Kolmogorov-Arnold Networks,"
#   ICLR 2025, arXiv:2404.19756.
# Features follow the verified inter-patient papers: RR ratios (Farag 2023 /
# shared recipe) and morphology (de Chazal 2004; paper2's fiducial detector).
#
#   f_rr    6  RR ratios (shared preprocessing)
#   f_morph 20 morphology features from paper2's fiducial points (P1 P P2 Q1 Q R
#              S S2 T1 T T2).  paper2 implements a 57-feature set (Yakut & Dogru
#              Bolat Table 2), not a 20-feature one, so this 20-feature subset is
#              RE-IMPLEMENTED here on top of paper2's (copied) detector
#              (ASSUMPTION).  Amplitudes are in units of the beat's own std
#              (the beats are already z-scored per beat), durations in ms.
#   f_pca   16 PCA coefficients of the z-scored 256-sample beat (PCA fitted on
#              DS1-train beats ONLY)
#   total 42 -> standardise with DS1-TRAIN mean/std -> clip to [-3, 3] -> / 3,
#   so every input lies in [-1, 1]: B-spline bases are zero outside the grid,
#   and an out-of-range input would fall back to the SiLU base branch only.
#   K4 "raw": the beat downsampled to 64 samples + 6 RR (70 inputs).

# %%
import numpy as np

try:
    from .fiducials import detect
    from .preprocess import resample_rows
except ImportError:
    from fiducials import detect
    from preprocess import resample_rows

MORPH_NAMES = ["QRS width", "R amp", "Q amp", "S amp", "P amp", "T amp", "QRS area", "QRS energy",
               "P strength", "PR interval", "QT interval", "ST interval", "ST level", "R/S ratio", "T/R ratio",
               "P width", "T width", "QR slope", "RS slope", "R-T time"]
FID_CFG = {"r_refine_samples": 10, "p_window_ms": [-245, -80], "q_window_ms": [-80, 0], "s_window_ms": [0, 80],
           "t_window_ms": [100, 350], "wave_amplitude_frac": 0.2, "qrs_slope_frac": 0.1, "qrs_edge_ms": 40,
           "iso_level": "median"}                  # paper2 values; P window trimmed to the 90-sample pre-R part


def morph_features(beats: np.ndarray, fs: float = 360.0, r_index: int = 90) -> np.ndarray:
    """(n, 256) z-scored beats (R at index 90) -> (n, 20) float32."""
    pts = detect(beats.astype(np.float64), fs, r_index, FID_CFG)
    n = len(beats)
    rows = np.arange(n)
    iso = pts["iso"]
    ms = lambda a, b: (pts[b] - pts[a]) * 1000.0 / fs
    amp = lambda k: beats[rows, pts[k]] - iso
    q1, s2 = pts["Q1"], pts["S2"]
    idx = np.arange(beats.shape[1])[None, :]
    qrs = (idx >= q1[:, None]) & (idx <= s2[:, None])
    width = np.maximum(qrs.sum(1), 1)
    dev = beats - iso[:, None]
    st = (idx > s2[:, None]) & (idx < pts["T1"][:, None])
    R, S, T = amp("R"), amp("S"), amp("T")
    f = np.column_stack([
        ms("Q1", "S2"), R, amp("Q"), S, amp("P"), T,
        (np.abs(dev) * qrs).sum(1) / fs, (dev ** 2 * qrs).sum(1) / width,
        np.abs(amp("P")) / (np.abs(R) + 1e-6), ms("P1", "Q1"), ms("Q1", "T2"), ms("S2", "T1"),
        (dev * st).sum(1) / np.maximum(st.sum(1), 1), R / (np.abs(S) + 1e-6), T / (np.abs(R) + 1e-6),
        ms("P1", "P2"), ms("T1", "T2"),
        (R - amp("Q")) / np.maximum(ms("Q", "R"), 1.0), (R - S) / np.maximum(ms("R", "S"), 1.0), ms("R", "T"),
    ])
    return np.nan_to_num(f, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def raw_features(beats: np.ndarray, n_out: int = 64) -> np.ndarray:
    return resample_rows(beats.astype(np.float64), n_out).astype(np.float32)


class FeatureScaler:
    """PCA + standardisation + clip/scale, FITTED ON DS1-TRAIN ONLY."""

    def __init__(self, groups, n_pca: int = 16, clip: float = 3.0, seed: int = 0):
        self.groups, self.n_pca, self.clip, self.seed = list(groups), n_pca, clip, seed
        self.pca = self.mu = self.sd = None

    def _raw(self, arrays) -> np.ndarray:
        cols = []
        if "rr" in self.groups:
            cols.append(arrays["rr"])
        if "morph" in self.groups:
            cols.append(arrays["morph"])
        if "pca" in self.groups:
            cols.append(self.pca.transform(arrays["beats"]).astype(np.float32))
        if "raw" in self.groups:
            cols.append(arrays["raw64"])
        return np.concatenate(cols, 1).astype(np.float32)

    def fit(self, train_arrays) -> "FeatureScaler":
        if "pca" in self.groups:
            from sklearn.decomposition import PCA
            self.pca = PCA(self.n_pca, random_state=self.seed).fit(train_arrays["beats"])
        X = self._raw(train_arrays)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-8
        return self

    def transform(self, arrays) -> np.ndarray:
        X = (self._raw(arrays) - self.mu) / self.sd
        return (np.clip(X, -self.clip, self.clip) / self.clip).astype(np.float32)


GROUPS = {"rr": ["rr"], "rr_morph": ["rr", "morph"], "rr_pca": ["rr", "pca"], "all": ["rr", "morph", "pca"],
          "raw": ["raw", "rr"]}
