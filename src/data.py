"""NSL-KDD loading and preprocessing (decision D3).

Everything that learns from data (one-hot categories, scaler, PCA) is fit on the
training subsample only, then applied unchanged to the test sets.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

FEATURES = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes", "land",
    "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in", "num_compromised",
    "root_shell", "su_attempted", "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds", "is_host_login", "is_guest_login", "count",
    "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
    "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
]
COLUMNS = FEATURES + ["label", "difficulty"]
CATEGORICAL = ["protocol_type", "service", "flag"]
DROP = ["num_outbound_cmds"]  # constant in KDDTrain+
# Count-like columns with very long tails get log1p (rates in [0, 1] are left alone).
LOG_COLS = [
    "duration", "src_bytes", "dst_bytes", "wrong_fragment", "urgent", "hot",
    "num_failed_logins", "num_compromised", "num_root", "num_file_creations",
    "num_shells", "num_access_files", "count", "srv_count", "dst_host_count",
    "dst_host_srv_count",
]
NUMERIC = [c for c in FEATURES if c not in CATEGORICAL + DROP]


def load(name: str) -> pd.DataFrame:
    """Load one NSL-KDD file ('KDDTrain+', 'KDDTest+', 'KDDTest-21')."""
    path = DATA_DIR / f"{name}.txt"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing. Run: bash scripts/get_data.sh")
    df = pd.read_csv(path, header=None, names=COLUMNS)
    df["y"] = (df["label"] != "normal").astype(int)  # 1 = attack
    return df


def tag_unseen(test: pd.DataFrame, train: pd.DataFrame) -> pd.Series:
    """True for test rows whose attack type never appears in the training file."""
    known = set(train["label"])
    return (test["y"] == 1) & ~test["label"].isin(known)


def balanced_subsample(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """n rows, half normal and half attack, drawn with a fixed seed."""
    rng = np.random.default_rng(seed)
    parts = [df.iloc[rng.choice(np.flatnonzero(df["y"].values == k), n // 2, replace=False)]
             for k in (0, 1)]
    return pd.concat(parts).sample(frac=1, random_state=seed)


def make_preprocessor(n_components: int) -> Pipeline:
    """One-hot + log1p + standardize, then PCA to n_components, then standardize again."""
    log_then_scale = Pipeline([
        ("log", FunctionTransformer(np.log1p)),
        ("scale", StandardScaler()),
    ])
    columns = ColumnTransformer([
        ("log", log_then_scale, LOG_COLS),
        ("num", StandardScaler(), [c for c in NUMERIC if c not in LOG_COLS]),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ])
    return Pipeline([
        ("columns", columns),
        ("pca", PCA(n_components=n_components, random_state=0)),
        ("unit", StandardScaler()),  # each component has mean 0, std 1 on the training subsample
    ])
