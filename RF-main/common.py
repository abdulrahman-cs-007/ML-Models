"""Shared helpers for the Random Forest app."""

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt


@st.cache_data
def make_demo_data(n_per_class: int = 100, seed: int = 42) -> pd.DataFrame:
    """Synthetic fruit data: weight (g), size (cm) -> label and price."""
    rng = np.random.default_rng(seed)
    classes = {
        "Cherry": (10, 2, 2.5, 0.4),
        "Apple": (150, 20, 7.5, 0.8),
        "Orange": (200, 25, 8.5, 0.7),
        "Banana": (120, 15, 18.0, 2.0),
        "Watermelon": (3000, 400, 25.0, 3.0),
    }
    rows = []
    for label, (w_mu, w_sd, s_mu, s_sd) in classes.items():
        w = rng.normal(w_mu, w_sd, n_per_class).clip(min=1)
        s = rng.normal(s_mu, s_sd, n_per_class).clip(min=0.5)
        price = (0.05 * w + 2.0 * s + rng.normal(0, 3, n_per_class)).clip(min=0.5)
        rows.append(pd.DataFrame(
            {"weight": w.round(1), "size": s.round(1), "label": label, "price": price.round(2)}
        ))
    return pd.concat(rows, ignore_index=True)


def load_data(key: str) -> pd.DataFrame:
    """Sidebar CSV uploader + demo fallback. Returns a cleaned DataFrame."""
    uploaded = st.sidebar.file_uploader(
        "Optional: upload CSV (weight, size + label / numeric target)", type="csv", key=f"upload_{key}"
    )
    df = pd.read_csv(uploaded) if uploaded else make_demo_data()
    if not {"weight", "size"}.issubset(df.columns):
        st.error("CSV must contain the columns: weight, size")
        st.stop()
    df = df.copy()
    df["weight"] = pd.to_numeric(df["weight"], errors="coerce")
    df["size"] = pd.to_numeric(df["size"], errors="coerce")
    return df.dropna(subset=["weight", "size"]).reset_index(drop=True)


def numeric_targets(df: pd.DataFrame) -> list:
    return [
        c for c in df.columns
        if c not in ("weight", "size", "label") and pd.api.types.is_numeric_dtype(df[c])
    ]


def sidebar_inputs(df: pd.DataFrame):
    """The two inputs collected from the user: weight and size."""
    st.sidebar.markdown("### 📥 Input")
    weight = st.sidebar.number_input(
        "Weight (g)", min_value=0.0, max_value=float(max(10000.0, df["weight"].max() * 2)),
        value=float(df["weight"].median()), step=1.0,
    )
    size = st.sidebar.number_input(
        "Size (cm)", min_value=0.0, max_value=float(max(100.0, df["size"].max() * 2)),
        value=float(df["size"].median()), step=0.1,
    )
    return weight, size


def classification_data(df: pd.DataFrame):
    if "label" not in df.columns:
        st.error("This page needs a 'label' column (classification). Use the demo data or add a label column.")
        st.stop()
    d = df.dropna(subset=["label"])
    X = np.array(d[["weight", "size"]].astype(float).values.tolist(), dtype=float)
    y = np.array([str(v) for v in d["label"].tolist()], dtype=object)
    if len(np.unique(y)) < 2:
        st.error("Need at least 2 different labels.")
        st.stop()
    return X, y


def regression_data(df: pd.DataFrame, target_col: str):
    d = df.dropna(subset=[target_col])
    X = np.array(d[["weight", "size"]].astype(float).values.tolist(), dtype=float)
    y = np.array(d[target_col].astype(float).values.tolist(), dtype=float)
    return X, y


def split_scale(X, y, test_size, stratify=False):
    strat = None
    if stratify:
        _, counts = np.unique(y, return_counts=True)
        if counts.min() >= 2:
            strat = y
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=strat
    )
    scaler = StandardScaler().fit(X_train)
    return X_train, X_test, y_train, y_test, scaler


def class_colors(classes):
    cmap = plt.get_cmap("tab10")
    return {c: cmap(i % 10) for i, c in enumerate(classes)}


def weight_axis(X, n=300):
    """Weight values for curves (log-spaced when all weights are positive)."""
    wmin, wmax = X[:, 0].min(), X[:, 0].max()
    if wmin > 0:
        return np.geomspace(wmin * 0.8, wmax * 1.2, n), True
    span = wmax - wmin
    return np.linspace(wmin - 0.05 * span, wmax + 0.05 * span, n), False


def size_axis(X, n=300):
    smin, smax = X[:, 1].min(), X[:, 1].max()
    pad = 0.05 * (smax - smin + 1e-9)
    return np.linspace(smin - pad, smax + pad, n)


def make_grid(X, n=150):
    xs, log_x = weight_axis(X, n)
    ys = size_axis(X, n)
    gx, gy = np.meshgrid(xs, ys)
    return gx, gy, np.c_[gx.ravel(), gy.ravel()], log_x
