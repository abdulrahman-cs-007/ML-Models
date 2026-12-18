"""Page 2: Logistic Regression, probability landscape.

Self-contained Streamlit file: run with `streamlit run logistic_regression_app.py`.
Optional CSV upload lives in the sidebar; demo data is generated if none is uploaded.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Logistic Regression", page_icon="📈", layout="wide")


# ============================ helpers ============================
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


# ============================== page ==============================st.title("📈 Logistic Regression: the probability landscape")
st.caption("Logistic regression turns a weighted sum of weight and size into a probability for each class.")

df = load_data("logreg")
X, y = classification_data(df)

st.sidebar.header("⚙️ Settings")
C = st.sidebar.select_slider("C (inverse regularization strength)", options=[0.01, 0.1, 1.0, 10.0, 100.0], value=1.0)
test_size = st.sidebar.slider("Test split", 0.1, 0.5, 0.2, 0.05)
weight, size = sidebar_inputs(df)

X_train, X_test, y_train, y_test, scaler = split_scale(X, y, test_size, stratify=True)
model = LogisticRegression(C=C, max_iter=1000).fit(scaler.transform(X_train), y_train)
classes = list(model.classes_)
colors = class_colors(classes)

sel = st.sidebar.selectbox("Class to inspect", classes)
ci = classes.index(sel)

q = scaler.transform(np.array([[weight, size]]))
proba = model.predict_proba(q)[0]
pred = model.predict(q)[0]
acc = accuracy_score(y_test, model.predict(scaler.transform(X_test)))
st.success(f"**Prediction: {pred}** ({proba.max():.1%} probability)   |   test accuracy: {acc:.1%}")

left, right = st.columns([3, 2])

# ------------------------- 1) probability heatmap for one class
with left:
    st.subheader(f"1) Probability of “{sel}” everywhere")
    gx, gy, grid, log_x = make_grid(X)
    P = model.predict_proba(scaler.transform(grid))[:, ci].reshape(gx.shape)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    mesh = ax.pcolormesh(gx, gy, P, shading="auto", cmap="RdYlBu_r", vmin=0, vmax=1)
    ax.contour(gx, gy, P, levels=[0.5], colors="black", linewidths=1.5)
    other = y_train != sel
    ax.scatter(X_train[other, 0], X_train[other, 1], s=12, color="gray", alpha=0.6, label="other classes")
    ax.scatter(X_train[~other, 0], X_train[~other, 1], s=20, color="white", edgecolors="black",
               linewidths=0.6, label=sel)
    ax.scatter(weight, size, marker="*", s=380, c="red", edgecolors="black", zorder=5, label="Your input")
    if log_x:
        ax.set_xscale("log")
    ax.set_xlabel("Weight (g)")
    ax.set_ylabel("Size (cm)")
    ax.legend(fontsize=8, loc="upper left")
    fig.colorbar(mesh, ax=ax, label=f"P({sel})")
    st.pyplot(fig)
    st.caption("The black line is where the probability is 50%. Logistic regression boundaries are always smooth curves/lines.")

# ----------------------------------------------- 2) coefficients
with right:
    st.subheader("2) What the model learned")
    coef = model.coef_
    rows = classes if coef.shape[0] > 1 else [classes[1]]
    fig2, ax2 = plt.subplots(figsize=(5.5, 4))
    xs = np.arange(len(rows))
    ax2.bar(xs - 0.2, coef[:, 0], 0.4, label="weight")
    ax2.bar(xs + 0.2, coef[:, 1], 0.4, label="size")
    ax2.axhline(0, color="black", lw=0.8)
    ax2.set_xticks(xs)
    ax2.set_xticklabels(rows, rotation=30)
    ax2.set_ylabel("Coefficient (standardized)")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3, axis="y")
    st.pyplot(fig2)
    st.caption("Positive bar: a higher value of that feature pushes toward the class. Negative: pushes away.")
    st.write("Probabilities for your input")
    st.bar_chart(pd.Series(proba, index=classes, name="probability"))

# ------------------------------------ 3) S-curves along each feature
st.subheader("3) Probability curves along each feature")
ws, log_w = weight_axis(X)
ss = size_axis(X)
pw = model.predict_proba(scaler.transform(np.c_[ws, np.full_like(ws, size)]))
ps = model.predict_proba(scaler.transform(np.c_[np.full_like(ss, weight), ss]))
fig3, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
for i, c in enumerate(classes):
    a1.plot(ws, pw[:, i], color=colors[c], label=c)
    a1.scatter([weight], [proba[i]], color=colors[c], edgecolors="black", zorder=5)
    a2.plot(ss, ps[:, i], color=colors[c], label=c)
    a2.scatter([size], [proba[i]], color=colors[c], edgecolors="black", zorder=5)
a1.axvline(weight, color="red", ls="--")
a2.axvline(size, color="red", ls="--")
if log_w:
    a1.set_xscale("log")
a1.set_xlabel(f"Weight (g), size fixed at {size:g}")
a2.set_xlabel(f"Size (cm), weight fixed at {weight:g}")
for a in (a1, a2):
    a.set_ylabel("Probability")
    a.set_ylim(-0.02, 1.02)
    a.grid(alpha=0.3)
a1.legend(fontsize=8, ncol=2)
st.pyplot(fig3)
st.caption("Each curve is the probability of one class as you slide one feature while the other stays at your input. "
           "The dots are your input's current probabilities.")
