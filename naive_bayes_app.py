"""Page 3: Naive Bayes, the bell curves and the Bayes calculation.

Self-contained Streamlit file: run with `streamlit run naive_bayes_app.py`.
Optional CSV upload lives in the sidebar; demo data is generated if none is uploaded.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Naive Bayes", page_icon="🔔", layout="wide")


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


# ============================== page ==============================st.title("🔔 Naive Bayes: bell curves and Bayes' rule")
st.caption("Gaussian Naive Bayes learns one bell curve per class and per feature, then multiplies the evidence together.")

df = load_data("nb")
X, y = classification_data(df)

st.sidebar.header("⚙️ Settings")
vs = st.sidebar.select_slider("Variance smoothing", options=[1e-9, 1e-7, 1e-5, 1e-3, 1e-1], value=1e-9,
                              format_func=lambda v: f"{v:g}")
test_size = st.sidebar.slider("Test split", 0.1, 0.5, 0.2, 0.05)
weight, size = sidebar_inputs(df)

X_train, X_test, y_train, y_test, scaler = split_scale(X, y, test_size, stratify=True)
model = GaussianNB(var_smoothing=vs).fit(scaler.transform(X_train), y_train)
classes = list(model.classes_)
colors = class_colors(classes)

# bell-curve parameters in original units
mu = model.theta_ * scaler.scale_ + scaler.mean_
sd = np.sqrt(model.var_) * scaler.scale_
prior = model.class_prior_


def log_norm(x, m, s):
    return -0.5 * np.log(2 * np.pi * s ** 2) - (x - m) ** 2 / (2 * s ** 2)


lw = log_norm(weight, mu[:, 0], sd[:, 0])
ls = log_norm(size, mu[:, 1], sd[:, 1])
logjoint = np.log(prior) + lw + ls
post = np.exp(logjoint - logjoint.max())
post /= post.sum()
pred = classes[int(np.argmax(post))]
acc = accuracy_score(y_test, model.predict(scaler.transform(X_test)))
matches = np.allclose(post, model.predict_proba(scaler.transform([[weight, size]]))[0], atol=1e-6)

st.success(f"**Prediction: {pred}** ({post.max():.1%} probability)   |   test accuracy: {acc:.1%}")

# ----------------------------------------------- 1) bell curves
st.subheader("1) One bell curve per class and feature")
ws, log_w = weight_axis(X, 800)
ss = size_axis(X, 400)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.2))
for i, c in enumerate(classes):
    cw = np.exp(-((ws - mu[i, 0]) ** 2) / (2 * sd[i, 0] ** 2))
    cs = np.exp(-((ss - mu[i, 1]) ** 2) / (2 * sd[i, 1] ** 2))
    a1.plot(ws, cw, color=colors[c], label=c)
    a1.fill_between(ws, cw, color=colors[c], alpha=0.15)
    a2.plot(ss, cs, color=colors[c], label=c)
    a2.fill_between(ss, cs, color=colors[c], alpha=0.15)
    a1.scatter([weight], [np.exp(-((weight - mu[i, 0]) ** 2) / (2 * sd[i, 0] ** 2))],
               color=colors[c], edgecolors="black", zorder=5)
    a2.scatter([size], [np.exp(-((size - mu[i, 1]) ** 2) / (2 * sd[i, 1] ** 2))],
               color=colors[c], edgecolors="black", zorder=5)
a1.axvline(weight, color="red", ls="--", label="Your input")
a2.axvline(size, color="red", ls="--")
if log_w:
    a1.set_xscale("log")
a1.set_xlabel("Weight (g)")
a2.set_xlabel("Size (cm)")
for a in (a1, a2):
    a.set_ylabel("Relative likelihood (peak = 1)")
    a.set_ylim(0, 1.08)
    a.grid(alpha=0.3)
a1.legend(fontsize=8, ncol=2)
st.pyplot(fig)
st.caption("Each class is summarized by a mean and spread per feature. Curves are rescaled to peak at 1 so narrow and "
           "wide classes can be compared. The dots show how well your input fits each class.")

# ----------------------------------------- 2) Bayes calculation
left, right = st.columns([3, 2])
with left:
    st.subheader("2) The Bayes calculation for your input")
    st.latex(r"P(\text{class}\mid w,s)\;\propto\;P(\text{class})\times P(w\mid\text{class})\times P(s\mid\text{class})")
    tbl = pd.DataFrame({
        "prior": [f"{v:.3f}" for v in prior],
        "P(weight | class)": [f"{np.exp(v):.3e}" for v in lw],
        "P(size | class)": [f"{np.exp(v):.3e}" for v in ls],
        "prior × likelihoods": [f"{np.exp(v):.3e}" for v in logjoint],
        "posterior": [f"{v:.1%}" for v in post],
    }, index=classes)
    st.dataframe(tbl)
    st.caption("“Naive” = weight and size are treated as independent, so their likelihoods are simply multiplied. "
               "The posterior is each product divided by the sum over all classes."
               + (" ✓ Matches scikit-learn's predict_proba." if matches else ""))
with right:
    st.subheader("3) Posterior probability")
    st.bar_chart(pd.Series(post, index=classes, name="posterior"))

# ------------------------------------- 3) learned parameters
st.subheader("4) What the model learned")
st.dataframe(pd.DataFrame({
    "prior": prior.round(3),
    "weight mean": mu[:, 0].round(2), "weight std": sd[:, 0].round(2),
    "size mean": mu[:, 1].round(2), "size std": sd[:, 1].round(2),
}, index=classes))
