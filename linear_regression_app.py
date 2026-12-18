"""Page 4: Linear Regression, the fitted plane and residuals.

Self-contained Streamlit file: run with `streamlit run linear_regression_app.py`.
Optional CSV upload lives in the sidebar; demo data is generated if none is uploaded.
"""

import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers the 3D projection)
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Linear Regression", page_icon="📐", layout="wide")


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


# ============================== page ==============================st.title("📐 Linear Regression: the fitted plane and its errors")
st.caption("Linear regression fits a flat plane through the data: target = intercept + a × weight + b × size.")

df = load_data("linreg")
targets = numeric_targets(df)
if not targets:
    st.error("This page needs a numeric target column (such as 'price'). Use the demo data or add one to your CSV.")
    st.stop()

st.sidebar.header("⚙️ Settings")
target_col = st.sidebar.selectbox("Target to predict", targets) if len(targets) > 1 else targets[0]
if len(targets) == 1:
    st.sidebar.caption(f"Target: **{target_col}**")
test_size = st.sidebar.slider("Test split", 0.1, 0.5, 0.2, 0.05)
weight, size = sidebar_inputs(df)

X, y = regression_data(df, target_col)
X_train, X_test, y_train, y_test, _ = split_scale(X, y, test_size)
model = LinearRegression().fit(X_train, y_train)  # raw units, so coefficients are directly readable
b0, (bw, bs) = float(model.intercept_), model.coef_
y_pred = model.predict(X_test)
pred = float(model.predict(np.array([[weight, size]]))[0])
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))

st.success(f"**Predicted {target_col}: {pred:,.2f}**")
c1, c2, c3 = st.columns(3)
c1.metric("R² (test)", f"{r2:.3f}")
c2.metric("MAE (test)", f"{mae:.2f}")
c3.metric("RMSE (test)", f"{rmse:.2f}")
st.code(f"{target_col} = {b0:.3f} + {bw:.5f} × weight + {bs:.4f} × size")

left, right = st.columns([3, 2])

# ------------------------------------------------ 1) 3D plane
with left:
    st.subheader("1) The fitted plane")
    gw = np.linspace(X[:, 0].min(), X[:, 0].max(), 25)
    gs = np.linspace(X[:, 1].min(), X[:, 1].max(), 25)
    GW, GS = np.meshgrid(gw, gs)
    Z = model.predict(np.c_[GW.ravel(), GS.ravel()]).reshape(GW.shape)
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(GW, GS, Z, alpha=0.3, color="tab:blue", linewidth=0)
    ax.scatter(X_train[:, 0], X_train[:, 1], y_train, s=10, color="tab:blue", alpha=0.7, label="train")
    ax.scatter(X_test[:, 0], X_test[:, 1], y_test, s=14, color="tab:orange", label="test")
    ax.scatter([weight], [size], [pred], s=250, marker="*", color="red", edgecolors="black", label="Your input")
    ax.set_xlabel("Weight (g)")
    ax.set_ylabel("Size (cm)")
    ax.set_zlabel(target_col)
    ax.legend(fontsize=8)
    st.pyplot(fig)
    st.caption("Points are real data; the translucent sheet is the model's prediction for every weight and size. "
               "The red star sits on the sheet at your input.")

# --------------------------------------------------- 2) residuals
res = y_test - y_pred
with right:
    st.subheader("2) Residuals (errors)")
    fig2, ax2 = plt.subplots(figsize=(5.5, 3.8))
    ax2.scatter(y_pred, res, alpha=0.7)
    ax2.axhline(0, color="red", ls="--")
    ax2.set_xlabel(f"Predicted {target_col}")
    ax2.set_ylabel("Actual − predicted")
    ax2.grid(alpha=0.3)
    st.pyplot(fig2)
    st.caption("Points should scatter randomly around the red line. A curve or funnel means a straight plane is not enough.")

    fig3, ax3 = plt.subplots(figsize=(5.5, 3))
    ax3.hist(res, bins=20, color="steelblue", edgecolor="white")
    ax3.axvline(0, color="red", ls="--")
    ax3.set_xlabel("Residual")
    ax3.set_ylabel("Count")
    st.pyplot(fig3)
    st.caption("Errors should be centered on zero and roughly bell-shaped.")
