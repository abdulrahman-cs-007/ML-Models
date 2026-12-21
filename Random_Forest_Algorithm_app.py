"""Mobile Price Range Prediction with Random Forest.

Self-contained Streamlit file: run with `streamlit run app.py`.
Optional CSV upload lives in the sidebar; demo data is generated if none is uploaded.
Expected columns: Battery_Power, RAM, Internal_Memory, Screen_Height, Screen_Width,
Camera, Processor_Speed, 4G, 5G, Price_Range (0=Low, 1=Medium, 2=High, 3=Very High).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix,
)
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Mobile Price Range", page_icon="📱", layout="wide")

FEATURES = ["Battery_Power", "RAM", "Internal_Memory", "Screen_Height",
            "Screen_Width", "Camera", "Processor_Speed", "4G", "5G"]
TARGET = "Price_Range"
LABELS = {0: "Low", 1: "Medium", 2: "High", 3: "Very High"}


# ============================ helpers ============================
@st.cache_data
def make_demo_data(n: int = 100, seed: int = 42) -> pd.DataFrame:
    """Synthetic phones whose price range depends mostly on RAM, camera and CPU speed."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "Battery_Power": rng.integers(2500, 7000, n),
        "RAM": rng.choice([2048, 4096, 6144, 8192, 12288, 16384], n),
        "Internal_Memory": rng.choice([32, 64, 128, 256, 512], n),
        "Screen_Height": rng.integers(145, 181, n),
        "Screen_Width": rng.integers(65, 86, n),
        "Camera": rng.choice([8, 12, 16, 22, 32, 48, 50, 64, 108], n),
        "Processor_Speed": rng.choice(np.round(np.arange(1.2, 3.6, 0.1), 1), n),
        "4G": rng.integers(0, 2, n),
        "5G": rng.integers(0, 2, n),
    })
    score = (
        0.5 * (df["RAM"] / df["RAM"].max())
        + 0.3 * (df["Camera"] / df["Camera"].max())
        + 0.2 * (df["Processor_Speed"] / df["Processor_Speed"].max())
        + rng.normal(0, 0.08, n)
    )
    df[TARGET] = pd.qcut(score, 4, labels=[0, 1, 2, 3]).astype(int)
    return df


def load_data() -> pd.DataFrame:
    """Sidebar CSV uploader + demo fallback. Returns a DataFrame with the required columns."""
    uploaded = st.sidebar.file_uploader(
        "Optional: upload mobile price CSV", type="csv", key="upload_mobile"
    )
    df = pd.read_csv(uploaded) if uploaded else make_demo_data()
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        st.error(f"CSV is missing the columns: {', '.join(missing)}")
        st.stop()
    return df


def sidebar_inputs(df: pd.DataFrame) -> pd.DataFrame:
    """The nine specifications of the phone to predict."""
    st.sidebar.markdown("### 📥 New phone")
    vals = {}
    for col in FEATURES:
        if col in ("4G", "5G"):
            vals[col] = int(st.sidebar.selectbox(col, [0, 1], index=1, key=f"in_{col}"))
        elif col == "Processor_Speed":
            vals[col] = st.sidebar.number_input(
                "Processor Speed (GHz)", min_value=0.0, max_value=10.0,
                value=float(round(df[col].median(), 1)), step=0.1, key=f"in_{col}")
        else:
            vals[col] = st.sidebar.number_input(
                col.replace("_", " "), min_value=0,
                max_value=int(max(df[col].max() * 3, 1)),
                value=int(df[col].median()), step=1, key=f"in_{col}")
    return pd.DataFrame([vals])[FEATURES]


# ============================== page ==============================
st.title("📱 Mobile price range prediction with Random Forest")
st.caption("A Random Forest learns from phone specifications to predict whether a phone is "
           "Low, Medium, High or Very High priced.")

df = load_data()

st.sidebar.header("⚙️ Settings")
n_estimators = st.sidebar.slider("Number of trees", 10, 500, 100, 10)
max_depth = st.sidebar.slider("Max depth (0 = unlimited)", 0, 20, 0)
test_size = st.sidebar.slider("Test split", 0.1, 0.5, 0.2, 0.05)
average = st.sidebar.selectbox("Metric averaging", ["weighted", "macro", "micro"])
new_phone = sidebar_inputs(df)

# ----------------------------------------------- 1) dataset
st.subheader("1) Explore the dataset")
c1, c2 = st.columns([3, 2])
with c1:
    st.dataframe(df.head())
    st.caption(f"{df.shape[0]} rows × {df.shape[1]} columns")
with c2:
    st.dataframe(df.dtypes.astype(str).rename("dtype"))

st.subheader("2) Basic analysis and data quality")
c1, c2 = st.columns([3, 2])
with c1:
    st.dataframe(df.describe().T)
with c2:
    dist = df[TARGET].map(LABELS).value_counts().reindex(list(LABELS.values())).fillna(0)
    st.bar_chart(dist.rename("phones"))
    st.caption("Distribution of the target (Price_Range).")

n_missing = int(df.isnull().sum().sum())
n_dups = int(df.duplicated().sum())
if n_missing or n_dups:
    st.warning(f"Found {n_missing} missing values and {n_dups} duplicate rows. "
               "Duplicates were dropped and rows with missing values were removed.")
else:
    st.info("No missing values and no duplicate rows.")
df = df.drop_duplicates().dropna().reset_index(drop=True)

# ----------------------------------------------- 3) correlations
st.subheader("3) Features vs. price range")
corr = df[FEATURES + [TARGET]].corr()
fig, ax = plt.subplots(figsize=(9, 5.5))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
st.pyplot(fig)
top = corr[TARGET].drop(TARGET).abs().sort_values(ascending=False)
st.caption(f"Strongest correlation with Price_Range: **{top.index[0]}** ({corr.loc[top.index[0], TARGET]:.2f}).")

# ----------------------------------------------- 4) train
X = df[FEATURES]
y = df[TARGET].astype(int)
strat = y if y.value_counts().min() >= 2 else None
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size, random_state=42, stratify=strat
)
model = RandomForestClassifier(
    n_estimators=n_estimators, max_depth=None if max_depth == 0 else max_depth, random_state=42
).fit(X_train, y_train)
train_pred = model.predict(X_train)
test_pred = model.predict(X_test)

# ----------------------------------------------- 5) metrics
st.subheader("4) Model performance")


def metrics(y_true, y_pred):
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        f"Precision ({average})": precision_score(y_true, y_pred, average=average, zero_division=0),
        f"Recall ({average})": recall_score(y_true, y_pred, average=average, zero_division=0),
        f"F1-score ({average})": f1_score(y_true, y_pred, average=average, zero_division=0),
    }


res = pd.DataFrame({"Train": metrics(y_train, train_pred), "Test": metrics(y_test, test_pred)})
st.dataframe(res.style.format("{:.1%}"))
gap = accuracy_score(y_train, train_pred) - accuracy_score(y_test, test_pred)
if gap > 0.15:
    st.warning(f"Train accuracy is {gap:.0%} higher than test accuracy: the forest is memorising the "
               "training data (overfitting). Judge the model by the **Test** column.")

# ----------------------------------------------- 6) confusion matrix + importance
left, right = st.columns(2)
with left:
    st.subheader("5) Confusion matrix (test set)")
    present = sorted(LABELS)
    cm = confusion_matrix(y_test, test_pred, labels=present)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=[LABELS[i] for i in present], yticklabels=[LABELS[i] for i in present])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    st.pyplot(fig)
with right:
    st.subheader("6) Feature importance")
    imp = pd.Series(model.feature_importances_, index=FEATURES).sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.barplot(x=imp.values, y=imp.index, ax=ax)
    ax.set_xlabel("Importance")
    st.pyplot(fig)
    st.caption(f"Most important specification: **{imp.index[0]}**.")

# ----------------------------------------------- 7) prediction
st.subheader("7) Predict the price range of a new phone")
pred = int(model.predict(new_phone)[0])
proba = pd.Series(model.predict_proba(new_phone)[0],
                  index=[LABELS[int(c)] for c in model.classes_], name="probability")
st.success(f"**Predicted class: {pred} → {LABELS[pred]}**  ({proba.max():.1%} probability)")
c1, c2 = st.columns([2, 3])
with c1:
    st.dataframe(new_phone.T.rename(columns={0: "value"}))
with c2:
    st.bar_chart(proba)

out_of_range = [c for c in FEATURES
                if not (df[c].min() <= new_phone.at[0, c] <= df[c].max())]
if out_of_range:
    st.warning("These inputs are outside the range seen in training data, so the prediction is "
               f"unreliable: {', '.join(out_of_range)}.")
