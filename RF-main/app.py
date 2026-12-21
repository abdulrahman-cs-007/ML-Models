"""Page: Random Forest, the crowd-of-trees view."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score

import common as cm

st.set_page_config(page_title="Random Forest", page_icon="🌲", layout="wide")
st.title("🌲 Random Forest: the crowd-of-trees view")
st.caption("A random forest trains many decision trees on random samples of the data and lets them vote "
           "(classification) or average (regression). The crowd is steadier than any single tree.")

df = cm.load_data("rf")
has_label = "label" in df.columns
targets = cm.numeric_targets(df)
modes = (["Classification"] if has_label else []) + (["Regression"] if targets else [])
if not modes:
    st.error("CSV needs a 'label' column or a numeric target column such as 'price'.")
    st.stop()

st.sidebar.header("⚙️ Settings")
mode = st.sidebar.radio("Task", modes, horizontal=True) if len(modes) > 1 else modes[0]
is_clf = mode == "Classification"
target_col = "label"
if not is_clf:
    target_col = st.sidebar.selectbox("Target to predict", targets) if len(targets) > 1 else targets[0]
n_trees = st.sidebar.slider("Number of trees", 1, 300, 100)
max_depth = st.sidebar.slider("Max depth per tree", 1, 20, 6)
min_leaf = st.sidebar.slider("Min samples per leaf", 1, 30, 1)
max_features = st.sidebar.selectbox("Features tried per split", [1, 2], index=1)
bootstrap = st.sidebar.checkbox("Bootstrap sampling", value=True)
test_size = st.sidebar.slider("Test split", 0.1, 0.5, 0.2, 0.05)
weight, size = cm.sidebar_inputs(df)

if is_clf:
    X, y = cm.classification_data(df)
else:
    X, y = cm.regression_data(df, target_col)
# Trees don't need scaling, so splits stay in the original units (g, cm).
X_train, X_test, y_train, y_test, _ = cm.split_scale(X, y, test_size, stratify=is_clf)
FEATURES = ["Weight", "Size"]


def make_model(n):
    Model = RandomForestClassifier if is_clf else RandomForestRegressor
    return Model(n_estimators=n, max_depth=max_depth, min_samples_leaf=min_leaf,
                 max_features=max_features, bootstrap=bootstrap,
                 oob_score=bootstrap and n >= 20, random_state=42, n_jobs=-1)


model = make_model(n_trees).fit(X_train, y_train)
q = np.array([[weight, size]])
pred = model.predict(q)[0]
has_oob = hasattr(model, "oob_score_")
oob_txt = f"   |   OOB score: {model.oob_score_:.1%}" if has_oob and is_clf else (
    f"   |   OOB R²: {model.oob_score_:.3f}" if has_oob else "")

# ------------------------------------------------------------ summary
if is_clf:
    acc = accuracy_score(y_test, model.predict(X_test))
    conf = model.predict_proba(q)[0].max()
    st.success(f"**Prediction: {pred}** ({conf:.1%} of the trees' probability)   |   test accuracy: {acc:.1%}"
               f"{oob_txt}   |   {n_trees} trees")
else:
    p_te = model.predict(X_test)
    rmse = float(np.sqrt(mean_squared_error(y_test, p_te)))
    st.success(f"**Predicted {target_col}: {pred:,.2f}**   |   test R²: {r2_score(y_test, p_te):.3f}"
               f"   |   test RMSE: {rmse:.2f}{oob_txt}   |   {n_trees} trees")

left, right = st.columns([3, 2])

# ------------------------------------------- 1) decision regions
with left:
    st.subheader("1) Decision regions")
    gx, gy, grid, log_x = cm.make_grid(X, 200)
    Z = model.predict(grid)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    if is_clf:
        classes = list(model.classes_)
        colors = cm.class_colors(classes)
        idx_map = {c: i for i, c in enumerate(classes)}
        Zi = np.vectorize(idx_map.get)(Z).reshape(gx.shape)
        ax.contourf(gx, gy, Zi, levels=np.arange(-0.5, len(classes), 1),
                    colors=[colors[c] for c in classes], alpha=0.25)
        for c in classes:
            m = y_train == c
            ax.scatter(X_train[m, 0], X_train[m, 1], s=14, color=colors[c], edgecolors="none", label=c)
    else:
        cs = ax.contourf(gx, gy, Z.reshape(gx.shape), levels=20, cmap="viridis", alpha=0.6)
        fig.colorbar(cs, ax=ax, label=target_col)
        ax.scatter(X_train[:, 0], X_train[:, 1], s=8, c="black", alpha=0.4)
    ax.scatter(weight, size, marker="*", s=380, c="red", edgecolors="black", zorder=5, label="Your input")
    if log_x:
        ax.set_xscale("log")
    ax.set_xlabel("Weight (g)")
    ax.set_ylabel("Size (cm)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")
    st.pyplot(fig)
    st.caption("Averaging many trees gives smoother, less jagged boundaries than a single decision tree.")

# ------------------------------------ 2) the votes for your input
with right:
    st.subheader("2) How the trees voted")
    if is_clf:
        # Each tree predicts an index into model.classes_
        votes = np.array([int(t.predict(q.astype(np.float32))[0]) for t in model.estimators_])
        counts = pd.Series(model.classes_[votes]).value_counts().reindex(model.classes_, fill_value=0)
        st.bar_chart(counts.rename("trees voting"))
        st.caption(f"{int(counts.max())} of {len(model.estimators_)} trees picked **{counts.idxmax()}**.")
    else:
        preds = np.array([t.predict(q.astype(np.float32))[0] for t in model.estimators_])
        fig_v, ax_v = plt.subplots(figsize=(6, 3.5))
        ax_v.hist(preds, bins=20, color="tab:green", alpha=0.7)
        ax_v.axvline(preds.mean(), color="red", ls="--", label=f"average = {preds.mean():,.2f}")
        ax_v.set_xlabel(f"Predicted {target_col}")
        ax_v.set_ylabel("Trees")
        ax_v.legend(fontsize=8)
        st.pyplot(fig_v)
        st.caption("Each tree gives its own estimate; the forest answers with the average.")

    st.subheader("3) Feature importance")
    imp = pd.Series(model.feature_importances_, index=FEATURES, name="importance")
    st.bar_chart(imp)
    st.caption("How much each feature reduced impurity, averaged over all trees (sums to 1).")

# ---------------------------------------------- 4) how many trees
st.subheader("4) How many trees?")
sizes = sorted({1, 2, 3, 5, 10, 20, 40, 60, 100, 150, 200, 300})
sizes = [s for s in sizes if s <= max(n_trees, 10) * 2 or s <= 100]
tr_s, te_s = [], []
for n in sizes:
    m = make_model(n).fit(X_train, y_train)
    if is_clf:
        tr_s.append(accuracy_score(y_train, m.predict(X_train)))
        te_s.append(accuracy_score(y_test, m.predict(X_test)))
    else:
        tr_s.append(float(np.sqrt(mean_squared_error(y_train, m.predict(X_train)))))
        te_s.append(float(np.sqrt(mean_squared_error(y_test, m.predict(X_test)))))
fig3, ax3 = plt.subplots(figsize=(9, 3.5))
ax3.plot(sizes, tr_s, marker="o", ms=3, label="train")
ax3.plot(sizes, te_s, marker="o", ms=3, label="test")
ax3.axvline(n_trees, color="red", ls="--", label=f"current = {n_trees} trees")
ax3.set_xlabel("Number of trees")
ax3.set_ylabel("Accuracy (higher is better)" if is_clf else "RMSE (lower is better)")
ax3.grid(alpha=0.3)
ax3.legend(fontsize=8)
st.pyplot(fig3)
st.caption("More trees steady the result, but after a point the test score stops improving. "
           "Extra trees cost time without adding much.")

# ---------------------------------------------- 5) one tree from the forest
with st.expander("5) Peek at one tree from the forest"):
    from sklearn.tree import export_text
    idx = st.number_input("Tree number", 0, len(model.estimators_) - 1, 0)
    st.code(export_text(model.estimators_[int(idx)], feature_names=["weight", "size"], max_depth=4),
            language="text")
