import os
import pickle
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(page_title="Country Development Clustering", layout="wide")

SAMPLE_FILE = "data/World_development_mesurement.csv"   
TOTAL_COLS = ["GDP", "CO2 Emissions", "Energy Usage", "Tourism Inbound", "Tourism Outbound"]
LOG_COLS = [c + " per Capita" for c in TOTAL_COLS] + ["Health Exp/Capita"]
PROFILE_COLS = ["Life Expectancy Female", "Infant Mortality Rate", "Internet Usage", "Birth Rate"]


@st.cache_resource
def load_artifacts():
    names = ["scaler", "pca", "kmeans_model", "feature_columns",
             "status_map", "medians", "raw_columns"]
    art = {}
    for n in names:
        with open(f"models/{n}.pkl", "rb") as f:
            art[n] = pickle.load(f)
    return art


def preprocess(df, art):
    raw_cols = art["raw_columns"]
    X = df.reindex(columns=raw_cols).copy()

    # 1. Clean symbols and convert to numeric (same as notebook)
    for col in raw_cols:
        if not pd.api.types.is_numeric_dtype(X[col]):
            X[col] = X[col].astype(str).str.replace(r"[,$%]", "", regex=True)
        X[col] = pd.to_numeric(X[col], errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)

    # 2. Fill missing values with the TRAINING medians
    X = X.fillna(art["medians"].reindex(raw_cols))
    clean = X.copy()

    # 3. Per-capita features, then drop totals
    for col in TOTAL_COLS:
        X[col + " per Capita"] = X[col] / X["Population Total"]
    X = X.drop(columns=TOTAL_COLS + ["Population Total"])
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median()).fillna(0)

    # 4. Log transform
    for col in LOG_COLS:
        X[col] = np.log(X[col].clip(lower=1e-6))

    # 5. Scale -> PCA -> KMeans
    X = X[art["feature_columns"]]
    scaled = pd.DataFrame(art["scaler"].transform(X), columns=X.columns, index=X.index)
    pcs = art["pca"].transform(scaled)
    pcs = pd.DataFrame(pcs, columns=[f"PC{i+1}" for i in range(pcs.shape[1])], index=X.index)
    labels = art["kmeans_model"].predict(pcs)
    return clean, pcs, labels


# ---------------- UI ----------------
st.title("🌍 Country Development Clustering")
st.caption("KMeans (K=4) on RobustScaler + PCA features. Groups countries by development level.")

art = load_artifacts()
status_map = art["status_map"]

uploaded = st.file_uploader("Upload a country dataset (CSV)", type=["csv"])
if uploaded is not None:
    df = pd.read_csv(uploaded)
elif os.path.exists(SAMPLE_FILE):
    df = pd.read_csv(SAMPLE_FILE)
    st.caption("Showing the sample dataset. Upload your own CSV to replace it.")
else:
    st.info("Upload a CSV to begin.")
    st.stop()

if "Country" not in df.columns:
    st.error("The dataset must contain a 'Country' column.")
    st.stop()

missing = [c for c in art["raw_columns"] if c not in df.columns]
if missing:
    st.error(f"Missing columns in uploaded dataset: {missing}")
    st.stop()

df["Country"] = df["Country"].astype(str).str.strip().str.title()
clean, pcs, labels = preprocess(df, art)

res = pd.concat([df[["Country"]], clean, pcs[["PC1", "PC2"]]], axis=1)
res["Cluster"] = labels
res["Status"] = res["Cluster"].map(status_map)

# One row per country: most common cluster across its records
g = res.groupby("Country")["Cluster"]
summary = g.agg(lambda s: s.mode().iloc[0]).to_frame("Cluster")
summary["Share"] = g.agg(lambda s: (s == s.mode().iloc[0]).mean())
summary["Records"] = g.size()
summary["Status"] = summary["Cluster"].map(status_map)

tab1, tab2, tab3 = st.tabs(["Country Lookup", "Cluster Overview", "Data"])

with tab1:
    country = st.selectbox("Select a country", sorted(summary.index))
    row = summary.loc[country]
    c1, c2, c3 = st.columns(3)
    c1.metric("Development status", row["Status"])
    c2.metric("Cluster", int(row["Cluster"]))
    c3.metric("Records in this cluster", f"{row['Share']:.0%}")

    country_mean = res[res["Country"] == country][PROFILE_COLS].mean()
    cluster_mean = res[res["Cluster"] == row["Cluster"]][PROFILE_COLS].mean()
    st.dataframe(pd.DataFrame({country: country_mean, "Cluster average": cluster_mean}).round(2))

    fig, ax = plt.subplots(figsize=(8, 5))
    for status, part in res.groupby("Status"):
        ax.scatter(part["PC1"], part["PC2"], s=15, alpha=0.35, label=status)
    sel = res[res["Country"] == country]
    ax.scatter(sel["PC1"], sel["PC2"], s=70, c="black", edgecolors="white", label=country)
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.legend()
    st.pyplot(fig)

with tab2:
    st.subheader("Countries per development group")
    st.bar_chart(summary["Status"].value_counts())
    st.subheader("Average indicators per group")
    st.dataframe(res.groupby("Status")[PROFILE_COLS].mean().round(2))

with tab3:
    st.dataframe(summary.reset_index())
    st.download_button("Download results (CSV)",
                       summary.reset_index().to_csv(index=False),
                       "country_clusters.csv", "text/csv")
