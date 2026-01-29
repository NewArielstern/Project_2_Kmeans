# pip install streamlit pandas scikit-learn matplotlib huggingface_hub python-dotenv
# streamlit run auto_cluster.py

import os
import re
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from huggingface_hub.cli.inference_endpoints import resume
from pandas.core.interchange.dataframe_protocol import DataFrame
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from huggingface_hub import InferenceClient
from sklearn.metrics import silhouette_score


# =========================================================
# COMPLETE YOURSELF FUNCTIONS
# =========================================================

def complete_yourself__wcss_by_k(X: np.ndarray, k_min: int, k_max: int, method: int) -> pd.DataFrame:
    # Fixed fake elbow curve (nice smooth drop)
    inertias , silhouette = [],[]
    k_values = range(k_min, k_max + 1)

    if method == 'wcss':

        for k in k_values:
            kmeans = KMeans(n_clusters=k,random_state=42)
            kmeans.fit(X)
            result = kmeans.inertia_
            inertias.append({'k': k,'wcss':result})

        return pd.DataFrame(inertias)
    else:
        for k in k_values:
            kmeans = KMeans(n_clusters=k, random_state=42)
            labels = kmeans.fit_predict(X)
            silhouette.append({'k': k,'silhouette':silhouette_score(X, labels)})

        return pd.DataFrame(silhouette)


def complete_yourself__fit_kmeans_labels(X: np.ndarray, k: int) -> np.ndarray:
    # Deterministic fake clustering:
    # assign rows in round-robin to clusters

    kmeans = KMeans(n_clusters=k,random_state=42)
    labels = kmeans.fit_predict(X)
    return labels


@st.cache_resource
def complete_yourself__ask_llama_for_name_desc(cluster_summary: str) -> tuple[str, str]:
    # Fixed fake "LLM" answers based on cluster id found in text
    hf_token = '-------------------'

    client = InferenceClient(
        model="meta-llama/Meta-Llama-3-8B-Instruct",
        token=hf_token)

    messages = [
        {"role": "system", "content": "You are a data analyst who explains clusters based on statistical summaries."},
        {"role": "user", "content": f"Give to the following cluster a name based on the the features:(give only the name)\n{cluster_summary}"}
    ]

    messages2 = [
        {"role": "system", "content": "You are a data analyst who explains clusters based on statistical summaries."},
        {"role": "user", "content": f"write summarize of one short sentence(7-10 words) of 10 words to following cluster:\n{cluster_summary}"}
    ]
    response = client.chat_completion(
        messages=messages,
        max_tokens=150,
        temperature=0.8,
        top_p=0.95,
    )
    response2 = client.chat_completion(
        messages=messages2,
        max_tokens=150,
        temperature=0.8,
        top_p=0.95,
    )

    description = response.choices[0].message["content"]
    explanation = response2.choices[0].message["content"]

    return description,explanation

@st.cache_resource
def complete_yourself__ask_llama_for_optimal_k(wcss_df: DataFrame) -> tuple[str, str]:
    # Fixed fake "LLM" answers based on cluster id found in text
    hf_token = '-------------------'

    client = InferenceClient(
        model="meta-llama/Meta-Llama-3-8B-Instruct",
        token=hf_token)

    messages = [
        {"role": "system", "content": "You are a data analyst who choose the optimal k by the wcss dataframe that you get."},
        {"role": "user", "content": f"by this data frame pick the optimal number of clusters you think the user should choose for the best clustering return in massage only integer \n{wcss_df}"}
    ]

    response = client.chat_completion(
        messages=messages,
        max_tokens=150,
        temperature=0.8,
        top_p=0.95,
    )


    answer = response.choices[0].message["content"]
    match = None
    match = re.search(r"\d+", answer)

    if match is None:
        st.error("Response llama Error")
        st.stop()

    optimal_k = int(match.group())
    return optimal_k


# =========================================================
# PROVIDED HELPERS (not the focus)
# =========================================================

def preprocess(df_features: pd.DataFrame) -> np.ndarray:
    df_features = df_features.dropna(how="all").dropna(axis=1, how="all")

    numeric_cols = df_features.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in df_features.columns if c not in numeric_cols]

    numeric_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='mean')),
        ('scaler', StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_pipeline, numeric_cols),
            ('cat', categorical_pipeline, categorical_cols)
        ],
        remainder="drop",
    )

    return preprocessor.fit_transform(df_features)


def build_cluster_summary(df_features: pd.DataFrame, labels: np.ndarray) -> dict[int, str]:
    tmp = df_features.copy()

    numeric_cols = tmp.select_dtypes(include=[np.number]).columns
    cat_cols = tmp.select_dtypes(exclude=[np.number]).columns

    tmp["_cluster"] = labels

    out = {}

    for c in sorted(tmp["_cluster"].unique()):
        part = tmp[tmp["_cluster"] == c]
        lines = [f"Cluster {c}: n={len(part)}"]

        if len(numeric_cols) > 0:
            means = part[numeric_cols].mean(numeric_only=True).sort_values(ascending=False).head(8)
            means_text = ", ".join([f"{col}={means[col]:.2f}" for col in means.index])
            lines.append(f"Numeric averages (top): {means_text}")

        if len(cat_cols) > 0:
            bits = []
            for col in list(cat_cols)[:6]:
                vc = part[col].astype(str).value_counts(dropna=False).head(3)
                top_vals = "; ".join([f"{idx}({cnt})" for idx, cnt in vc.items()])
                bits.append(f"{col}: {top_vals}")
            lines.append("Categorical top values: " + " | ".join(bits))

        out[int(c)] = "\n".join(lines)

    return out


# =========================================================
# STREAMLIT UI
# =========================================================

st.set_page_config(page_title="Segment Studio", layout="wide")
st.title("Segment Studio")


st.session_state.setdefault("wcss_or_silhouette", None)
st.session_state.setdefault("wcss_df", None)
st.session_state.setdefault("silhouette_df", None)
st.session_state.setdefault("choose_k", None)
st.session_state.setdefault("labels", None)
st.session_state.setdefault("cluster_counts_table", None)
st.session_state.setdefault("cluster_labels_table", None)
st.session_state.setdefault("cluster_name_map", None)



# Step 1: Upload
uploaded = st.file_uploader("Choose a CSV file", type=["csv"])
if uploaded is None:
    st.info("Upload a CSV to continue")
    st.stop()

df = pd.read_csv(uploaded)
st.subheader("Step 1: CSV Table")
st.dataframe(df, use_container_width=True)

df_features = df.dropna(how="all").copy()
if df_features.shape[0] < 3:
    st.error("Need at least 3 rows")
    st.stop()

X = preprocess(df_features)

st.session_state['wcss_or_silhouette'] = st.selectbox(
        "Elbow method chosen",
        options=[None,"wcss", "silhouette"],
        index=0,

    )

st.info(st.session_state['wcss_or_silhouette'])
if st.session_state['wcss_or_silhouette'] is None:
    st.error("You have to choose method style")
    st.stop()

# Step 2: WCSS elbow
mode = st.session_state['wcss_or_silhouette']
st.subheader("Step 2: WCSS (Elbow)" if mode == 'wcss' else "Step 2: SILHOUETTE (Elbow)" )

n_samples = X.shape[0]
max_allowed_k = min(20, n_samples - 1)

col1, col2 = st.columns(2)
with col1:
    k_min = st.slider("Min k", 2, max_allowed_k, 2, 1,)
with col2:
    k_max = st.slider("Max k", 2, max_allowed_k, min(10, max_allowed_k), 1)

if k_min >= k_max:
    st.warning("Min k must be smaller than Max k")
    st.stop()

if st.button("Run WCSS" if mode == 'wcss' else "Run SILHOUETTE"):
    st.session_state["wcss_df"] = complete_yourself__wcss_by_k(X, k_min, k_max,st.session_state['wcss_or_silhouette'])

if st.session_state["wcss_df"] is None:
    st.info(f"Click 'Run {"WCSS" if mode == 'wcss' else "Run SILHOUETTE"}' to see the elbow plot")
    st.stop()

if mode == 'wcss':
    wcss_df = st.session_state["wcss_df"]
    st.dataframe(wcss_df, use_container_width=True)
    fig = plt.figure()
    plt.plot(wcss_df["k"], wcss_df["wcss"], marker="o")
    plt.xlabel("k")
    plt.xlim(2, max_allowed_k)
    plt.ylabel("WCSS (inertia)")
    plt.title("Elbow Plot")
    st.pyplot(fig, clear_figure=True)

else:
    silhouette_df = st.session_state["silhouette_df"]
    st.dataframe(silhouette_df, use_container_width=True)
    fig = plt.figure()
    plt.plot(silhouette_df["k"], silhouette_df["silhouette"], marker="o")
    plt.xlabel("k")
    plt.xlim(2, max_allowed_k)
    plt.ylabel("Silhouette")
    plt.title("Elbow Plot")
    st.pyplot(fig, clear_figure=True)


st.session_state['choose_k'] = st.selectbox(
        "K Choosing method",
        options=[None,"auto", "manual"],
        index=0,
    )

if st.session_state["choose_k"] is None:
    st.info("Choose K choosing method")
    st.stop()

# Step 3: Cluster + show counts with empty name/desc
st.subheader("Step 3: Choose k and create clusters")

if st.session_state["choose_k"] == 'manual':
    chosen_k = st.slider("Select k", k_min, k_max, k_min, 1)
else:
    if st.session_state['wcss_or_silhouette'] == 'silhouette':
        chosen_k = st.session_state["silhouette_df"]['k'][
            np.argmax(st.session_state["silhouette_df"]['silhouette'])]
    else:
        chosen_k = complete_yourself__ask_llama_for_optimal_k(st.session_state["wcss_df"])

st.info(f"K Value:   {chosen_k}")

if st.button("Create clusters"):

    labels = complete_yourself__fit_kmeans_labels(X, chosen_k)

    st.session_state["labels"] = labels
    st.session_state["cluster_labels_table"] = None
    st.session_state["cluster_name_map"] = None

    counts = pd.Series(labels).value_counts().sort_index()
    counts_table = pd.DataFrame({
            "cluster_id": counts.index.astype(int),
            "count": counts.values.astype(int),
            "name": [""] * len(counts),
            "description": [""] * len(counts),
        })

    st.session_state["cluster_counts_table"] = counts_table

if st.session_state["cluster_counts_table"] is not None:
    st.write("Cluster counts (name/description empty for now)")
    st.dataframe(st.session_state["cluster_counts_table"], use_container_width=True)
else:
    st.info("Click 'Create clusters' to generate the clusters")
    st.stop()

# Step 4: Button to call LLM and fill name/description
st.subheader("Step 4: Generate group name + description (LLaMA)")

if st.button("Generate names/descriptions with LLaMA"):
    labels = st.session_state["labels"]
    counts_table = st.session_state["cluster_counts_table"]

    summaries = build_cluster_summary(df_features, labels)

    rows = []
    name_map = {}
    #st.info(summaries)
    with st.spinner("Calling LLaMA for each cluster..."):
        for cluster_id in counts_table["cluster_id"].tolist():
            summary = summaries[int(cluster_id)]
            name,desc = complete_yourself__ask_llama_for_name_desc(summary)

            if not name:
                name = f"cluster_{int(cluster_id)}"
            if desc is None:
                desc = ""

            name_map[int(cluster_id)] = name
            rows.append({
                "cluster_id": int(cluster_id),
                "count": int(counts_table.loc[counts_table["cluster_id"] == cluster_id, "count"].iloc[0]),
                "name": name,
                "description": desc,
            })

    labeled_table = pd.DataFrame(rows).sort_values("cluster_id").reset_index(drop=True)
    st.session_state["cluster_labels_table"] = labeled_table
    st.session_state["cluster_name_map"] = name_map

if st.session_state["cluster_labels_table"] is not None:
    st.write("Cluster labels (with name + description)")
    st.dataframe(st.session_state["cluster_labels_table"], use_container_width=True)
else:
    st.info("Click 'Generate names/descriptions with LLaMA' to fill Step 4")

# Step 5: Export
st.subheader("Step 5: Export clustered CSV")

labels = st.session_state["labels"]
name_map = st.session_state["cluster_name_map"] or {}
cluster_names = [name_map.get(int(c), f"cluster_{int(c)}") for c in labels]

df_out = df.copy()
df_out["cluster_name"] = cluster_names

original_name = getattr(uploaded, "name", "input.csv")
out_name = original_name[:-4] + "_clustered.csv" if original_name.lower().endswith(".csv") else original_name + "_clustered.csv"

st.download_button(
    "Download clustered CSV",
    data=df_out.to_csv(index=False).encode("utf-8"),
    file_name=out_name,
    mime="text/csv",
)