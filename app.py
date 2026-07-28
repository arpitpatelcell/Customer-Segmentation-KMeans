import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# ---------- Page Config ----------
st.set_page_config(page_title="Customer Segmentation Dashboard", layout="wide")

# ---------- Load Data & Model ----------
@st.cache_data
def load_data():
    return pd.read_csv("data/processed/final_segmented_customers.csv")

@st.cache_resource
def load_model_and_scaler():
    model = joblib.load("models/kmeans_model.pkl")
    scaler = joblib.load("models/scaler.pkl")
    return model, scaler

df = load_data()
kmeans, scaler = load_model_and_scaler()

# ---------- Title ----------
st.title("🛍️ Customer Segmentation Dashboard")
st.markdown("K-Means Clustering based Mall Customer Segmentation")

# ---------- Sidebar Filters ----------
st.sidebar.header("Filters")
selected_segment = st.sidebar.multiselect(
    "Select Segment(s)",
    options=df["Segment_Name"].unique(),
    default=df["Segment_Name"].unique()
)
filtered_df = df[df["Segment_Name"].isin(selected_segment)]

# ---------- KPI Cards ----------
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Customers", len(df))
col2.metric("Segments", df["Cluster"].nunique())
col3.metric("Avg Income (k$)", round(df["Annual_Income"].mean(), 1))
col4.metric("Avg Spending Score", round(df["Spending_Score"].mean(), 1))

st.divider()

# ---------- Layout: Charts ----------
left, right = st.columns(2)

with left:
    st.subheader("Customer Segments")
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.scatterplot(
        x="Annual_Income", y="Spending_Score",
        hue="Segment_Name", data=filtered_df,
        palette="Set1", s=90, ax=ax
    )
    ax.set_xlabel("Annual Income (k$)")
    ax.set_ylabel("Spending Score (1-100)")
    st.pyplot(fig)

with right:
    st.subheader("Customers per Segment")
    fig2, ax2 = plt.subplots(figsize=(6, 5))
    sns.countplot(
        y="Segment_Name", data=filtered_df,
        palette="Set2", order=filtered_df["Segment_Name"].value_counts().index, ax=ax2
    )
    ax2.set_xlabel("Count")
    ax2.set_ylabel("")
    st.pyplot(fig2)

st.divider()

# ---------- Segment Summary Table ----------
st.subheader("Segment Profile Summary")
summary = df.groupby("Segment_Name").agg({
    "Age": "mean",
    "Annual_Income": "mean",
    "Spending_Score": "mean",
    "CustomerID": "count"
}).rename(columns={"CustomerID": "Customer_Count"}).round(1)
st.dataframe(summary, use_container_width=True)

st.divider()

# ---------- Raw Data ----------
with st.expander("View Filtered Raw Data"):
    st.dataframe(filtered_df, use_container_width=True)

st.divider()

# ---------- Live Prediction Tool ----------
st.subheader("🔮 Predict Segment for a New Customer")
c1, c2 = st.columns(2)
with c1:
    income_input = st.slider("Annual Income (k$)", 0, 150, 60)
with c2:
    spending_input = st.slider("Spending Score (1-100)", 0, 100, 50)

if st.button("Predict Segment"):
    new_point = scaler.transform([[income_input, spending_input]])
    cluster_pred = kmeans.predict(new_point)[0]

    # Map cluster number to segment name using existing data
    cluster_to_name = df.drop_duplicates("Cluster").set_index("Cluster")["Segment_Name"].to_dict()
    predicted_name = cluster_to_name.get(cluster_pred, f"Cluster {cluster_pred}")

    st.success(f"This customer belongs to: **{predicted_name}** (Cluster {cluster_pred})")

st.divider()
st.caption("Built with Streamlit · K-Means Clustering · scikit-learn")