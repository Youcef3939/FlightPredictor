import streamlit as st
import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# -------------------------------
# Setup paths relative to this script
# -------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent  

# -------------------------------
# Streamlit App Config
# -------------------------------
st.set_page_config(
    page_title="FlightPredictor Dashboard",
    layout="wide"
)

st.markdown("## ✈️ FlightPredictor – RUL Predictions Dashboard")
st.markdown("**Demo Version – Internship Project**")

# -------------------------------
# Dataset Selector
# -------------------------------
dataset = st.selectbox(
    "Select Dataset",
    ["FD001", "FD002", "FD003", "FD004"]
)

pred_file = BASE_DIR / "predictions" / f"predictions_{dataset}.csv"
true_file = BASE_DIR / "data" / "processed" / f"train_{dataset}_rul.csv"

pred_rul = pd.read_csv(pred_file)["RUL_predicted"].values
true_rul = pd.read_csv(true_file)["RUL"].values
true_rul_aligned = true_rul[-len(pred_rul):]

# -------------------------------
# Compute Metrics
# -------------------------------
rmse = np.sqrt(mean_squared_error(true_rul_aligned, pred_rul))
r2 = r2_score(true_rul_aligned, pred_rul)

# Display Metrics in Columns
col1, col2 = st.columns(2)
col1.metric("RMSE", f"{rmse:.2f}")
col2.metric("R² Score", f"{r2:.4f}")

# -------------------------------
# Instructions / Notes
# -------------------------------
with st.expander("ℹ️ Instructions / Notes"):
    st.markdown("""
    - Metrics show model performance for the selected dataset.
    - Tabs allow viewing predictions and residuals.
    - Top 10 predictions are displayed below.
    """)

# -------------------------------
# Plots in Tabs
# -------------------------------
sns.set_theme(style="whitegrid")  # nicer Seaborn style
tab1, tab2 = st.tabs(["Predicted vs True RUL", "Residuals Distribution"])

# Predicted vs True RUL
with tab1:
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(true_rul_aligned, label="True RUL", color="#1f77b4")
    ax.plot(pred_rul, label="Predicted RUL", color="#ff7f0e")
    ax.set_xlabel("Sample Index", fontsize=12)
    ax.set_ylabel("RUL", fontsize=12)
    ax.set_title(f"Predicted vs True RUL – {dataset}", fontsize=16)
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.legend()
    st.pyplot(fig)

# Residuals Distribution
with tab2:
    residuals = true_rul_aligned - pred_rul
    fig2, ax2 = plt.subplots(figsize=(8, 4))
    sns.histplot(residuals, bins=30, kde=True, color="#2ca02c", alpha=0.7, ax=ax2)
    ax2.set_xlabel("Residual (True RUL - Predicted RUL)")
    ax2.set_title(f"Residuals Distribution – {dataset}")
    ax2.grid(True, linestyle='--', alpha=0.5)
    st.pyplot(fig2)

# -------------------------------
# Top Predictions Table
# -------------------------------
st.subheader("Top Predictions")
preview_df = pd.DataFrame({
    "True RUL": true_rul_aligned[:10],
    "Predicted RUL": pred_rul[:10]
})
st.dataframe(preview_df.style.background_gradient(cmap="coolwarm"))

# -------------------------------
# Footer / Branding
# -------------------------------
st.markdown("---")
st.markdown("🚀 **FlightPredictor Dashboard – Demo Version**")
st.markdown("Developed by Youcef Chalbi – Internship Project")