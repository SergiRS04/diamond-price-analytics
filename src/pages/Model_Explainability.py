import streamlit as st
import pandas as pd
import shap
import matplotlib.pyplot as plt
import lightgbm as lgb
import numpy as np
from utils import load_model, load_data, preprocess_diamond_data

st.set_page_config(
    page_title="Global Model Explainability",
    page_icon="💎",
    layout="wide"
)

# --- LOAD RESOURCES ---
data_df = load_data()
model_data = load_model()

if data_df.empty or model_data is None:
    st.stop()

model = model_data['model']
cut_order = model_data['cut_order']
color_order = model_data['color_order']
clarity_order = model_data['clarity_order']

# Sampling for performance (SHAP is expensive)
if len(data_df) > 5000:
    df_sample = data_df.sample(5000, random_state=42)
else:
    df_sample = data_df

# --- PREPARE DATA FOR SHAP ---
# Preprocess the sample data (encoding categoricals)
X_sample = preprocess_diamond_data(df_sample, cut_order, color_order, clarity_order)

# If price exists in X_sample, drop it
if 'price' in X_sample.columns:
    X_sample = X_sample.drop(columns=['price'])

# --- CALCULATE SHAP ---
with st.spinner("Calculating Global SHAP values (this may take a moment)..."):
    # Using TreeExplainer as seen in the notebook
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X_sample)

# --- DASHBOARD ---
st.title("💎 Global Model Explainability")
st.markdown("Understanding how the LightGBM model makes decisions across the entire diamond dataset, based on the `Diamonds.ipynb` analysis.")

# ==========================================
# 1. OVERALL FEATURE IMPORTANCE
# ==========================================
with st.container(border=True):
    st.header("1. Overall Feature Importance")
    st.markdown("""
    **Insights from Notebook:**
    * **Carat (Weight):** By far the most influential feature.
    * **Dimensions (x, y, z):** Strong positive correlation, but magnitude reduces (y > z > x) due to correlation with carat.
    * **Clarity & Color:** Strong influence; better grades significantly increase price.
    * **Cut, Depth, Table:** Comparatively smaller impact (SHAP values clustered near zero).
    """)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Summary Plot (Beeswarm)")
        st.caption("Visualizes the distribution of SHAP values for each feature.")
        fig_sum, ax_sum = plt.subplots()
        shap.summary_plot(shap_values, X_sample, show=False)
        plt.tight_layout()
        st.pyplot(fig_sum)
        
    with col2:
        st.subheader("Bar Plot (Average Impact)")
        st.caption("Ranking of feature importance by mean absolute SHAP value.")
        fig_bar, ax_bar = plt.subplots()
        shap.summary_plot(shap_values, X_sample, plot_type="bar", show=False)
        plt.tight_layout()
        st.pyplot(fig_bar)

# ==========================================
# 2. INDIVIDUAL FEATURE IMPACT (SCATTER PLOTS)
# ==========================================
with st.container(border=True):
    st.header("2. Individual Feature Impact (SHAP Scatter)")
    st.write("How does the value of a single feature change its impact on price?")
    
    # Selection to keep UI clean, but matching notebook options
    feature_to_plot = st.selectbox(
        "Select Feature to Analyze:",
        ["carat", "clarity", "color", "cut", "x", "y", "z"]
    )
    
    # Dynamic Insights based on selection (from Notebook Cell 65)
    if feature_to_plot == "carat":
        st.info("ℹ️ **Insight:** Linear positive relationship. Notable jumps at 1.0, 1.5, and 2.0 carats (human pricing psychology).")
    elif feature_to_plot in ["clarity", "color", "cut"]:
        st.info(f"ℹ️ **Insight:** Logarithmic trend. Better {feature_to_plot} increases price, but with diminishing returns for top grades.")
    elif feature_to_plot in ["y", "z"]:
        st.info(f"ℹ️ **Insight:** Exponential positive trend, consistent with larger diamonds being more expensive.")
    elif feature_to_plot == "x":
        st.info("ℹ️ **Insight:** Shows an arch shape. 'x' works as a fine-tune feature since most info is extracted from y and z.")

    # Plot
    fig_scat, ax_scat = plt.subplots(figsize=(8, 5))
    shap.plots.scatter(shap_values[:, feature_to_plot], ax=ax_scat, show=False)
    plt.tight_layout()
    st.pyplot(fig_scat)

# ==========================================
# 3. FEATURE INTERACTION (DEPENDENCE PLOTS)
# ==========================================
with st.container(border=True):
    st.header("3. Feature Interaction (Dependence Plots)")
    st.write("Reveals how the effect of one feature depends on another.")

    tab1, tab2 = st.tabs(["Carat Interactions", "Dimension Interactions"])

    # --- TAB 1: CARAT INTERACTIONS ---
    with tab1:
        st.markdown("""
        **Insights:**
        * **Carat vs Clarity:** For >1ct, high clarity boosts price significantly. For <1ct, the relationship inverts (anomaly).
        * **Carat vs Color:** Better color (redder points) consistently boosts price for a given carat.
        * **Carat vs Cut:** Negligible interaction impact.
        """)
        
        col_d1, col_d2, col_d3 = st.columns(3)
        
        with col_d1:
            st.caption("Carat vs Clarity")
            fig_d1, ax_d1 = plt.subplots()
            shap.dependence_plot("carat", shap_values.values, X_sample, interaction_index="clarity", ax=ax_d1, show=False)
            st.pyplot(fig_d1)
            
        with col_d2:
            st.caption("Carat vs Color")
            fig_d2, ax_d2 = plt.subplots()
            shap.dependence_plot("carat", shap_values.values, X_sample, interaction_index="color", ax=ax_d2, show=False)
            st.pyplot(fig_d2)

        with col_d3:
            st.caption("Carat vs Cut")
            fig_d3, ax_d3 = plt.subplots()
            shap.dependence_plot("carat", shap_values.values, X_sample, interaction_index="cut", ax=ax_d3, show=False)
            st.pyplot(fig_d3)

    # --- TAB 2: DIMENSION INTERACTIONS ---
    with tab2:
        st.markdown("""
        **Insights:**
        * **Dimensions (x, y, z) vs Carat:** Strong logical interaction. As dimensions increase, higher carat (red points) amplifies the value.
        """)
        
        col_d4, col_d5, col_d6 = st.columns(3)
        
        with col_d4:
            st.caption("X vs Carat")
            fig_d4, ax_d4 = plt.subplots()
            shap.dependence_plot("x", shap_values.values, X_sample, interaction_index="carat", ax=ax_d4, show=False)
            st.pyplot(fig_d4)
            
        with col_d5:
            st.caption("Y vs Carat")
            fig_d5, ax_d5 = plt.subplots()
            shap.dependence_plot("y", shap_values.values, X_sample, interaction_index="carat", ax=ax_d5, show=False)
            st.pyplot(fig_d5)

        with col_d6:
            st.caption("Z vs Carat")
            fig_d6, ax_d6 = plt.subplots()
            shap.dependence_plot("z", shap_values.values, X_sample, interaction_index="carat", ax=ax_d6, show=False)
            st.pyplot(fig_d6)