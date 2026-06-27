import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from utils import load_model, load_data, preprocess_diamond_data

st.set_page_config(
    page_title="Model Evaluation",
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

# --- DATA PREPARATION ---
# We replicate the split from the notebook (Cell 37) to evaluate on the Test Set
# "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)"

# Separate features and target
X = data_df.drop('price', axis=1)
y = data_df['price']

# Perform Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)

# Preprocess the Test Set (Encoding categoricals)
X_test_processed = preprocess_diamond_data(X_test, cut_order, color_order, clarity_order)

# --- INFERENCE ---
with st.spinner("Running inference on Test Set..."):
    y_pred_test = model.predict(X_test_processed)

# --- METRICS CALCULATION ---
rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
mae = mean_absolute_error(y_test, y_pred_test)
r2 = r2_score(y_test, y_pred_test)

# --- PAGE LAYOUT ---
st.title("💎 Model Evaluation")
st.markdown("Performance of the LightGBM model on the **Test Set** (10% hold-out data).")

# 1. Metrics Row
with st.container(border=True):
    st.subheader("Key Performance Metrics")
    col1, col2, col3 = st.columns(3)
    col1.metric("RMSE (Root Mean Squared Error)", f"${rmse:,.2f}")
    col2.metric("MAE (Mean Absolute Error)", f"${mae:,.2f}")
    col3.metric("R² Score", f"{r2:.4f}")

# 2. Insights Expander (From Notebook Cell 55)
with st.expander("📊 Evaluation Insights (from Notebook)", expanded=True):
    st.markdown("""
    **Performance Analysis:**
    * **Overall:** The model performance is excellent. Both RMSE and MAE are low, especially considering the wide range of diamond prices.
    * **Linearity:** The $R^2$ value is nearly 1, indicating a very strong correlation where predicted and actual prices form an almost linear relationship.
    * **Sparsity:** The data points become sparser as the price increases. It is more difficult to predict the price of high-quality diamonds, likely due to having fewer data points in that range.
    * **Bias:** In the residual plot, a Gaussian distribution is formed around 0. This indicates the model is **not skewed (biased)** toward giving higher or lower prices, which is vital for fairness.
    """)

# 3. Plots Section
st.subheader("Visual Evaluation")

col_plot1, col_plot2 = st.columns(2)

# Plot 1: Predicted vs Actual
with col_plot1:
    with st.container(border=True):
        st.write("**Predicted Price vs. Actual Price**")
        fig1, ax1 = plt.subplots(figsize=(8, 6))
        sns.scatterplot(x=y_pred_test, y=y_test, alpha=0.6, ax=ax1)
        ax1.set_xlabel("Predicted Price (USD)")
        ax1.set_ylabel("Actual Price (USD)")
        ax1.set_title("Comparison Plot")
        ax1.grid(True, linestyle='--', alpha=0.7)
        
        # Add a diagonal reference line
        max_val = max(y_test.max(), y_pred_test.max())
        min_val = min(y_test.min(), y_pred_test.min())
        ax1.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
        ax1.legend()
        
        st.pyplot(fig1)

# Plot 2: Residuals Distribution
with col_plot2:
    with st.container(border=True):
        st.write("**Distribution of Residuals**")
        
        residuals = y_test - y_pred_test
        
        # Calculate statistics for the text box
        res_median = residuals.median()
        res_mean = residuals.mean()
        res_var = residuals.var()
        res_q25 = residuals.quantile(0.25)
        res_q75 = residuals.quantile(0.75)
        
        fig2, ax2 = plt.subplots(figsize=(8, 6))
        sns.histplot(residuals, kde=True, ax=ax2)
        ax2.set_xlabel("Residuals (Actual - Predicted)")
        ax2.set_ylabel("Frequency")
        ax2.set_title("Distribution of Residuals")
        ax2.grid(True, linestyle='--', alpha=0.7)
        
        # Add statistics as text on the plot (Replicating Cell 57)
        stats_text = (
            f"Median: {res_median:.2f}\n"
            f"Mean: {res_mean:.2f}\n"
            f"Variance: {res_var:.2f}\n"
            f"Q1 (25%): {res_q25:.2f}\n"
            f"Q3 (75%): {res_q75:.2f}"
        )
        
        # Position text in top right
        ax2.text(0.95, 0.95, stats_text, transform=ax2.transAxes,
                 fontsize=10, verticalalignment='top', horizontalalignment='right',
                 bbox=dict(boxstyle='round,pad=0.5', fc='yellow', alpha=0.5))
        
        st.pyplot(fig2)