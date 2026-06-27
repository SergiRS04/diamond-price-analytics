import streamlit as st

st.set_page_config(
    page_title="Diamond Price Analytics",
    page_icon="💎",
    layout="wide"
)

st.title("💎 Diamond Price Web App")

st.markdown("""
### Welcome to the Diamond Price Analytics platform!

This application allows you to evaluate diamond prices based on the **4 Cs** (Carat, Cut, Color, Clarity) and other physical dimensions. It bridges the gap between raw data analysis and practical price estimation using a **LightGBM** regression model.

#### 📂 Application Modules:

1.  **📊 Data Exploration**
    * Visualize the raw dataset.
    * Analyze price distributions and correlations between features (e.g., Carat vs Price).
    
2.  **💰 Price Predictor**
    * Input specific diamond characteristics to get an instant price estimation.
    * Local Explainability: See exactly *why* a specific diamond got that price using SHAP waterfall plots.

3.  **📈 Model Evaluation**
    * Review the model's performance on unseen test data.
    * Inspect key metrics (RMSE, $R^2$) and the distribution of residuals (errors) to ensure reliability.

4.  **🧠 Global Model Explainability**
    * Understand the "big picture" of how the model makes decisions.
    * Discover which features matter most across the entire market (e.g., the non-linear impact of Carat).

---
**👈 Select a page from the sidebar to get started.**
""")

st.info("ℹ️ Ensure `lgb_model.pkl` and `diamonds.csv` are located in the project directory for the app to function correctly.")