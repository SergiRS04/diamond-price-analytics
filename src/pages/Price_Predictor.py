import streamlit as st
import pandas as pd
import shap
import matplotlib.pyplot as plt
import lightgbm as lgb
from utils import load_model, preprocess_diamond_data

st.set_page_config(
    page_title="Diamond Price Predictor",
    page_icon="💎",
    layout="wide"
)

# --- LOAD RESOURCES ---
model_data = load_model()

if model_data is None:
    st.stop()

model = model_data['model']
cut_order = model_data['cut_order']
color_order = model_data['color_order']
clarity_order = model_data['clarity_order']

# --- UI LAYOUT ---
st.title("💎 Diamond Price Predictor")
st.markdown("Enter the diamond's characteristics below to estimate its market value.")



with st.container(border=True):
    st.subheader("Diamond Details")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        carat = st.number_input("Carat Weight", min_value=0.1, max_value=5.0, value=1.0, step=0.01)
    with col2:
        cut = st.selectbox("Cut Quality", cut_order, index=len(cut_order)-1)
    with col3:
        color = st.selectbox("Color Grade", color_order, index=len(color_order)-1)
    with col4:
        clarity = st.selectbox("Clarity", clarity_order, index=4)

    st.markdown("---")
    st.subheader("Dimensions & Proportions")
    
    col5, col6, col7 = st.columns(3)
    with col5:
        depth = st.number_input("Depth %", min_value=40.0, max_value=80.0, value=61.5, step=0.1)
    with col6:
        table = st.number_input("Table %", min_value=40.0, max_value=95.0, value=57.0, step=1.0)
    with col7:
        st.write("") # Spacer

    col8, col9, col10 = st.columns(3)
    with col8:
        x_val = st.number_input("Length (x) mm", value=6.5)
    with col9:
        y_val = st.number_input("Width (y) mm", value=6.5)
    with col10:
        z_val = st.number_input("Depth (z) mm", value=4.0)

# --- PREDICTION LOGIC ---
if st.button("Predict Price", type="primary"):
    
    # 1. Create Raw DataFrame
    raw_input_df = pd.DataFrame([{
        'carat': carat,
        'cut': cut,
        'color': color,
        'clarity': clarity,
        'depth': depth,
        'table': table,
        'x': x_val,
        'y': y_val,
        'z': z_val
    }])

    # 2. Preprocess using shared function
    processed_input_df = preprocess_diamond_data(raw_input_df, cut_order, color_order, clarity_order)

    # 3. Predict
    with st.spinner("Calculating value..."):
        prediction = model.predict(processed_input_df)[0]

    # 4. Display Prediction
    st.markdown(f"""
    <div style="background-color: #d1f7c4; padding: 20px; border-radius: 10px; border: 1px solid #2ecc71; text-align: center;">
        <h2 style="color: #27ae60; margin:0;">Estimated Price: ${prediction:,.2f}</h2>
    </div>
    """, unsafe_allow_html=True)

    # 5. Local Explainability (SHAP Waterfall)
    st.subheader("Why this price? (Local Explainability)")
    
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(processed_input_df)
    
    # Create Explanation Object
    shap_obj = shap.Explanation(
        values=shap_values.values[0],
        base_values=shap_values.base_values[0],
        data=raw_input_df.iloc[0].values,
        feature_names=raw_input_df.columns
    )

    fig, ax = plt.subplots(figsize=(9, 6))
    shap.plots.waterfall(shap_obj, show=False)
    st.pyplot(fig, bbox_inches='tight')