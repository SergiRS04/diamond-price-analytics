import streamlit as st
import pandas as pd
import pickle
import os

# --- SHARED CONSTANTS ---
# Resolve paths relative to the project root (one level above src/)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DEFAULT_DATA_PATH = os.path.join(BASE_DIR, "data", "diamonds.csv")
DEFAULT_MODEL_PATH = os.path.join(BASE_DIR, "models", "lgb_model.pkl")

# --- DATA LOADING ---
@st.cache_data
def load_data(path=DEFAULT_DATA_PATH):
    """
    Loads the diamond dataset from CSV.
    """
    try:
        df = pd.read_csv(path)
        # Clean up index column if present
        if "Unnamed: 0" in df.columns:
            df = df.drop(columns="Unnamed: 0")
        # Remove zeros
        df = df[df['x'] != 0]
        df = df[df['y'] != 0]
        df = df[df['z'] != 0]
        # Remove outliers
        df = df[df['x'] < 15]
        df = df[df['y'] < 15]
        df = df[df['z'] < 15]
        df = df[df['carat'] < 4]
        return df
    except FileNotFoundError:
        st.error(f"File not found: {path}. Please ensure the data file is in the root directory.")
        return pd.DataFrame()

# --- MODEL LOADING ---
@st.cache_resource
def load_model(path=DEFAULT_MODEL_PATH):
    """
    Loads the pickled LightGBM model and category orders.
    """
    try:
        with open(path, 'rb') as f:
            loaded_data = pickle.load(f)
        return loaded_data
    except FileNotFoundError:
        st.error(f"Model file not found: {path}. Please ensure the model file is in the root directory.")
        return None

# --- PREPROCESSING ---
def preprocess_diamond_data(raw_data: pd.DataFrame, cut_order, color_order, clarity_order) -> pd.DataFrame:
    """
    Preprocesses raw diamond data (single row or dataframe) by encoding categorical variables.
    Requires the specific order lists used during training.
    """
    processed_data = raw_data.copy()

    # If the target 'price' is in the data (e.g. for SHAP), we might want to drop it or keep it depending on usage.
    # Usually, for prediction inputs, price won't exist. For SHAP on training data, it might.
    # We will assume this function processes features (X). 
    if 'price' in processed_data.columns:
        processed_data = processed_data.drop(columns=['price'])

    # Ordinal Encode Categorical Columns
    # We use the specific orders passed from the loaded model object to ensure consistency
    processed_data['cut'] = processed_data['cut'].astype('category').cat.set_categories(cut_order, ordered=True).cat.codes
    processed_data['color'] = processed_data['color'].astype('category').cat.set_categories(color_order, ordered=True).cat.codes
    processed_data['clarity'] = processed_data['clarity'].astype('category').cat.set_categories(clarity_order, ordered=True).cat.codes

    return processed_data