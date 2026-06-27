import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from utils import load_data

st.set_page_config(
    page_title="Diamond Data Exploration",
    page_icon="💎",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- LOAD DATA ---
df = load_data()

if df.empty:
    st.stop()

# --- MAIN PAGE ---
st.title("💎 Diamond Data Exploration")
st.markdown("Analyze the distributions and relationships within the diamond dataset.")

# --- 1. Dataset Overview ---
st.header("1. Dataset Overview")

col1, col2 = st.columns([1, 1.5])

with col1:
    st.subheader("Description")
    st.write(f"**Rows:** {len(df):,}")
    st.write(f"**Columns:** {len(df.columns)}")
    st.markdown("""
    **Key Features:**
    * **Carat:** Weight of the diamond.
    * **Cut:** Quality of the cut.
    * **Color:** Diamond color.
    * **Clarity:** A measurement of how clear the diamond is.
    """)

with col2:
    st.subheader("Data Sample")
    st.dataframe(df.head(5), use_container_width=True)

# --- 2. Price Distribution ---
st.header("2. Price Distribution")
col_dist1, col_dist2 = st.columns([2, 1])

with col_dist1:
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.histplot(df['price'], kde=True, bins=50, color='#6c5ce7', edgecolor='black', ax=ax)
    ax.set_title("Distribution of Diamond Prices (USD)")
    st.pyplot(fig)

with col_dist2:
    st.metric("Avg Price", f"${df['price'].mean():,.2f}")
    st.metric("Median Price", f"${df['price'].median():,.2f}")
    st.metric("Max Price", f"${df['price'].max():,.0f}")
    st.metric("Min Price", f"${df['price'].min():,.0f}")

# --- 3. Feature vs Price Analysis ---
st.header("3. Feature Impact on Price")

target_feature = st.selectbox(
    "Select Feature to Compare vs Price", 
    ['carat', 'cut', 'color', 'clarity', 'depth', 'table']
)

fig_feat, ax_feat = plt.subplots(figsize=(10, 6))

if df[target_feature].dtype == 'object' or target_feature in ['cut', 'color', 'clarity']:
    # Simple automatic ordering if specific categorical type is not preserved in CSV
    order = sorted(df[target_feature].unique())
    sns.boxplot(x=target_feature, y='price', data=df, order=order, palette="viridis", ax=ax_feat)
else:
    sns.scatterplot(x=target_feature, y='price', data=df, alpha=0.3, color='#00b894', ax=ax_feat)

ax_feat.set_title(f"Price vs {target_feature.capitalize()}")
st.pyplot(fig_feat)

# --- 4. Correlation ---
st.header("4. Correlation Matrix (Numerical)")
numeric_df = df.select_dtypes(include=np.number)
fig_corr, ax_corr = plt.subplots(figsize=(10, 8))
sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt=".2f", ax=ax_corr)
st.pyplot(fig_corr)