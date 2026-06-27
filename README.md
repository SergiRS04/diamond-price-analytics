# 💎 Diamond Price Analytics

A machine learning application that predicts diamond prices with high accuracy and explains the reasoning behind each valuation using SHAP (SHapley Additive exPlanations). The project combines a LightGBM regression model with an interactive Streamlit web app, making advanced price analytics accessible to any user.

## Overview

Diamond pricing is complex — the same carat weight can result in vastly different market values depending on cut, color, clarity, and physical dimensions. This project builds a transparent prediction engine that not only estimates price but also shows *why* a diamond is valued the way it is, both at a global (market-wide) and local (individual stone) level.

## Features

- **Interactive Price Predictor** — Input diamond specs and get an instant price estimate with a SHAP waterfall explanation.
- **Data Exploration Dashboard** — Visualize price distributions and feature correlations across ~54,000 diamonds.
- **Model Evaluation Page** — Inspect RMSE, MAE, R² metrics and residual plots on a held-out test set.
- **Global Explainability Dashboard** — SHAP summary plots, scatter plots, and dependence plots revealing market-wide pricing drivers.

## Technologies

- Python
- LightGBM
- SHAP
- Streamlit
- Pandas / NumPy
- Scikit-learn
- Matplotlib / Seaborn

## Project Structure

```
diamond-price-analytics/
├── README.md
├── LICENSE
├── .gitignore
├── requirements.txt
│
├── src/                        # Streamlit application source
│   ├── Welcome.py              # App entry point and navigation
│   ├── utils.py                # Shared data loading and preprocessing
│   └── pages/
│       ├── Data_Exploration.py
│       ├── Price_Predictor.py
│       ├── Model_Evaluation.py
│       └── Model_Explainability.py
│
├── notebooks/
│   └── Diamonds.ipynb          # Full EDA, model training, and SHAP analysis
│
├── data/
│   └── README.md               # Dataset description and download instructions
│
└── models/
    └── lgb_model.pkl           # Trained LightGBM model with encoding metadata
```

## Installation

```bash
git clone https://github.com/SergiRS04/diamond-price-analytics.git
cd diamond-price-analytics
pip install -r requirements.txt
```

## Usage

1. Download the dataset following the instructions in `data/README.md` and place `diamonds.csv` in the `data/` folder.
2. Place `lgb_model.pkl` in the `models/` folder (retrain using `notebooks/Diamonds.ipynb` in a Google Collab workspace).
3. Launch the Streamlit app:

```bash
streamlit run src/Welcome.py
```

On Windows (PowerShell), you may first need to allow script execution:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
streamlit run src/Welcome.py
```

## Results

The LightGBM model achieves an R² score above 0.98 on a 10% hold-out test set, with residuals normally distributed around zero — indicating no systematic pricing bias. Key findings:

- **Carat is the dominant driver**, with non-linear price jumps at 1.0, 1.5, and 2.0 carats.
- **Clarity and Color** have significant secondary impact; Cut has a smaller marginal effect than commonly assumed.
- **Physical dimensions** (x, y, z) are correlated with carat but reveal meaningful interaction effects — a diamond must have the right proportions for its weight to maximize value.

## Future Improvements

- Add price range confidence intervals to predictions.
- Support batch prediction via CSV upload.
- Deploy as a public web service.
