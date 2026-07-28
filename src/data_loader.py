"""
data_loader.py
--------------
Handles loading of raw and processed datasets.
"""

import pandas as pd


def load_raw_data(path="data/raw/Mall_Customers.csv"):
    """
    Loads the raw Mall Customers dataset and renames columns
    for easier access.
    """
    df = pd.read_csv(path)
    df.rename(columns={
        'Annual Income (k$)': 'Annual_Income',
        'Spending Score (1-100)': 'Spending_Score'
    }, inplace=True)
    return df


def load_processed_data(path="data/processed/final_segmented_customers.csv"):
    """
    Loads the final processed dataset that includes cluster labels
    and segment names.
    """
    return pd.read_csv(path)


def load_scaled_features(path="data/processed/scaled_features.csv"):
    """
    Loads the scaled feature set used for model training.
    """
    return pd.read_csv(path)