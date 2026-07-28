"""
preprocess.py
-------------
Handles feature selection and scaling for clustering.
"""

import pandas as pd
from sklearn.preprocessing import StandardScaler
import joblib


def select_features(df, feature_cols=None):
    """
    Selects the relevant features for clustering.
    Default: Annual_Income and Spending_Score.
    """
    if feature_cols is None:
        feature_cols = ['Annual_Income', 'Spending_Score']
    return df[feature_cols]


def scale_features(X, save_path="models/scaler.pkl"):
    """
    Scales features using StandardScaler and saves the scaler object
    for future use (e.g. predicting new customers).
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    joblib.dump(scaler, save_path)
    return pd.DataFrame(X_scaled, columns=X.columns), scaler


def load_scaler(path="models/scaler.pkl"):
    """
    Loads a previously saved scaler object.
    """
    return joblib.load(path)