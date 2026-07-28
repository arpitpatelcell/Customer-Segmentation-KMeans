"""
model.py
--------
Handles K-Means training, evaluation, and prediction.
"""

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import joblib


def find_optimal_k(X_scaled, k_range=range(1, 11)):
    """
    Computes WCSS (inertia) for a range of K values — used for the
    Elbow Method.
    """
    wcss = []
    for k in k_range:
        kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
        kmeans.fit(X_scaled)
        wcss.append(kmeans.inertia_)
    return wcss


def compute_silhouette_scores(X_scaled, k_range=range(2, 11)):
    """
    Computes silhouette scores for a range of K values.
    """
    scores = []
    for k in k_range:
        kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
        labels = kmeans.fit_predict(X_scaled)
        scores.append(silhouette_score(X_scaled, labels))
    return scores


def train_kmeans(X_scaled, n_clusters=5, save_path="models/kmeans_model.pkl"):
    """
    Trains the final K-Means model and saves it to disk.
    """
    kmeans = KMeans(n_clusters=n_clusters, init='k-means++', random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_scaled)
    joblib.dump(kmeans, save_path)
    return kmeans, labels


def load_model(path="models/kmeans_model.pkl"):
    """
    Loads a previously trained K-Means model.
    """
    return joblib.load(path)


def predict_segment(income, spending_score, model, scaler, cluster_to_name):
    """
    Predicts the customer segment for a new customer given their
    income and spending score.
    """
    import pandas as pd
    input_df = pd.DataFrame({
        'Annual_Income': [income],
        'Spending_Score': [spending_score]
    })
    scaled_input = scaler.transform(input_df)
    cluster = model.predict(scaled_input)[0]
    segment = cluster_to_name.get(cluster, f"Cluster {cluster}")
    return cluster, segment