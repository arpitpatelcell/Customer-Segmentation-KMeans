"""
visualize.py
------------
Reusable plotting functions for EDA and cluster visualization.
"""

import matplotlib.pyplot as plt
import seaborn as sns


def plot_elbow_curve(wcss, k_range=range(1, 11), save_path=None):
    """
    Plots the Elbow Method curve for choosing optimal K.
    """
    plt.figure(figsize=(8, 5))
    plt.plot(list(k_range), wcss, marker='o', linestyle='--', color='b')
    plt.title('Elbow Method for Optimal K')
    plt.xlabel('Number of Clusters (K)')
    plt.ylabel('WCSS')
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_silhouette_scores(scores, k_range=range(2, 11), save_path=None):
    """
    Plots silhouette scores across different K values.
    """
    plt.figure(figsize=(8, 5))
    plt.plot(list(k_range), scores, marker='o', color='green')
    plt.title('Silhouette Score for Different K')
    plt.xlabel('Number of Clusters (K)')
    plt.ylabel('Silhouette Score')
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_clusters(df, x='Annual_Income', y='Spending_Score', hue='Segment_Name', save_path=None):
    """
    Plots the final customer segments as a scatter plot.
    """
    plt.figure(figsize=(10, 7))
    sns.scatterplot(x=x, y=y, hue=hue, data=df, palette='Set1', s=100)
    plt.title('Customer Segments')
    plt.xlabel(x)
    plt.ylabel(y)
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()