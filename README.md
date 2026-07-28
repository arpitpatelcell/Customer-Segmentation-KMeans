# 🛍️ Customer Segmentation Using K-Means Clustering

A data science project that segments mall customers into meaningful groups based on their income and spending behavior, using unsupervised machine learning (K-Means Clustering).

![Python](https://img.shields.io/badge/Python-3.10-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

---

## 📌 Problem Statement

Retail businesses often run generic marketing campaigns for all customers, leading to inefficient spending and missed revenue opportunities. This project uses K-Means clustering to segment customers into distinct groups so that targeted, personalized marketing strategies can be applied to each.

---

## 📊 Dataset

- **Source:** [Kaggle - Mall Customer Segmentation Data](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python)
- **Records:** 200 customers
- **Features:** CustomerID, Gender, Age, Annual Income (k$), Spending Score (1-100)

---

## 🧠 Methodology

1. **Exploratory Data Analysis (EDA)** — Understanding distributions, correlations, and patterns
2. **Data Preprocessing** — Feature selection and standardization (StandardScaler)
3. **Model Building** — K-Means clustering with Elbow Method & Silhouette Score for optimal K
4. **Cluster Analysis** — Business labeling and actionable recommendations per segment

---

## 📈 Key Results

Using the **Elbow Method** and **Silhouette Score**, the optimal number of clusters was found to be **K = 5**.

| Cluster | Age (avg) | Income (avg) | Spending (avg) | Customers | Segment |
|---|---|---|---|---|---|
| 0 | 42.7 | 55.3 | 49.5 | 81 | Standard Customers |
| 1 | 32.7 | 86.5 | 82.1 | 39 | Target Customers (VIP) |
| 2 | 25.3 | 25.7 | 79.4 | 22 | Impulsive Spenders |
| 3 | 41.1 | 88.2 | 17.1 | 35 | Careful Spenders |
| 4 | 45.2 | 26.3 | 20.9 | 23 | Budget-Conscious |

### Final Cluster Visualization
![Clusters](images/clusters/labeled_segments.png)

---

## 💡 Business Recommendations

- **Target Customers (VIP):** Loyalty programs, exclusive offers, premium products
- **Careful Spenders:** Trust-building content, bundle offers to convert high income into spending
- **Impulsive Spenders:** Flash sales, flexible payment options
- **Standard Customers:** General seasonal campaigns
- **Budget-Conscious:** Discount coupons, budget-friendly product lines

---

## 🛠️ Tech Stack

- **Language:** Python 3.10
- **Libraries:** pandas, numpy, matplotlib, seaborn, scikit-learn, joblib
- **Environment:** Jupyter Notebook, VS Code

---

## 📂 Project Structure

```text
Customer-Segmentation-KMeans/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   ├── 01_EDA.ipynb
│   ├── 02_Preprocessing.ipynb
│   ├── 03_Modeling.ipynb
│   ├── 04_Cluster_Analysis.ipynb
│   └── 05_Prediction.ipynb
│
├── images/
├── reports/
├── models/
│
├── README.md
├── requirements.txt
└── .gitignore

---

## ⚙️ How to Run This Project

```bash
# Clone the repository
git clone https://github.com/arpitpatelcell/Customer-Segmentation-KMeans.git
cd Customer-Segmentation-KMeans

# Create virtual environment
python -m venv venv
venv\Scripts\activate      # Windows

# Install dependencies
pip install -r requirements.txt

# Run notebooks in order
notebooks/01_EDA.ipynb → 02_Preprocessing.ipynb → 03_Modeling.ipynb → 04_Cluster_Analysis.ipynb
```

---

## 🔮 Future Improvements

- Incorporate additional features (purchase frequency, product categories)
- Try other clustering algorithms (DBSCAN, Hierarchical Clustering)
- Deploy as an interactive dashboard (Streamlit)

---

## 👤 Author

**Arpit Patel**  
[LinkedIn](https://www.linkedin.com/in/arpit-patel-9b99b4389?utm_source=share_via&utm_content=profile&utm_medium=member_android) | [GitHub](https://github.com/arpitpatelcell)