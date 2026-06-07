# main.py

import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

from src.data_preprocessing import load_and_preprocess_data
from src.rfm_analysis import create_rfm
from src.pca_analysis import perform_pca
from src.clustering import find_clusters
from src.visualization import plot_clusters

# Load Dataset
df = load_and_preprocess_data(
    "dataset/Mall_Customers.csv"
)

print("\nDataset Loaded\n")
print(df.head())

# RFM Creation
rfm = create_rfm(df)

print("\nRFM Data\n")
print(rfm.head())

# Scaling
scaler = StandardScaler()

scaled_data = scaler.fit_transform(
    rfm[["Recency","Frequency","Monetary"]]
)

# Elbow Method

wcss = []

for i in range(1,11):

    kmeans = KMeans(
        n_clusters=i,
        random_state=42,
        n_init=10
    )

    kmeans.fit(scaled_data)

    wcss.append(kmeans.inertia_)

import matplotlib.pyplot as plt

plt.figure(figsize=(8,6))
plt.plot(range(1,11),wcss,marker="o")
plt.title("Elbow Method")
plt.xlabel("Clusters")
plt.ylabel("WCSS")
plt.savefig("outputs/elbow_method.png")
plt.close()

# Clustering

labels, model = find_clusters(
    scaled_data,
    n_clusters=3
)

rfm["Cluster"] = labels

# Save Report

rfm.to_csv(
    "outputs/cluster_report.csv",
    index=False
)

# PCA

pca_data = perform_pca(
    scaled_data
)

# Visualization

plot_clusters(
    pca_data,
    labels
)

print("\nProject Completed Successfully!")