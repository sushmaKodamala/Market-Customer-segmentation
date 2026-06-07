
# src/visualization.py

import matplotlib.pyplot as plt

def plot_clusters(pca_data, labels):

    plt.figure(figsize=(8,6))

    plt.scatter(
        pca_data[:,0],
        pca_data[:,1],
        c=labels
    )

    plt.title("Customer Segments")
    plt.xlabel("PCA 1")
    plt.ylabel("PCA 2")

    plt.savefig("outputs/pca_clusters.png")

    plt.show()