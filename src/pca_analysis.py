# src/pca_analysis.py

from sklearn.decomposition import PCA

def perform_pca(scaled_data):

    pca = PCA(n_components=2)

    principal_components = pca.fit_transform(scaled_data)

    return principal_components