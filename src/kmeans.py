import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
import random

class Kmeans:
    def __init__(self, n_clusters=3, init='kmeans++', max_iter=300, tol=1e-4, random_state=None):
        self.k = n_clusters
        self.init = init
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.centroids = None
        if random_state:
            np.random.seed(random_state)
            random.seed(random_state)

    def _init_centroids_random(self, X):
        idx = np.random.choice(X.shape[0], self.k, replace=False)
        return X[idx].astype(float)

    def _kmeans_pp_init(self, X):
        n_samples, _ = X.shape
        centroids = []
        # choose first centroid randomly
        first_idx = np.random.randint(0, n_samples)
        centroids.append(X[first_idx])
        for _ in range(1, self.k):
            # compute distances to nearest existing centroid
            dists = np.array([min(np.sum((x - c)**2) for c in centroids) for x in X])
            probs = dists / dists.sum()
            cumulative = probs.cumsum()
            r = np.random.rand()
            next_idx = np.searchsorted(cumulative, r)
            centroids.append(X[next_idx])
        return np.array(centroids).astype(float)

    def fit(self, X):
        X = np.array(X, dtype=float)
        if self.init == 'kmeans++':
            centroids = self._kmeans_pp_init(X)
        else:
            centroids = self._init_centroids_random(X)
        for it in range(self.max_iter):
            # assign
            dists = np.linalg.norm(X[:, None, :] - centroids[None, :, :], axis=2)
            labels = np.argmin(dists, axis=1)
            new_centroids = np.array([X[labels == j].mean(axis=0) if np.any(labels==j) else centroids[j] for j in range(self.k)])
            shift = np.linalg.norm(new_centroids - centroids)
            centroids = new_centroids
            if shift < self.tol:
                break
        self.centroids = centroids
        self.labels_ = labels
        return self

    def predict(self, X):
        X = np.array(X, dtype=float)
        dists = np.linalg.norm(X[:, None, :] - self.centroids[None, :, :], axis=2)
        return np.argmin(dists, axis=1)

    def inertia(self, X):
        X = np.array(X, dtype=float)
        labels = self.predict(X)
        s = 0.0
        for j in range(self.k):
            cluster_points = X[labels == j]
            if len(cluster_points) > 0:
                s += np.sum((cluster_points - self.centroids[j])**2)
        return s

# helper for elbow
def compute_wcss_for_ks(X, ks=list(range(2,9)), init='kmeans++', random_state=42):
    wcss = []
    for k in ks:
        km = Kmeans(n_clusters=k, init=init, random_state=random_state)
        km.fit(X)
        wcss.append(km.inertia(X))
    return ks, wcss

def plot_elbow(ks, wcss, outpath='results/elbow_curve.png'):
    import matplotlib.pyplot as plt
    plt.figure(figsize=(8,5))
    plt.plot(ks, wcss, '-o')
    plt.xlabel('k (number of clusters)')
    plt.ylabel('WCSS (inertia)')
    plt.title('Elbow Curve for K-means')
    plt.grid(True)
    plt.savefig(outpath, dpi=150)
    plt.close()

def cluster_analysis(df_original, X_scaled, labels, centroids, features, outpath='results/clusters_scatter.png'):
    import matplotlib.pyplot as plt
    # features: list of two column names for plotting
    f1, f2 = features
    plt.figure(figsize=(8,6))
    for label in np.unique(labels):
        mask = labels == label
        plt.scatter(df_original.loc[mask, f1], df_original.loc[mask, f2], label=f'Cluster {label}', alpha=0.6)
    # centroids are in scaled space; they need inverse transform externally if desired.
    plt.xlabel(f1)
    plt.ylabel(f2)
    plt.title(f'Clusters by {f1} vs {f2}')
    plt.legend()
    plt.savefig(outpath, dpi=150)
    plt.close()

def describe_clusters(df, labels):
    df2 = df.copy()
    df2['cluster'] = labels
    summary = df2.groupby('cluster').agg(
        n_products=('product_id','count'),
        avg_price=('price','mean'),
        avg_units_sold=('units_sold','mean'),
        avg_profit=('profit','mean'),
        avg_promo=('promotion_frequency','mean')
    ).reset_index()
    return summary
