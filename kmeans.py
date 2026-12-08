import numpy as np


class KMeans:
    def __init__(self, k=3, max_iters=300, tol=1e-4, random_state=42):
        self.k = k
        self.max_iters = max_iters
        self.tol = tol
        self.random_state = random_state
        self.centroids = None
        self.labels = None
        self.inertia_history = []
        self.centroid_shift_history = []

    def _euclidean_distance(self, X, centroid):
        return np.sqrt(np.sum((X - centroid) ** 2, axis=1))

    def _assign_clusters(self, X):
        distances = np.array([self._euclidean_distance(X, c) for c in self.centroids])
        return np.argmin(distances, axis=0)

    def _update_centroids(self, X, labels):
        new_centroids = []
        for k in range(self.k):
            cluster_points = X[labels == k]
            if len(cluster_points) == 0:
                new_centroids.append(self.centroids[k])
            else:
                new_centroids.append(cluster_points.mean(axis=0))
        return np.array(new_centroids)

    def _compute_inertia(self, X, labels):
        total = 0.0
        for k in range(self.k):
            pts = X[labels == k]
            if len(pts) > 0:
                total += np.sum((pts - self.centroids[k]) ** 2)
        return total

    def fit(self, X):
        np.random.seed(self.random_state)
        idx = np.random.choice(len(X), self.k, replace=False)
        self.centroids = X[idx].copy()

        for _ in range(self.max_iters):
            labels = self._assign_clusters(X)
            new_centroids = self._update_centroids(X, labels)
            shift = np.max(np.linalg.norm(new_centroids - self.centroids, axis=1))
            self.centroid_shift_history.append(round(float(shift), 6))
            self.centroids = new_centroids
            self.labels = labels
            self.inertia_history.append(round(self._compute_inertia(X, labels), 4))
            if shift < self.tol:
                break
        return self

    def predict(self, X):
        return self._assign_clusters(X)

    @property
    def inertia(self):
        return self.inertia_history[-1] if self.inertia_history else None
