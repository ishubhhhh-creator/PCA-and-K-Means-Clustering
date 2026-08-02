
import numpy as np
import matplotlib.pyplot as plt


class PCAFromScratch:
    def __init__(self, n_components=2):
        self.n_components = n_components
        self.mean = None
        self.components = None
        self.explained_variance_ratio = None
        self.eigenvalues = None

    def fit(self, X):
        self.mean = np.mean(X, axis=0)
        X_centered = X - self.mean

        cov_matrix = np.cov(X_centered, rowvar=False)

        eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)

        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]

        self.eigenvalues = eigenvalues
        self.components = eigenvectors[:, :self.n_components]
        self.explained_variance_ratio = (
            eigenvalues[:self.n_components] / np.sum(eigenvalues)
        )
        return self

    def transform(self, X):
        X_centered = X - self.mean
        return np.dot(X_centered, self.components)

    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)


class KMeansFromScratch:
    def __init__(self, k=4, max_iters=100, tol=1e-4, random_state=42):
        self.k = k
        self.max_iters = max_iters
        self.tol = tol
        self.random_state = random_state
        self.centroids = None
        self.labels = None
        self.inertia_ = 0.0

    def fit(self, X):
        np.random.seed(self.random_state)

        idx = np.random.choice(len(X), self.k, replace=False)
        self.centroids = X[idx].copy()

        for _ in range(self.max_iters):
            distances = np.linalg.norm(
                X[:, np.newaxis] - self.centroids,
                axis=2
            )

            self.labels = np.argmin(distances, axis=1)

            old = self.centroids.copy()

            for i in range(self.k):
                pts = X[self.labels == i]

                if len(pts) == 0:
                    self.centroids[i] = X[np.random.randint(len(X))]
                else:
                    self.centroids[i] = np.mean(pts, axis=0)

            if np.linalg.norm(self.centroids - old) < self.tol:
                break

        self.inertia_ = 0.0
        for i in range(self.k):
            pts = X[self.labels == i]
            if len(pts):
                self.inertia_ += np.sum((pts - self.centroids[i]) ** 2)

        return self




def find_elbow_point(k_values, wcss):
    k_values = np.array(k_values)
    wcss = np.array(wcss)

    start = np.array([k_values[0], wcss[0]], dtype=float)
    end = np.array([k_values[-1], wcss[-1]], dtype=float)

    line = end - start
    line = line / np.linalg.norm(line)

    distances = []
    for k, val in zip(k_values, wcss):
        point = np.array([k, val], dtype=float)
        vec = point - start
        projection = np.dot(vec, line) * line
        perpendicular = vec - projection
        distances.append(np.linalg.norm(perpendicular))

    return int(k_values[np.argmax(distances)])


def main():
    np.random.seed(42)
    X = np.random.rand(500, 10) * 100

    pca = PCAFromScratch(n_components=2)
    X_reduced = pca.fit_transform(X)

    print("Explained Variance Ratio:", pca.explained_variance_ratio)
    print("Total Explained Variance:",
          np.sum(pca.explained_variance_ratio))

    ks = range(1, 10)
    wcss = []

    for k in ks:
        model = KMeansFromScratch(k=k)
        model.fit(X_reduced)
        wcss.append(model.inertia_)

    optimal_k = find_elbow_point(ks, wcss)
    print('Automatically Selected K:', optimal_k)
    final_model = KMeansFromScratch(k=optimal_k)
    final_model.fit(X_reduced)

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(ks, wcss, "bo-")
    plt.scatter(optimal_k, wcss[optimal_k-1], c="red", marker="X", s=180, label=f"Chosen K={optimal_k}")
    plt.legend()
    plt.title("Elbow Method")
    plt.xlabel("K")
    plt.ylabel("WCSS")
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.scatter(
        X_reduced[:, 0],
        X_reduced[:, 1],
        c=final_model.labels,
        cmap="viridis",
        alpha=0.7
    )

    plt.scatter(
        final_model.centroids[:, 0],
        final_model.centroids[:, 1],
        marker="X",
        s=220,
        c="red",
        label="Centroids"
    )

    plt.title(f"PCA + K-Means (K={optimal_k})")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
