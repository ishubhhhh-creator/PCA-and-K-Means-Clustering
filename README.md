# PCA and K-Means From Scratch

A Python implementation of **Principal Component Analysis (PCA)** and **K-Means Clustering** from scratch using only **NumPy** and **Matplotlib**.

## Features

* PCA implemented from scratch
* K-Means implemented from scratch
* Automatic data centering
* Covariance matrix computation
* Eigenvalue & eigenvector decomposition
* Explained variance ratio
* Automatic Elbow Method for selecting the optimal number of clusters
* Cluster visualization using Matplotlib

## Workflow

```
Dataset
   ↓
Center Data
   ↓
Covariance Matrix
   ↓
Eigenvalues & Eigenvectors
   ↓
PCA Projection
   ↓
K-Means Clustering
   ↓
Automatic Elbow Detection
   ↓
Cluster Visualization
```

## Technologies Used

* Python
* NumPy
* Matplotlib

## How to Run

```bash
pip install numpy matplotlib
python pca_kmeans_from_scratch_auto_elbow.py
```

## Output

The program displays:

* Explained variance ratio
* Elbow curve
* Automatically selected optimal K
* Final clustered dataset with centroids

## Future Improvements

* K-Means++ initialization
* Feature standardization
* Real-world datasets
* Silhouette Score
* Interactive visualizations

## Learning Outcomes

This project helped me understand the mathematics and implementation of PCA, covariance matrices, eigenvalues, eigenvectors, dimensionality reduction, K-Means clustering, and the Elbow Method by implementing them from scratch.
