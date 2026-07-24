# PCA-and-K-Means-Clustering
# Data Clustering & Dimensionality Reduction Tool

A high-performance C++ implementation of machine learning fundamentals, built entirely from scratch without relying on external third-party math libraries like Eigen or OpenCV. 

## Features
* **Custom Matrix Engine (`Matrix`):** Implements core linear algebra routines including matrix transposition, multiplication, and robust CSV file ingestion.
* **Principal Component Analysis (`PCA`):** Performs feature extraction, centering, covariance calculation, and eigen-decomposition estimation using power iteration to project high-dimensional data down to lower target axes.
* **K-Means Clustering (`KMeans`):** Custom unsupervised clustering engine featuring random centroid initialization, Euclidean distance convergence mapping, and iterative cluster assignment.

## Tech Stack
* **Language:** C++17
* **Build System:** CMake

## Project Architecture
```text
PCA-and-K-Means-Clustering/
│
├── include/
│   ├── Matrix.hpp
│   ├── PCA.hpp
│   └── KMeans.hpp
│
├── src/
│   ├── Matrix.cpp
│   ├── PCA.cpp
│   ├── KMeans.cpp
│   └── main.cpp
│
├── data/
│   └── input_dataset.csv
│
├── CMakeLists.txt
└── README.md
