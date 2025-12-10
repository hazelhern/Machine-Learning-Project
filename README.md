# Product Performance Analysis

**Students:** Hazel Hernandez, Bryan Borge  
**Course:** Artificial Intelligence  
**Date:** December 10, 2025  

## Overview
This project analyzes supermarket product sales data to identify product
groupings using K-means clustering and to predict product profitability 
using regression models. The goal is to support data-driven business
decisions regarding pricing, promotion, and product placement.

## Dataset
- File: `data/product_sales.csv`
- 200 products with features including price, cost, units sold, promotion frequency,
  shelf level, and profit.

## Project Structure
Machine-Learning/
├── data/
│ └── product_sales.csv
├── src/
│ ├── main.py
│ ├── preprocessing.py
│ ├── kmeans.py
│ ├── regression.py
│ └── visualization.py
├── results/
│ ├── elbow_curve.png
│ ├── clusters_scatter.png
│ ├── actual_vs_pred_linear.png
│ ├── actual_vs_pred_poly2.png
│ ├── cluster_summary.csv
│ └── metrics.csv
├── README.md
└── requirements.txt


## Data Preprocessing
- Missing values identified and handled:
  - Categorical: mode imputation
  - Numerical: median imputation
- Outliers detected using IQR (k = 1.5) and capped at threshold values
- Numerical features standardized (Z-score) for clustering

## K-means Clustering (From Scratch)
- Implemented manually using NumPy (no sklearn KMeans)
- Distance metric: Euclidean
- Optimal number of clusters determined using the elbow method
- Cluster summaries saved to `results/cluster_summary.csv`

## Regression Models
- Linear Regression
- Polynomial Regression (degree = 2)
- Train/Test split: 70% / 30%
- Evaluation metrics:
  - Mean Squared Error (MSE)
  - Mean Absolute Error (MAE)
- Metrics and plots saved in the `results/` folder

## Results
- Clustering revealed distinct product groups based on pricing, sales volume, and promotions
- Regression models successfully predicted profit, with polynomial regression achieving
  lower error than linear regression
- Visualizations support interpretation and comparison of models

## How to Run
```bash
pip install -r requirements.txt
python src/main.py
