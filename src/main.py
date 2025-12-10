from preprocessing import preprocess_pipeline, load_data
from kmeans import compute_wcss_for_ks, plot_elbow, Kmeans, describe_clusters, cluster_analysis
from regression import train_and_evaluate
from visualization import plot_actual_vs_pred, save_metrics_table
import numpy as np
import os
import pandas as pd

os.makedirs('results', exist_ok=True)

def main():
    # Preprocess
    df_raw, df_norm, scaler, missing_summary, outlier_mask = preprocess_pipeline('data/product_sales.csv')
    print("Missing summary:\n", missing_summary)
    # K-means: choose features for clustering (scaled)
    features_for_clustering = ['price','cost','units_sold','promotion_frequency','shelf_level']
    X_scaled = df_norm[features_for_clustering].values
    ks, wcss = compute_wcss_for_ks(X_scaled, ks=list(range(2,9)), init='kmeans++')
    plot_elbow(ks, wcss, outpath='results/elbow_curve.png')
    # Pick k by elbow — for automation pick k=3 (common) — but recommend checking elbow plot
    chosen_k = 3
    km = Kmeans(n_clusters=chosen_k, init='kmeans++', random_state=42)
    km.fit(X_scaled)
    labels = km.labels_
    # Attach labels and describe clusters
    cluster_summary = describe_clusters(df_raw, labels)
    cluster_summary.to_csv('results/cluster_summary.csv', index=False)
    # For visualization choose price vs units_sold (unscaled)
    cluster_analysis(df_raw.assign(cluster=labels), X_scaled, labels, km.centroids, ['price','units_sold'], outpath='results/clusters_scatter.png')
    # Regression: predict profit
    reg_results = train_and_evaluate(df_raw, target='profit', test_size=0.3)
    # Save metrics
    metrics = {
        'linear': reg_results['linear'],
        'polynomial_deg2': reg_results['polynomial_deg2']
    }
    save_metrics_table(metrics, outpath='results/metrics.csv')
    plot_actual_vs_pred(metrics['linear']['y_true'], metrics['linear']['y_pred'], outpath='results/actual_vs_pred_linear.png')
    plot_actual_vs_pred(metrics['polynomial_deg2']['y_true'], metrics['polynomial_deg2']['y_pred'], outpath='results/actual_vs_pred_poly2.png')
    print("Done. Results in /results")
    print(cluster_summary)
    print("Linear MSE, MAE:", metrics['linear']['mse'], metrics['linear']['mae'])
    print("Poly2 MSE, MAE:", metrics['polynomial_deg2']['mse'], metrics['polynomial_deg2']['mae'])

if __name__ == "__main__":
    main()
