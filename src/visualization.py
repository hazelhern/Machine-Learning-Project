import matplotlib.pyplot as plt
import numpy as np

def plot_actual_vs_pred(y_true, y_pred, outpath='results/actual_vs_pred.png'):
    plt.figure(figsize=(6,6))
    plt.scatter(y_true, y_pred, alpha=0.6)
    m = min(min(y_true), min(y_pred))
    M = max(max(y_true), max(y_pred))
    plt.plot([m,M], [m,M], 'k--', linewidth=1)
    plt.xlabel('Actual')
    plt.ylabel('Predicted')
    plt.title('Actual vs Predicted')
    plt.savefig(outpath, dpi=150)
    plt.close()

def save_metrics_table(metrics_dict, outpath='results/metrics.csv'):
    import pandas as pd
    rows = []
    for name, d in metrics_dict.items():
        rows.append({'model': name, 'mse': d['mse'], 'mae': d['mae']})
    pd.DataFrame(rows).to_csv(outpath, index=False)
