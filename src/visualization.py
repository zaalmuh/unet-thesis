"""
Visualization utilities for breast ultrasound lesion segmentation.

Functions:
  - plot_predictions      : grid of image / ground-truth / prediction
  - plot_training_history : loss and binary accuracy curves
  - plot_metric_bars      : bar chart with error bars (JSI / DSC per model)
  - plot_correlation_heatmap : Pearson r heatmap with significance annotation
  - plot_benign_malignant : grouped bars for benign vs malignant results
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# ---------------------------------------------------------------------------
# Prediction grid
# ---------------------------------------------------------------------------

def plot_predictions(
    model,
    X: np.ndarray,
    y: np.ndarray,
    indices: list = None,
    model_name: str = 'Model',
    save_path: str = None,
):
    """Visualise segmentation results: Image | Ground Truth | Prediction.

    Args:
        model      : Trained Keras model.
        X          : Images, shape (N, H, W, C).
        y          : Ground truth masks, shape (N, H, W, 1).
        indices    : List of sample indices to display. Defaults to first 5.
        model_name : Title prefix.
        save_path  : Optional path to save the figure (PDF/PNG/SVG).
    """
    if indices is None:
        indices = list(range(min(5, X.shape[0])))

    fig, axes = plt.subplots(len(indices), 3, figsize=(10, 4 * len(indices)))
    if len(indices) == 1:
        axes = [axes]

    for row, idx in enumerate(indices):
        pred = model.predict(np.expand_dims(X[idx], 0), verbose=0)[0]
        axes[row][0].imshow(X[idx].squeeze(), cmap='gray')
        axes[row][0].set_title('Image')
        axes[row][1].imshow(y[idx].squeeze(), cmap='gray')
        axes[row][1].set_title('Ground Truth')
        axes[row][2].imshow(pred.squeeze(), cmap='gray')
        axes[row][2].set_title('Prediction')
        for ax in axes[row]:
            ax.axis('off')

    fig.suptitle(f'Segmentation Results — {model_name}', fontsize=14)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
    plt.show()


# ---------------------------------------------------------------------------
# Training curves
# ---------------------------------------------------------------------------

def plot_training_history(history, title: str = 'Training History', save_path: str = None):
    """Plot loss and binary accuracy curves from a Keras History object.

    Args:
        history   : keras.callbacks.History object (or dict with same keys).
        title     : Figure title.
        save_path : Optional save path.
    """
    h = history.history if hasattr(history, 'history') else history
    epochs = range(1, len(h['loss']) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(epochs, h['loss'],            label='Train loss')
    ax1.plot(epochs, h['val_loss'],        label='Val loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Loss')
    ax1.legend()

    ax2.plot(epochs, h['binary_accuracy'],     label='Train accuracy')
    ax2.plot(epochs, h['val_binary_accuracy'], label='Val accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Binary Accuracy')
    ax2.set_title('Accuracy')
    ax2.legend()

    fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
    plt.show()


# ---------------------------------------------------------------------------
# Metric bar chart
# ---------------------------------------------------------------------------

def plot_metric_bars(
    means: dict,
    stds: dict,
    metric_name: str = 'JSI (%)',
    title: str = 'Model Comparison',
    figsize: tuple = (12, 6),
    save_path: str = None,
):
    """Bar chart with error bars comparing models on a single metric.

    Args:
        means      : {model_label: mean_value} (values in %).
        stds       : {model_label: std_value}  (values in %).
        metric_name: y-axis label.
        title      : Chart title.
        figsize    : Matplotlib figure size.
        save_path  : Optional save path.

    Example::
        plot_metric_bars(
            means={'U-Net': 72.4, 'UNet++': 76.1, 'UResNet': 78.5},
            stds  ={'U-Net': 17.1, 'UNet++': 17.9, 'UResNet': 18.1},
            metric_name='JSI (%)',
        )
    """
    labels = list(means.keys())
    mean_vals = [means[k] for k in labels]
    std_vals  = [stds[k]  for k in labels]
    x = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=figsize)
    bars = ax.bar(x, mean_vals, yerr=std_vals, capsize=5, width=0.5, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, ha='center', fontsize=11)
    ax.set_ylabel(metric_name, fontsize=12)
    ax.set_xlabel('Model', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.set_ylim(0, max(mean_vals) * 1.25)
    ax.grid(axis='y', zorder=0, alpha=0.4)

    for bar, mean, std in zip(bars, mean_vals, std_vals):
        ax.annotate(
            f'{mean:.2f} ± {std:.2f}',
            (bar.get_x() + bar.get_width() / 2., bar.get_height()),
            ha='center', va='bottom',
            xytext=(0, 4), textcoords='offset points',
            fontsize=10,
        )

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
    plt.show()


# ---------------------------------------------------------------------------
# Pearson correlation heatmap
# ---------------------------------------------------------------------------

def plot_correlation_heatmap(
    corr_df,
    pvalue_df=None,
    title: str = 'Pearson Correlation Heatmap',
    figsize: tuple = (20, 5),
    save_path: str = None,
):
    """Seaborn heatmap annotated with Pearson r and p-value significance.

    Args:
        corr_df   : DataFrame of correlation coefficients (rows=metrics, cols=features).
        pvalue_df : DataFrame of p-values (same shape). If provided, cells are
                    annotated with 'p<0.05' or 'p>0.05'.
        title     : Figure title.
        figsize   : Figure size.
        save_path : Optional save path.
    """
    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(corr_df, cmap='coolwarm', ax=ax,
                cbar_kws={'label': 'Pearson r'})

    for i, row in enumerate(corr_df.index):
        for j, col in enumerate(corr_df.columns):
            r_val = corr_df.iloc[i, j]
            ax.text(j + 0.5, i + 0.40, f'r={r_val:.3f}',
                    ha='center', va='center', fontsize=9)
            if pvalue_df is not None:
                p_val = pvalue_df.iloc[i, j]
                sig   = 'p<0.05' if p_val < 0.05 else 'p>0.05'
                color = 'white' if abs(r_val) > 0.5 else 'black'
                ax.text(j + 0.5, i + 0.65, sig,
                        ha='center', va='center', fontsize=8, color=color)

    ax.set_title(title, fontsize=13)
    ax.set_ylabel('Segmentation Metric', fontsize=11)
    ax.set_xlabel('Lesion Feature', fontsize=11)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
    plt.show()


# ---------------------------------------------------------------------------
# Benign vs malignant comparison
# ---------------------------------------------------------------------------

def plot_benign_malignant(
    data: dict,
    metric_name: str = 'JSI (%)',
    title: str = 'Benign vs Malignant Segmentation Performance',
    figsize: tuple = (12, 5),
    save_path: str = None,
):
    """Grouped bar chart comparing benign and malignant segmentation per model.

    Args:
        data : {model_label: {'benign': (mean, std), 'malignant': (mean, std)}}
        metric_name: y-axis label.

    Example::
        plot_benign_malignant({
            'U-Net':   {'benign': (74.0, 16.5), 'malignant': (70.9, 17.6)},
            'UNet++':  {'benign': (78.4, 16.0), 'malignant': (74.0, 16.9)},
            'UResNet': {'benign': (81.6, 15.8), 'malignant': (75.9, 16.8)},
        })
    """
    labels  = list(data.keys())
    n = len(labels)
    x = np.arange(n)
    w = 0.35

    benign_m    = [data[k]['benign'][0]    for k in labels]
    benign_s    = [data[k]['benign'][1]    for k in labels]
    malignant_m = [data[k]['malignant'][0] for k in labels]
    malignant_s = [data[k]['malignant'][1] for k in labels]

    fig, ax = plt.subplots(figsize=figsize)
    b1 = ax.bar(x - w / 2, benign_m,    w, yerr=benign_s,    capsize=4, label='Benign')
    b2 = ax.bar(x + w / 2, malignant_m, w, yerr=malignant_s, capsize=4, label='Malignant')

    for bars in (b1, b2):
        for bar in bars:
            ax.annotate(
                f'{bar.get_height():.1f}',
                (bar.get_x() + bar.get_width() / 2., bar.get_height()),
                ha='center', va='bottom',
                xytext=(0, 3), textcoords='offset points', fontsize=9,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel(metric_name, fontsize=12)
    ax.set_xlabel('Model', fontsize=12)
    ax.set_title(title, fontsize=13)
    ax.legend()
    ax.set_ylim(0, max(benign_m + malignant_m) * 1.25)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
    plt.show()
