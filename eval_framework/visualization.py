import os
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from typing import List, Dict, Any

# Use standard professional styling
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_context("talk")
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "figure.titlesize": 16,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
})

def plot_accuracy_bar_chart(
    models: List[str],
    accuracies: List[float],
    ci_lows: List[float],
    ci_highs: List[float],
    save_path: str
) -> None:
    """Generate high-DPI bar chart comparing accuracies with bootstrap CIs."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.figure(figsize=(10, 6))
    
    # Sort models by accuracy
    data = pd.DataFrame({
        "Model": [m.split("/")[-1] for m in models],
        "Accuracy": accuracies,
        "CI_Low": ci_lows,
        "CI_High": ci_highs
    }).sort_values(by="Accuracy", ascending=False)

    yerr_low = data["Accuracy"] - data["CI_Low"]
    yerr_high = data["CI_High"] - data["Accuracy"]
    yerr = np.vstack([yerr_low, yerr_high])

    colors = sns.color_palette("muted", n_colors=len(models))
    bars = plt.bar(
        data["Model"], data["Accuracy"], yerr=yerr, capsize=6,
        color=colors, edgecolor='none', alpha=0.9,
        error_kw={'ecolor': 'dimgray', 'lw': 1.5}
    )
    
    # Annotate bar values
    for bar in bars:
        yval = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width()/2.0, yval + 0.01,
            f"{yval:.1%}", ha='center', va='bottom',
            fontsize=10, fontweight='semibold'
        )

    plt.ylabel("Accuracy", fontweight="bold")
    plt.title("Model Accuracy Comparison (with 95% Bootstrap CIs)", pad=20, fontweight="bold")
    plt.ylim(0, 1.05)
    plt.xticks(rotation=15, ha='right')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

def plot_model_ranking(
    models: List[str],
    accuracies: List[float],
    ci_lows: List[float],
    ci_highs: List[float],
    save_path: str
) -> None:
    """Generate dot plot ranking models with horizontal error bars for CIs."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.figure(figsize=(10, 6))
    
    data = pd.DataFrame({
        "Model": [m.split("/")[-1] for m in models],
        "Accuracy": accuracies,
        "CI_Low": ci_lows,
        "CI_High": ci_highs
    }).sort_values(by="Accuracy", ascending=True)

    yerr_low = data["Accuracy"] - data["CI_Low"]
    yerr_high = data["CI_High"] - data["Accuracy"]
    yerr = np.vstack([yerr_low, yerr_high])

    plt.errorbar(
        data["Accuracy"], data["Model"], xerr=yerr,
        fmt='o', color='royalblue', ecolor='gray',
        elinewidth=2, capsize=5, mfc='darkblue', ms=8, mew=1.5
    )

    plt.xlabel("Accuracy", fontweight="bold")
    plt.title("Model Performance Ranking", pad=20, fontweight="bold")
    plt.xlim(max(0.0, min(ci_lows) - 0.05), min(1.0, max(ci_highs) + 0.05))
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

def plot_confusion_matrix_heatmap(
    cm_dict: Dict[str, Dict[str, int]],
    labels: List[str],
    model_name: str,
    save_path: str
) -> None:
    """Generate confusion matrix heatmap for a given model."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # Clean labels to prevent Matplotlib TeX parsing errors on mathematical symbols
    cleaned_labels = [str(lbl).replace("\\", "/") for lbl in labels]
    
    n = len(labels)
    cm_arr = np.zeros((n, n), dtype=int)
    for i, row_lbl in enumerate(labels):
        for j, col_lbl in enumerate(labels):
            cm_arr[i, j] = cm_dict.get(row_lbl, {}).get(col_lbl, 0)
            
    df_cm = pd.DataFrame(cm_arr, index=cleaned_labels, columns=cleaned_labels)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        df_cm, annot=True, fmt="d", cmap="Blues", cbar=True,
        linewidths=.5, square=True
    )
    plt.ylabel("Gold Label", fontweight="bold")
    plt.xlabel("Predicted Label", fontweight="bold")
    plt.title(f"Confusion Matrix - {model_name.split('/')[-1]}", pad=20, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_radar_chart(
    categories: List[str],
    model_category_accuracies: Dict[str, List[float]],
    save_path: str
) -> None:
    """Generate a polar radar chart comparing models across categories (min 3 categories)."""
    if not categories or len(categories) < 3:
        return
        
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    num_vars = len(categories)
    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
    angles += angles[:1]
    
    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    plt.xticks(angles[:-1], categories, color='grey', size=11)
    
    ax.set_rlabel_position(0)
    plt.yticks([0.2, 0.4, 0.6, 0.8, 1.0], ["20%", "40%", "60%", "80%", "100%"], color="grey", size=8)
    plt.ylim(0, 1.0)
    
    colors = sns.color_palette("Set2", n_colors=len(model_category_accuracies))
    
    for i, (model, values) in enumerate(model_category_accuracies.items()):
        val_closed = values + values[:1]
        model_short = model.split("/")[-1]
        
        ax.plot(angles, val_closed, color=colors[i], linewidth=2, linestyle='solid', label=model_short)
        ax.fill(angles, val_closed, color=colors[i], alpha=0.1)
        
    plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
    plt.title("Performance Profile Across Task Categories", pad=30, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
