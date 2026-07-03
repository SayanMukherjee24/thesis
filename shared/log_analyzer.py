"""
Log Analyzer & Graph Plotter
Summarizes training/ablation run statistics and exports them to structured Excel files.
Also plots validation metrics graphs. Can run locally on CPU.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt

def generate_mock_ablation_results():
    """Generates sample results directory to test log writing/plotting."""
    os.makedirs("outputs/ablations", exist_ok=True)
    
    # Mock data representing validation AUC scores across the 4 configurations
    data = {
        "Configuration": ["Full_Pipeline (Mamba + HCAB)", "No_HCAB (Concat)", "Vision_Only (No Text)", "No_Mamba (CNN Baseline)"],
        "Cardiomegaly_AUC": [0.89, 0.81, 0.76, 0.83],
        "Consolidation_AUC": [0.86, 0.79, 0.71, 0.80],
        "Infiltration_AUC": [0.84, 0.78, 0.70, 0.77],
        "Pneumonia_AUC": [0.91, 0.82, 0.75, 0.84],
        "Effusion_AUC": [0.88, 0.80, 0.74, 0.82],
        "Pneumothorax_AUC": [0.93, 0.85, 0.79, 0.87],
        "Edema_AUC": [0.87, 0.79, 0.73, 0.81]
    }
    
    df = pd.DataFrame(data)
    # Compute mean AUC
    df["Mean_AUC"] = df.iloc[:, 1:].mean(axis=1)
    
    excel_path = "outputs/ablations/ablation_summary.xlsx"
    df.to_excel(excel_path, index=False)
    print(f"[LogAnalyzer] Exported summary statistics to: {excel_path}")
    return df

def plot_ablation_graph(df):
    """Generates comparative bar chart comparing the ablation runs."""
    plt.figure(figsize=(10, 6))
    
    # Plot Mean AUC comparison
    colors = ['#10b981', '#3b82f6', '#ef4444', '#8b5cf6'] # Accent colors matching your dashboard
    bars = plt.bar(df["Configuration"], df["Mean_AUC"], color=colors, width=0.5)
    
    plt.title("Ablation Study: Mean AUC Comparison Across Architectures", fontsize=14, fontweight='bold', pad=15)
    plt.ylabel("Mean AUC (Validation Set)", fontsize=12)
    plt.ylim(0.5, 1.0)
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    
    # Annotate heights on top of the bars
    for bar in bars:
        height = bar.get_height()
        plt.annotate(f'{height:.4f}',
                     xy=(bar.get_x() + bar.get_width() / 2, height),
                     xytext=(0, 3),  # 3 points vertical offset
                     textcoords="offset points",
                     ha='center', va='bottom', fontsize=10, fontweight='bold')
                     
    plt.tight_layout()
    graph_path = "outputs/ablations/ablation_chart.png"
    plt.savefig(graph_path, dpi=300)
    plt.close()
    print(f"[LogAnalyzer] Rendered comparative performance plot to: {graph_path}")

def main():
    print("="*60)
    print("  M.Tech Thesis: Week 4 - Logging & Plotting Engine")
    print("="*60 + "\n")
    df = generate_mock_ablation_results()
    plot_ablation_graph(df)
    print("\n[SUCCESS] Logging & Plotting pipeline verified successfully locally!")

if __name__ == "__main__":
    main()
