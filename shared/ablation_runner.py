"""
Ablation Runner Framework
Automates running different ablation configurations to prove the effectiveness
of individual components (e.g., training with/without HCAB, Mamba, or Text).
Outputs configurations to be run during full GPU training.
"""

import os
import sys
import subprocess

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Define the configurations we want to ablate
# Key: Name of ablation test
# Value: Dict of overridden hyperparameters or components
ABLATION_CONFIGS = {
    "Full_Pipeline": {
        "mamba_depth": 4,
        "use_hcab": True,
        "use_text": True
    },
    "No_HCAB_Fusion": {
        "mamba_depth": 4,
        "use_hcab": False, # baseline concatenation
        "use_text": True
    },
    "No_Text_Modality": {
        "mamba_depth": 4,
        "use_hcab": False,
        "use_text": False # Vision-only baseline
    },
    "No_Mamba_Vision": {
        "mamba_depth": 0, # ResNet baseline equivalent
        "use_hcab": True,
        "use_text": True
    }
}

def generate_ablation_plan():
    """Generates shell commands and outputs configuration matrices for training."""
    print("="*60)
    print("  M.Tech Thesis: Week 4 - Ablation Study Configuration")
    print("="*60 + "\n")
    
    print("[1/2] Generating ablation pipeline configs:")
    for name, config in ABLATION_CONFIGS.items():
        print(f"  Configuration: {name:<20}")
        print(f"    - Mamba layers:   {config['mamba_depth']}")
        print(f"    - HCAB Active:    {config['use_hcab']}")
        print(f"    - Text Active:    {config['use_text']}")
        print()
        
    print("[2/2] Local script validation:")
    # Confirm output directory exists
    os.makedirs("outputs/ablations", exist_ok=True)
    print("  - Created directory: outputs/ablations/")
    print("  - Ready for parallel GPU sweeps in Week 4!")
    print("\n[SUCCESS] Ablation configurations generated and mapped.")

if __name__ == "__main__":
    generate_ablation_plan()
