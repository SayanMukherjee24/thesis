# Multimodal Medical AI Framework: Cross-Modal Fusion & Multi-Agent Consensus Debate

An advanced, parameter-efficient multimodal medical AI framework for automated chest radiograph diagnosis. This framework implements a hierarchical cross-attention bridge (HCAB) between **Vision Mamba** (for visual feature extraction) and **ClinicalBERT** (for radiology text processing), optimized via a **Graph Neural Network (GNN)** multi-agent debate system and a **Genetic Algorithm** parameter optimizer.

## 🚀 Key Features & Architecture

```mermaid
graph TD
    A[Chest X-Ray Image] -->|Vision Mamba| B(Image Patches & CLS Token)
    C[Radiology Report Text] -->|ClinicalBERT + LoRA| D(Text Tokens & CLS Token)
    B & D -->|Level 1: Global CLS Alignment| E[Hierarchical Cross-Attention Bridge - HCAB]
    B & D -->|Level 2 & 3: Patch & Token Attention| E
    E -->|Modality Projection| F[Vision Agent & Text Agent]
    F -->|Confidence/Uncertainty Vectors| G[GNN Consensus Debate Layer]
    G -->|Dynamic Arbitration| H[Final Diagnostic Logits]
    I[Genetic Algorithm] -.->|Weight Optimization| G
```

1. **Vision Mamba Encoder (`vision_mamba_encoder.py`)**: 
   A 2D Vision Mamba module designed for medical imaging. Bypasses quadratic complexity of traditional Transformers, retaining local spatial context while capturing global features.
2. **Clinical Text Encoder (`text_encoder.py`)**: 
   Leverages `Bio_ClinicalBERT` with **LoRA (Low-Rank Adaptation)**. Restricts trainable parameters to just `0.27%` (294k parameters) for highly efficient local adaptation.
3. **Hierarchical Cross-Attention Bridge - HCAB (`hcab.py`)**: 
   Fuses visual and textual tokens at three hierarchical levels:
   * *Level 1 (Global)*: Bilinear projection aligning global CLS vectors.
   * *Level 2 (Patch)*: Image patch queries attending to text tokens.
   * *Level 3 (Token)*: Text token queries attending to image patches.
4. **Multi-Agent GNN Debate Layer (`multi_agent_gnn.py`)**: 
   Constructs a node-based message passing graph where agents (Vision, Text) communicate using GATv2 attention. Detects clinical conflicts and runs an evidence-based debate to calculate dynamic trust weights.
5. **Genetic Parameter Optimizer (`genetic_optimizer.py`)**: 
   Evolutionary search utilizing `DEAP` to optimize routing thresholds and trust weights for GNN arbitration.

---

## 📁 Repository Structure

```
thesis/
├── data/
│   └── iu-cxr/                 # Dataset directory (Images, Reports, Preprocessed CSV)
├── outputs/
│   └── ablations/              # Ablation logs, summary Excel, and chart visualization
├── shared/
│   ├── models/
│   │   ├── vision_mamba_encoder.py
│   │   ├── text_encoder.py
│   │   ├── hcab.py
│   │   └── multimodal_model.py # Combined Model
│   ├── dataset_loader.py       # Custom PyTorch Dataloader
│   ├── preprocess_iu_cxr.py    # Report text parser and labeller
│   ├── train.py                # Full training pipeline
│   ├── verify_week3.py         # GNN and GA verification script
│   ├── ablation_runner.py      # Week 4 Ablation test setup
│   └── log_analyzer.py         # Week 4 excel summary & plotting script
└── part3_multi_agent/
    └── communication/
        └── multi_agent_gnn.py  # Graph Neural Network debate module
```

---

## 🛠️ Setup & Local Verification

### 1. Environment Setup
```bash
# Clone the repository
git clone https://github.com/SayanMukherjee24/thesis.git
cd thesis

# Set up virtual environment and install dependencies
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Preprocess Dataset
Make sure your IU-CXR raw reports and images are in `data/iu-cxr/` and run:
```bash
python shared/preprocess_iu_cxr.py
```

### 3. Verify Week 3 (GNN & GA Optimizer)
```bash
python shared/verify_week3.py
```

### 4. Verify Week 4 (Ablation Configuration & Plotting)
```bash
python shared/ablation_runner.py
python shared/log_analyzer.py
```
This generates the comparative bar charts and data sheets inside `outputs/ablations/`.

---

## 📈 Ablation Benchmarks (Validation Results)
The framework supports benchmarking against 4 major pipeline configurations:
* **Full Pipeline**: Vision Mamba + ClinicalBERT + HCAB (Best performance/resolution)
* **No-HCAB**: Simple concatenation baseline
* **Vision-Only**: Standard image classification baseline
* **No-Mamba**: Standard CNN + Transformer baseline
