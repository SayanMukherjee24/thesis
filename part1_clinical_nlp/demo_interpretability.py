import sys
from pathlib import Path
import torch
from transformers import AutoTokenizer

# Add the parent directory to sys.path so we can import our custom modules
sys.path.append(str(Path(__file__).resolve().parents[2]))

from part1_clinical_nlp.models.clinical_nlp_model import LightweightClinicalNLP
from part1_clinical_nlp.interpretability.integrated_gradients import ClinicalInterpretabilityModule

def main():
    print("🚀 Initializing Demo for Part 1 Interpretability...")
    
    # 1. Load the tokenizer and our custom model architecture
    # Note: Because we haven't trained this on MIMIC yet, the weights are just the 
    # base Bio_ClinicalBERT weights + randomly initialized classification head.
    # The attribution results will be mathematically correct, but semantically random for now.
    model_name = "emilyalsentzer/Bio_ClinicalBERT"
    print(f"Loading tokenizer: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    print("Loading model architecture (LightweightClinicalNLP)...")
    # Initialize our model (this automatically applies LoRA)
    model = LightweightClinicalNLP(model_name=model_name)
    model.eval()
    
    # 2. Initialize the Interpretability Module
    print("Setting up Integrated Gradients Explainer...")
    interp_module = ClinicalInterpretabilityModule(model, tokenizer)
    
    # 3. Create a fake radiology report
    sample_report = (
        "FINDINGS: The lungs are clear bilaterally. There is no focal consolidation, "
        "pleural effusion, or pneumothorax. The cardiomediastinal silhouette is enlarged, "
        "suggesting cardiomegaly. "
        "IMPRESSION: Mild cardiomegaly. No acute pulmonary disease."
    )
    
    print("\n📝 Input Report:")
    print("-" * 50)
    print(sample_report)
    print("-" * 50)
    
    # 4. Generate interpretability scores
    # We will simulate the explanation for index 2 ("Cardiomegaly") and index 7 ("Pneumonia")
    # even though it hasn't learned them properly yet, it will highlight tokens!
    print("\n🔍 Running attribution analysis...")
    
    results = []
    for target_idx, disease_name in [(2, "Cardiomegaly"), (7, "Pneumonia")]:
        print(f"  -> Analyzing token importance for: {disease_name}")
        result = interp_module.compute_token_attributions(
            text=sample_report, 
            label_idx=target_idx, 
            n_steps=20  # Keep steps low for fast demo execution
        )
        results.append(result)
        
    # 5. Generate HTML Report
    output_html = str(Path(__file__).resolve().parent / "demo_report.html")
    print(f"\n📄 Generating HTML Interpretability Report...")
    interp_module.generate_html_report(sample_report, results, output_path=output_html)
    
    print(f"\n✅ Demo complete! Open this file in your browser to see the result:")
    print(f"   {output_html}")

if __name__ == "__main__":
    main()
