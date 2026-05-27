"""
Part 1 — Interpretability Module
Implements token-level Integrated Gradients + SHAP for clinical NLP.
Produces highlight maps: which phrases drove which disease prediction.
"""
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from captum.attr import IntegratedGradients, LayerIntegratedGradients
from transformers import AutoTokenizer
from typing import List, Optional
from pathlib import Path


CHEXPERT_LABELS = [
    "No Finding", "Enlarged Cardiomediastinum", "Cardiomegaly",
    "Lung Opacity", "Lung Lesion", "Edema", "Consolidation",
    "Pneumonia", "Atelectasis", "Pneumothorax", "Pleural Effusion",
    "Pleural Other", "Fracture", "Support Devices"
]


class ClinicalInterpretabilityModule:
    """
    Token-level interpretability for the LightweightClinicalNLP model.

    Provides:
      - Integrated Gradients (Captum) — attribution per token per label
      - Attention rollout visualization
      - HTML report generation (highlighted text like doctor's markup)
    """

    def __init__(self, model, tokenizer, device: str = "cpu"):
        self.model = model
        self.model.eval()
        self.tokenizer = tokenizer
        self.device = device

        # Integrated Gradients on the embedding layer
        self.ig = LayerIntegratedGradients(
            self._forward_fn,
            self.model.encoder.base_model.model.embeddings.word_embeddings
        )

    def _forward_fn(self, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                    label_idx: int = 7) -> torch.Tensor:
        """Wrapper: returns scalar logit for a specific label index."""
        out = self.model(input_ids=input_ids, attention_mask=attention_mask)
        return out["logits"][:, label_idx]

    def compute_token_attributions(
        self,
        text: str,
        label_idx: int,
        n_steps: int = 50,
        internal_batch_size: int = 8,
    ) -> dict:
        """
        Compute Integrated Gradients token attributions for a given label.

        Returns:
            dict with keys: tokens, attributions, probabilities
        """
        encoding = self.tokenizer(
            text, return_tensors="pt",
            max_length=512, truncation=True, padding=False
        )
        input_ids = encoding["input_ids"].to(self.device)
        attention_mask = encoding["attention_mask"].to(self.device)

        # Baseline: all [PAD] tokens
        baseline_ids = torch.zeros_like(input_ids)

        # Compute attributions
        attributions, delta = self.ig.attribute(
            inputs=input_ids,
            baselines=baseline_ids,
            additional_forward_args=(attention_mask, label_idx),
            n_steps=n_steps,
            internal_batch_size=internal_batch_size,
            return_convergence_delta=True,
        )

        # Summarize across embedding dimensions → scalar per token
        attr_scores = attributions.sum(dim=-1).squeeze(0).detach().cpu().numpy()

        # Normalize to [-1, 1]
        max_abs = np.abs(attr_scores).max() + 1e-9
        attr_scores_norm = attr_scores / max_abs

        # Get token strings
        tokens = self.tokenizer.convert_ids_to_tokens(input_ids[0].tolist())

        # Get prediction probability
        with torch.no_grad():
            out = self.model(input_ids=input_ids, attention_mask=attention_mask)
            prob = torch.sigmoid(out["logits"])[0, label_idx].item()

        return {
            "tokens": tokens,
            "attributions": attr_scores_norm.tolist(),
            "probability": prob,
            "label": CHEXPERT_LABELS[label_idx],
            "convergence_delta": delta.item(),
        }

    def compute_all_labels(self, text: str, threshold: float = 0.3) -> List[dict]:
        """
        Run attribution for all labels predicted above threshold.
        Returns list of attribution results for positive labels.
        """
        encoding = self.tokenizer(
            text, return_tensors="pt",
            max_length=512, truncation=True
        )
        input_ids = encoding["input_ids"].to(self.device)
        attention_mask = encoding["attention_mask"].to(self.device)

        with torch.no_grad():
            out = self.model(input_ids=input_ids, attention_mask=attention_mask)
            probs = torch.sigmoid(out["logits"])[0].cpu().numpy()

        positive_labels = [i for i, p in enumerate(probs) if p >= threshold]
        results = []
        for label_idx in positive_labels:
            result = self.compute_token_attributions(text, label_idx)
            results.append(result)

        return results

    def generate_html_report(
        self, text: str, results: List[dict], output_path: Optional[str] = None
    ) -> str:
        """
        Generate an HTML file with color-highlighted tokens.
        Green = positive contribution, Red = negative contribution.
        Like a doctor's markup of a clinical report.
        """
        html_parts = ["<html><head><style>",
                      "body { font-family: Arial, sans-serif; padding: 20px; }",
                      ".report-section { margin: 20px 0; padding: 15px; border-left: 4px solid #4CAF50; background: #f9f9f9; }",
                      ".disease-label { font-weight: bold; color: #1a73e8; margin-bottom: 10px; }",
                      ".prob { color: #555; font-size: 0.9em; }",
                      "mark.pos { background-color: rgba(0,200,0,0.3); border-radius: 3px; }",
                      "mark.neg { background-color: rgba(200,0,0,0.2); border-radius: 3px; }",
                      "</style></head><body>",
                      "<h2>🏥 Clinical Interpretability Report</h2>",
                      f"<p><b>Input text:</b> {text[:200]}...</p><hr>"]

        for result in results:
            tokens = result["tokens"]
            scores = result["attributions"]
            label = result["label"]
            prob = result["probability"]

            html_parts.append(f'<div class="report-section">')
            html_parts.append(f'<div class="disease-label">🔍 {label}</div>')
            html_parts.append(f'<div class="prob">Probability: {prob:.1%}</div><p>')

            for token, score in zip(tokens, scores):
                # Skip special tokens
                if token in ["[CLS]", "[SEP]", "[PAD]"]:
                    continue
                word = token.replace("##", "")  # handle wordpiece subwords
                if score > 0.15:
                    html_parts.append(f'<mark class="pos" title="{score:.3f}">{word} </mark>')
                elif score < -0.15:
                    html_parts.append(f'<mark class="neg" title="{score:.3f}">{word} </mark>')
                else:
                    html_parts.append(f'{word} ')

            html_parts.append("</p></div>")

        html_parts.append("</body></html>")
        html = "\n".join(html_parts)

        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w") as f:
                f.write(html)
            print(f"HTML report saved to: {output_path}")

        return html


# ---- Quick Demo (no MIMIC needed) ----
if __name__ == "__main__":
    print("Interpretability module loaded. Initialize with a trained model to use.")
    print("Usage:")
    print("  from models.clinical_nlp_model import LightweightClinicalNLP")
    print("  model = LightweightClinicalNLP()")
    print("  tokenizer = AutoTokenizer.from_pretrained('emilyalsentzer/Bio_ClinicalBERT')")
    print("  interp = ClinicalInterpretabilityModule(model, tokenizer)")
    print("  results = interp.compute_all_labels(report_text)")
    print("  interp.generate_html_report(report_text, results, 'outputs/report.html')")
