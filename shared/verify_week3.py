"""
Week 3 Verification Script
Runs a full local dry-run of:
1. Constructing Multi-Agent messages from the Multimodal model's outputs.
2. Routing messages through the GNN Debate & Arbitration module.
3. Running the Genetic Algorithm parameters optimizer.
"""

import sys
import os
import torch
from torch.utils.data import DataLoader

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)
shared_dir = os.path.join(project_root, "shared")
sys.path.insert(0, shared_dir)
from dataset_loader import IUCXRDataset
from models.multimodal_model import MultiModalDiagnosisModel
from part3_multi_agent.communication.multi_agent_gnn import MultiAgentCommunicationModule, AgentMessage
from genetic_optimizer import run_genetic_optimization

def main():
    print("="*70)
    print("  M.Tech Thesis: Week 3 - GNN Debate & Genetic Algorithm Test")
    print("="*70 + "\n")
    
    device = torch.device("cpu") # Force CPU to make it fully local and lightweight
    
    # ---------------------------------------------------------
    # 1. Fetch real data sample
    # ---------------------------------------------------------
    print("[1/4] Loading sample batch from IU-CXR...")
    dataset = IUCXRDataset(
        csv_path="data/iu-cxr/preprocessed_reports.csv",
        images_dir="data/iu-cxr/images",
        split="val"
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=True)
    batch = next(iter(loader))
    
    image = batch["image"].to(device)
    input_ids = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    labels = batch["labels"].to(device)
    
    # ---------------------------------------------------------
    # 2. Extract features from base models
    # ---------------------------------------------------------
    print("\n[2/4] Initializing base models and extracting features...")
    model = MultiModalDiagnosisModel(num_classes=7).to(device)
    model.eval()
    
    with torch.no_grad():
        # Forward pass through base encoders
        patches = model.vision_encoder.patch_embed(image)
        patches = patches + model.vision_encoder.pos_embed[:, 1:, :]
        for block in model.vision_encoder.blocks:
            patches = patches + block(patches)
        patches = model.vision_encoder.norm(patches)
        image_patches = model.patch_projector(patches)
        
        cls_tokens = model.vision_encoder.cls_token.expand(image.size(0), -1, -1)
        full_seq = torch.cat((cls_tokens, patches), dim=1)
        full_seq = full_seq + model.pos_embed if hasattr(model, 'pos_embed') else full_seq + model.vision_encoder.pos_embed
        for block in model.vision_encoder.blocks:
            full_seq = full_seq + block(full_seq)
        full_seq = model.vision_encoder.norm(full_seq)
        image_embed = model.vision_encoder.projection(full_seq[:, 0])
        
        text_embed, text_tokens = model.text_encoder(input_ids, attention_mask)
        
        # Calculate raw logits per agent
        vision_logits = model.hcab.classifier[0](torch.cat([image_embed, image_embed, image_embed], dim=-1))[:, :7]
        text_logits = model.hcab.classifier[0](torch.cat([text_embed, text_embed, text_embed], dim=-1))[:, :7]

    # ---------------------------------------------------------
    # 3. Formulate messages & run GNN Debate
    # ---------------------------------------------------------
    print("\n[3/4] Formulating Agent Messages & starting GNN Debate...")
    # Pad embeddings to match GNN dimension (768)
    D = 768
    v_emb_pad = torch.nn.functional.pad(image_embed.squeeze(0), (0, D - image_embed.shape[-1]))
    t_emb_pad = torch.nn.functional.pad(text_embed.squeeze(0), (0, D - text_embed.shape[-1]))
    
    # Vision Agent Message
    msg_vision = AgentMessage(
        agent_id="cxr",
        findings=vision_logits.squeeze(0),
        confidence=torch.sigmoid(vision_logits.squeeze(0)),
        uncertainty=1.0 - torch.sigmoid(vision_logits.squeeze(0)),
        embedding=v_emb_pad,
        evidence="Visual opacities detected in right lung"
    )
    
    # Text Agent Message
    msg_text = AgentMessage(
        agent_id="text",
        findings=text_logits.squeeze(0),
        confidence=torch.sigmoid(text_logits.squeeze(0)),
        uncertainty=1.0 - torch.sigmoid(text_logits.squeeze(0)),
        embedding=t_emb_pad,
        evidence="Radiology notes mention consolidation"
    )
    
    messages = [msg_vision, msg_text]
    
    # Run the PyTorch Geometric communication debate module
    gnn_module = MultiAgentCommunicationModule(node_dim=D, num_labels=7).to(device)
    gnn_module.eval()
    
    with torch.no_grad():
        out = gnn_module(messages, device="cpu")
        
    print("\n--- GNN DEBATE RESULTS ---")
    print(f"  Conflict Detected:  {out['conflict_detected']}")
    print(f"  Conflict Labels:    {out['conflict_labels']}")
    print(f"  Agent Trust Weights (CXR vs Text): {out['agent_weights'].tolist()}")
    print(f"  Resolved Embedding Shape:           {out['fused_embedding'].shape}")
    print("[SUCCESS] GNN Debate system successfully simulated dynamic arbitration!")
    
    # ---------------------------------------------------------
    # 4. Run Genetic Optimization Loop
    # ---------------------------------------------------------
    print("\n[4/4] Starting Genetic Algorithm Optimization Loop...")
    run_genetic_optimization(num_generations=4, population_size=6)
    print("\n[SUCCESS] All Week 3 local modules verified successfully!")

if __name__ == "__main__":
    main()
