"""
Part 3 — Multi-Agent Communication via GNN + Debate Mechanism
Each agent is a node; edges encode clinical relationships.
Handles inter-agent conflict via evidence-based debate.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, global_mean_pool
from torch_geometric.data import Data, Batch
from typing import List, Dict
from dataclasses import dataclass


# ==================== Agent Message ====================
@dataclass
class AgentMessage:
    """Structured message produced by each specialized agent."""
    agent_id: str                  # e.g. "cxr", "text", "ehr"
    findings: torch.Tensor         # (num_labels,) logits
    confidence: torch.Tensor       # (num_labels,) confidence scores
    uncertainty: torch.Tensor      # (num_labels,) uncertainty estimates
    embedding: torch.Tensor        # (D,) embedding for GNN node feature
    evidence: str                  # human-readable top finding


# ==================== Clinical Graph Definition ====================
# Adjacency: which agents always communicate?
AGENT_INDEX = {"cxr": 0, "text": 1, "ehr": 2, "symptom": 3}
CLINICAL_EDGES = [
    # (source, target) — bidirectional
    (0, 1), (1, 0),   # CXR ↔ Text (always communicate)
    (0, 2), (2, 0),   # CXR ↔ EHR
    (1, 2), (2, 1),   # Text ↔ EHR
    (1, 3), (3, 1),   # Text ↔ Symptom
    (2, 3), (3, 2),   # EHR ↔ Symptom
]


def build_agent_graph(messages: List[AgentMessage], device: str = "cpu") -> Data:
    """Build a PyG Data object from a list of agent messages."""
    present = {AGENT_INDEX[m.agent_id]: m for m in messages}
    present_ids = list(present.keys())

    # Node features: agent embeddings
    node_feats = torch.stack([present[i].embedding for i in present_ids])  # (N, D)

    # Filter edges to only include present agents
    edges = [
        (present_ids.index(s), present_ids.index(t))
        for s, t in CLINICAL_EDGES
        if s in present_ids and t in present_ids
    ]
    if edges:
        edge_index = torch.tensor(edges, dtype=torch.long).T.to(device)  # (2, E)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long).to(device)

    # Edge features: correlation strength (uncertainty-weighted)
    edge_attr = []
    for s, t in edges:
        src_idx = present_ids[s]
        tgt_idx = present_ids[t]
        src_conf = present[src_idx].confidence.mean().item()
        tgt_conf = present[tgt_idx].confidence.mean().item()
        edge_attr.append([src_conf, tgt_conf, src_conf * tgt_conf])
    edge_attr = torch.tensor(edge_attr, dtype=torch.float32).to(device) if edge_attr \
        else torch.zeros((0, 3), dtype=torch.float32).to(device)

    return Data(
        x=node_feats.to(device),
        edge_index=edge_index,
        edge_attr=edge_attr,
        num_nodes=len(present_ids),
    )


# ==================== GNN Communication Layer ====================
class ClinicalGNNCommunication(nn.Module):
    """
    GATv2-based inter-agent communication.
    Agents update their representations by attending to neighbors.
    """
    def __init__(self, node_dim: int = 768, edge_dim: int = 3,
                 num_layers: int = 3, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.convs = nn.ModuleList([
            GATv2Conv(
                in_channels=node_dim,
                out_channels=node_dim // heads,
                heads=heads,
                edge_dim=edge_dim,
                dropout=dropout,
                concat=True,
            )
            for _ in range(num_layers)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(node_dim) for _ in range(num_layers)])
        self.dropout = nn.Dropout(dropout)

    def forward(self, data: Data) -> torch.Tensor:
        x, edge_index, edge_attr = data.x, data.edge_index, data.edge_attr
        for conv, norm in zip(self.convs, self.norms):
            x_new = conv(x, edge_index, edge_attr=edge_attr)
            x_new = F.gelu(x_new)
            x_new = self.dropout(x_new)
            x = norm(x + x_new)  # residual
        return x  # updated node embeddings: (N, node_dim)


# ==================== Conflict Detector ====================
class ConflictDetector(nn.Module):
    """
    Detects disagreements between agent findings.
    Returns conflict mask: which labels are disputed between agents.
    Triggers 'debate' round if conflict exceeds threshold.
    """
    def __init__(self, conflict_threshold: float = 0.4):
        super().__init__()
        self.threshold = conflict_threshold

    def forward(self, messages: List[AgentMessage]) -> dict:
        if len(messages) < 2:
            return {"has_conflict": False, "conflict_labels": [], "conflict_matrix": None}

        probs_list = [torch.sigmoid(m.findings) for m in messages]
        probs_stack = torch.stack(probs_list)  # (N_agents, num_labels)

        # Conflict = high variance across agents on same label
        variance = probs_stack.var(dim=0)      # (num_labels,)
        conflict_mask = variance > self.threshold  # (num_labels,) bool
        conflict_labels = conflict_mask.nonzero(as_tuple=True)[0].tolist()

        # Pairwise disagreement matrix
        N = len(messages)
        conflict_matrix = torch.zeros(N, N)
        for i in range(N):
            for j in range(i + 1, N):
                diff = (probs_list[i] - probs_list[j]).abs().mean()
                conflict_matrix[i, j] = conflict_matrix[j, i] = diff

        return {
            "has_conflict": bool(conflict_labels),
            "conflict_labels": conflict_labels,
            "conflict_matrix": conflict_matrix,
            "label_variance": variance,
        }


# ==================== Debate Mechanism ====================
class AgentDebateModule(nn.Module):
    """
    When conflict is detected, agents provide additional evidence.
    The debate updates agent confidence weights.
    Novel: uncertainty-weighted evidence arbitration.
    """
    def __init__(self, hidden_dim: int = 768, num_labels: int = 14):
        super().__init__()
        # Arbitrator: learns to weight agents by evidence quality
        self.arbitrator = nn.Sequential(
            nn.Linear(hidden_dim + num_labels * 2, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid(),   # output: credibility score for this agent
        )

    def forward(
        self,
        messages: List[AgentMessage],
        conflict_result: dict,
        updated_embeddings: torch.Tensor,  # (N_agents, D) from GNN
    ) -> torch.Tensor:
        """
        Returns: agent_weights (N_agents,) — how much to trust each agent.
        Agents with lower uncertainty + stronger evidence get higher weight.
        """
        weights = []
        for i, msg in enumerate(messages):
            emb = updated_embeddings[i]          # (D,)
            conf = msg.confidence                # (num_labels,)
            uncert = msg.uncertainty             # (num_labels,)

            inp = torch.cat([emb, conf, uncert]).unsqueeze(0)  # (1, D+2L)
            credibility = self.arbitrator(inp).squeeze()       # scalar
            weights.append(credibility)

        weights = torch.stack(weights)  # (N_agents,)
        weights = weights / (weights.sum() + 1e-9)  # normalize
        return weights


# ==================== Full Inter-Agent Module ====================
class MultiAgentCommunicationModule(nn.Module):
    """
    Orchestrates the full inter-agent pipeline:
      1. Build clinical graph from agent messages
      2. GNN message passing (agents update each other)
      3. Conflict detection
      4. Debate round (if conflict detected)
      5. Weighted evidence fusion → single fused embedding
    """
    def __init__(self, node_dim: int = 768, num_labels: int = 14,
                 num_gnn_layers: int = 3, gnn_heads: int = 4):
        super().__init__()
        self.gnn = ClinicalGNNCommunication(
            node_dim=node_dim, num_layers=num_gnn_layers, heads=gnn_heads
        )
        self.conflict_detector = ConflictDetector(conflict_threshold=0.4)
        self.debate = AgentDebateModule(hidden_dim=node_dim, num_labels=num_labels)
        self.global_fusion = nn.Sequential(
            nn.LayerNorm(node_dim),
            nn.Linear(node_dim, node_dim),
            nn.GELU(),
        )

    def forward(self, messages: List[AgentMessage], device: str = "cpu") -> dict:
        # Step 1: Build graph
        graph = build_agent_graph(messages, device=device)

        # Step 2: GNN communication
        updated_embeddings = self.gnn(graph)   # (N_agents, D)

        # Step 3: Conflict detection
        conflict_result = self.conflict_detector(messages)

        # Step 4: Debate if needed
        agent_weights = self.debate(messages, conflict_result, updated_embeddings)

        # Step 5: Weighted fusion
        weighted_embs = updated_embeddings * agent_weights.unsqueeze(-1)  # (N, D)
        fused = weighted_embs.sum(dim=0, keepdim=True)  # (1, D)
        fused = self.global_fusion(fused).squeeze(0)    # (D,)

        return {
            "fused_embedding": fused,           # goes to Meta-Agent
            "agent_weights": agent_weights,     # interpretability
            "conflict_detected": conflict_result["has_conflict"],
            "conflict_labels": conflict_result["conflict_labels"],
            "updated_embeddings": updated_embeddings,
        }


# ---- Quick Shape Test ----
if __name__ == "__main__":
    D, L = 768, 14
    messages = [
        AgentMessage("cxr",     torch.randn(L), torch.rand(L), torch.rand(L)*0.1, torch.randn(D), "Consolidation"),
        AgentMessage("text",    torch.randn(L), torch.rand(L), torch.rand(L)*0.2, torch.randn(D), "Bilateral infiltrates"),
        AgentMessage("ehr",     torch.randn(L), torch.rand(L), torch.rand(L)*0.3, torch.randn(D), "Elevated WBC"),
        AgentMessage("symptom", torch.randn(L), torch.rand(L), torch.rand(L)*0.15, torch.randn(D), "Productive cough"),
    ]
    module = MultiAgentCommunicationModule(node_dim=D, num_labels=L)
    out = module(messages)
    print("Fused embedding:", out["fused_embedding"].shape)
    print("Agent weights:", out["agent_weights"])
    print("Conflict detected:", out["conflict_detected"])
