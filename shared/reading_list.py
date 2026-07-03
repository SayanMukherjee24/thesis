"""
Literature Review Reading List
Part of: M.Tech Thesis — Multi-Modal Fusion for Clinical Diagnosis

Read in order. Papers marked [MUST] are non-negotiable foundational reads.
"""

# =====================================================================
# PART 1 PAPERS: Clinical NLP & Text Classification
# =====================================================================

PART1_PAPERS = [
    {
        "title": "CheXpert: A Large Chest Radiograph Dataset with Uncertainty Labels",
        "authors": "Irvin et al.",
        "year": 2019,
        "venue": "AAAI",
        "link": "https://arxiv.org/abs/1901.07031",
        "priority": "MUST",
        "why": "Defines the 14-label benchmark you will use throughout the thesis",
    },
    {
        "title": "Don't Stop Pretraining: Adapt Language Models to Domains",
        "authors": "Gururangan et al.",
        "year": 2020,
        "venue": "ACL",
        "link": "https://arxiv.org/abs/2004.10964",
        "priority": "MUST",
        "why": "Justifies domain-adaptive pretraining for clinical NLP",
    },
    {
        "title": "Domain-Specific Language Model Pretraining for Biomedical NLP (PubMedBERT)",
        "authors": "Gu et al.",
        "year": 2021,
        "venue": "ACM Health",
        "link": "https://arxiv.org/abs/2007.15779",
        "priority": "MUST",
        "why": "Your primary backbone model for Part 1",
    },
    {
        "title": "LoRA: Low-Rank Adaptation of Large Language Models",
        "authors": "Hu et al.",
        "year": 2022,
        "venue": "ICLR",
        "link": "https://arxiv.org/abs/2106.09685",
        "priority": "MUST",
        "why": "Core technique for efficient fine-tuning in all 3 parts",
    },
    {
        "title": "Asymmetric Loss For Multi-Label Classification",
        "authors": "Ridnik et al.",
        "year": 2021,
        "venue": "ICCV",
        "link": "https://arxiv.org/abs/2009.14119",
        "priority": "MUST",
        "why": "Loss function for Part 1 (handles class imbalance)",
    },
    {
        "title": "Axiomatic Attribution for Deep Networks (Integrated Gradients)",
        "authors": "Sundararajan et al.",
        "year": 2017,
        "venue": "ICML",
        "link": "https://arxiv.org/abs/1703.01365",
        "priority": "MUST",
        "why": "Foundation of the interpretability module",
    },
    {
        "title": "Knowledge Distillation: A Survey",
        "authors": "Gou et al.",
        "year": 2021,
        "venue": "IJCV",
        "link": "https://arxiv.org/abs/2006.05525",
        "priority": "HIGH",
        "why": "Covers techniques for compressing the clinical NLP model",
    },
    {
        "title": "MIMIC-III Clinical Database",
        "authors": "Johnson et al.",
        "year": 2016,
        "venue": "Scientific Data",
        "link": "https://www.nature.com/articles/sdata201635",
        "priority": "MUST",
        "why": "Primary dataset reference",
    },
]

# =====================================================================
# PART 2 PAPERS: Vision-Language Models & Report Generation
# =====================================================================

PART2_PAPERS = [
    {
        "title": "Generating Radiology Reports via Memory-Driven Transformer (R2Gen)",
        "authors": "Chen et al.",
        "year": 2020,
        "venue": "EMNLP",
        "link": "https://arxiv.org/abs/2010.16056",
        "priority": "MUST",
        "why": "Key baseline for radiology report generation",
    },
    {
        "title": "BioViL: Multimodal Pretraining for Chest X-Ray",
        "authors": "Bannur et al.",
        "year": 2023,
        "venue": "CVPR",
        "link": "https://arxiv.org/abs/2204.09817",
        "priority": "MUST",
        "why": "State-of-the-art VLM baseline for MIMIC-CXR",
    },
    {
        "title": "CheXagent: Towards a Foundation Model for Chest X-Ray Analysis",
        "authors": "Chen et al.",
        "year": 2024,
        "venue": "arXiv",
        "link": "https://arxiv.org/abs/2401.12208",
        "priority": "MUST",
        "why": "Latest SOTA — you need to beat or complement this",
    },
    {
        "title": "An Image is Worth 16x16 Words: Transformers for Image Recognition (ViT)",
        "authors": "Dosovitskiy et al.",
        "year": 2021,
        "venue": "ICLR",
        "link": "https://arxiv.org/abs/2010.11929",
        "priority": "MUST",
        "why": "Foundation of the visual encoder",
    },
    {
        "title": "EfficientViT: Lightweight Multi-Scale Attention",
        "authors": "Liu et al.",
        "year": 2023,
        "venue": "CVPR",
        "link": "https://arxiv.org/abs/2205.14756",
        "priority": "HIGH",
        "why": "Efficient ViT used as visual encoder in Part 2",
    },
    {
        "title": "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks (RAG)",
        "authors": "Lewis et al.",
        "year": 2020,
        "venue": "NeurIPS",
        "link": "https://arxiv.org/abs/2005.11401",
        "priority": "MUST",
        "why": "Foundation of the RAG pipeline in Part 2",
    },
    {
        "title": "Grad-CAM++: Improved Visual Explanations",
        "authors": "Chattopadhay et al.",
        "year": 2018,
        "venue": "WACV",
        "link": "https://arxiv.org/abs/1710.11063",
        "priority": "HIGH",
        "why": "Localization heatmaps for Part 2",
    },
    {
        "title": "CheXLocalize: Pathology Localization in Chest X-Rays",
        "authors": "Saporta et al.",
        "year": 2022,
        "venue": "Nature Machine Intelligence",
        "link": "https://www.nature.com/articles/s42256-022-00536-x",
        "priority": "MUST",
        "why": "Ground truth localization dataset for evaluation",
    },
    {
        "title": "LLaMA 3: Meta's Open Foundation Models",
        "authors": "Meta AI",
        "year": 2024,
        "venue": "arXiv",
        "link": "https://arxiv.org/abs/2407.21783",
        "priority": "HIGH",
        "why": "Decoder backbone for report generation",
    },
]

# =====================================================================
# PART 3 PAPERS: Multi-Agent, Uncertainty, Edge Deployment
# =====================================================================

PART3_PAPERS = [
    {
        "title": "Graph Attention Networks v2 (GATv2)",
        "authors": "Brody et al.",
        "year": 2022,
        "venue": "ICLR",
        "link": "https://arxiv.org/abs/2105.14491",
        "priority": "MUST",
        "why": "GNN backbone for inter-agent communication in Part 3",
    },
    {
        "title": "Multimodal Machine Learning: A Survey",
        "authors": "Baltrušaitis et al.",
        "year": 2019,
        "venue": "IEEE TPAMI",
        "link": "https://arxiv.org/abs/1705.09406",
        "priority": "MUST",
        "why": "Comprehensive survey — cite throughout all 3 parts",
    },
    {
        "title": "Society of Mind (Multi-Agent AI debate)",
        "authors": "Du et al.",
        "year": 2023,
        "venue": "arXiv",
        "link": "https://arxiv.org/abs/2305.14325",
        "priority": "HIGH",
        "why": "Motivates inter-agent debate mechanism in Part 3",
    },
    {
        "title": "Dropout as Bayesian Approximation (MC Dropout)",
        "authors": "Gal & Ghahramani",
        "year": 2016,
        "venue": "ICML",
        "link": "https://arxiv.org/abs/1506.02142",
        "priority": "MUST",
        "why": "Uncertainty estimation for each agent in Part 3",
    },
    {
        "title": "GPTQ: Accurate Post-Training Quantization",
        "authors": "Frantar et al.",
        "year": 2023,
        "venue": "ICLR",
        "link": "https://arxiv.org/abs/2210.17323",
        "priority": "HIGH",
        "why": "INT4 quantization for edge deployment",
    },
    {
        "title": "Phi-3 Technical Report",
        "authors": "Microsoft Research",
        "year": 2024,
        "venue": "arXiv",
        "link": "https://arxiv.org/abs/2404.14219",
        "priority": "HIGH",
        "why": "Meta-Agent backbone (3.8B, highly efficient)",
    },
    {
        "title": "MedPaLM-M: Generalist Biomedical AI",
        "authors": "Tu et al.",
        "year": 2024,
        "venue": "Nature",
        "link": "https://www.nature.com/articles/s41586-024-07618-3",
        "priority": "MUST",
        "why": "Top multimodal medical AI — important comparison & citation",
    },
]

# =====================================================================
# PRINT READING LIST
# =====================================================================
if __name__ == "__main__":
    for section, papers in [
        ("PART 1 — Clinical NLP", PART1_PAPERS),
        ("PART 2 — Vision-Language Fusion", PART2_PAPERS),
        ("PART 3 — Multi-Agent & Edge", PART3_PAPERS),
    ]:
        print(f"\n{'='*60}")
        print(f"  {section}")
        print(f"{'='*60}")
        for p in papers:
            star = "⭐ MUST" if p["priority"] == "MUST" else "   HIGH"
            print(f"\n{star} | {p['title']} ({p['year']})")
            print(f"       Venue: {p['venue']}")
            print(f"       Why:   {p['why']}")
            print(f"       Link:  {p['link']}")
