# Cervical-UniCAS: Morphometry-Guided Multimodal Fusion for Fine-Grained Dysplasia Grading

Implementation of the UniCAS cytology foundation model (Cell Reports Medicine, Jan 2026) and Morphometry-Guided Multimodal Fusion across Herlev (917 cells, 7 dysplasia grades) and SIPaKMeD (4,049 isolated cells, 5 morphological classes).

## Quick Start (Fast Path - Uses Pre-Extracted Embeddings in features/)

    pip install -r requirements.txt

    # 1. Base paper reproduction only (UniCAS visual-only baseline)
    python scripts/run_base_paper_only.py

    # 2. Herlev 7-class ablation (Baseline vs. Morphometric Fusion)
    python scripts/ablation_experiment.py

    # 3. SIPaKMeD 5-class ablation (Baseline vs. Morphometric Fusion)
    python scripts/sipakmed_ablation.py

## Full GPU Path (Optional - Download Raw Datasets and UniCAS.pth Weights)
weights/UniCAS.pth (~1.2 GB) and data/ are excluded from Git due to GitHub's 100 MB file limit. To re-extract features or run end-to-end GPU fine-tuning from scratch:

    python scripts/download_assets.py
    python scripts/download_sipakmed.py
    python scripts/extract_herlev_features.py
    python scripts/extract_sipakmed_features.py
    
## Google Collab
   !git clone https://github.com/davisjjohney/cervical-unicas.git
   %cd cervical-unicas
   !python scripts/run_base_paper_only.py
