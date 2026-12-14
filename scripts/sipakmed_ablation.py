import numpy as np
from ablation_experiment import evaluate_5fold

if __name__ == "__main__":
    X_vis = np.load("features/sipakmed_X.npy")
    X_morph = np.load("features/sipakmed_morph.npy")
    y = np.load("features/sipakmed_y.npy")

    print("=== [1] SIPaKMeD UniCAS Baseline: 5-Class Morphology Grading (Visual Only) ===")
    evaluate_5fold(X_vis, X_morph, y, num_classes=5, use_morph=False)

    print("=== [2] OURS: UniCAS + Morphometric Fusion MLP (5-Class Morphology Grading) ===")
    evaluate_5fold(X_vis, X_morph, y, num_classes=5, use_morph=True)
