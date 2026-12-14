import numpy as np
from ablation_experiment import evaluate_5fold

if __name__ == "__main__":
    X_h = np.load("features/herlev_clean_X.npy")
    M_h = np.load("features/herlev_clean_morph.npy")
    y_h = np.load("features/herlev_clean_y.npy")

    X_s = np.load("features/sipakmed_X.npy")
    M_s = np.load("features/sipakmed_morph.npy")
    y_s = np.load("features/sipakmed_y.npy")

    print("=== Base Paper (UniCAS ViT-L/16): Herlev Binary Screening (Normal vs. Abnormal) ===")
    evaluate_5fold(X_h, M_h, (y_h >= 3).astype(int), num_classes=2, use_morph=False)

    print("=== Base Paper (UniCAS ViT-L/16): Herlev 7-Class Fine-Grained Dysplasia ===")
    evaluate_5fold(X_h, M_h, y_h, num_classes=7, use_morph=False)

    print("=== Base Paper (UniCAS ViT-L/16): SIPaKMeD 5-Class Cell Morphology ===")
    evaluate_5fold(X_s, M_s, y_s, num_classes=5, use_morph=False)
