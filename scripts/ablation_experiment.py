import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, classification_report

device = "cuda" if torch.cuda.is_available() else "cpu"

class BaselineHead(nn.Module):
    def __init__(self, in_dim=1024, hidden_dim=768, num_classes=7):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes),
        )
    def forward(self, x):
        return self.net(x)

class MorphometricFusionHead(nn.Module):
    def __init__(self, vis_dim=1024, morph_dim=8, hidden_dim=768, num_classes=7):
        super().__init__()
        self.morph_branch = nn.Sequential(
            nn.Linear(morph_dim, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(vis_dim + 64, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, num_classes),
        )
    def forward(self, x_vis, x_morph):
        m_feat = self.morph_branch(x_morph)
        return self.classifier(torch.cat([x_vis, m_feat], dim=-1))

def compute_ece(probs_all, preds_all, trues_all, n_bins=10):
    conf = probs_all.max(axis=1)
    acc_vec = (preds_all == trues_all).astype(float)
    ece = 0.0
    for b in np.linspace(0, 1, n_bins + 1)[:-1]:
        mask = (conf > b) & (conf <= b + (1.0 / n_bins))
        if mask.any():
            ece += mask.mean() * abs(acc_vec[mask].mean() - conf[mask].mean())
    return ece

def evaluate_5fold(X_vis, X_morph, y, num_classes, use_morph=False, seed=42):
    torch.manual_seed(seed)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    preds_all, trues_all, probs_all = [], [], []

    for tr_idx, te_idx in skf.split(X_vis, y):
        scaler = StandardScaler()
        m_tr = scaler.fit_transform(X_morph[tr_idx])
        m_te = scaler.transform(X_morph[te_idx])

        tr_ds = TensorDataset(
            torch.tensor(X_vis[tr_idx], dtype=torch.float32),
            torch.tensor(m_tr, dtype=torch.float32),
            torch.tensor(y[tr_idx], dtype=torch.long),
        )
        loader = DataLoader(tr_ds, batch_size=32, shuffle=True)

        if use_morph:
            model = MorphometricFusionHead(1024, X_morph.shape[1], 768, num_classes).to(device)
        else:
            model = BaselineHead(1024, 768, num_classes).to(device)

        opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=40)
        crit = nn.CrossEntropyLoss()

        for _ in range(40):
            model.train()
            for bx_v, bx_m, by in loader:
                bx_v, bx_m, by = bx_v.to(device), bx_m.to(device), by.to(device)
                opt.zero_grad()
                logits = model(bx_v, bx_m) if use_morph else model(bx_v)
                loss = crit(logits, by)
                loss.backward()
                opt.step()
            sched.step()

        model.eval()
        with torch.no_grad():
            te_v = torch.tensor(X_vis[te_idx], dtype=torch.float32).to(device)
            te_m = torch.tensor(m_te, dtype=torch.float32).to(device)
            logits = model(te_v, te_m) if use_morph else model(te_v)
            probs = torch.softmax(logits, dim=1).cpu().numpy()

        preds_all.extend(probs.argmax(axis=1))
        probs_all.extend(probs)
        trues_all.extend(y[te_idx])

    trues_all = np.array(trues_all)
    preds_all = np.array(preds_all)
    probs_all = np.array(probs_all)
    ece = compute_ece(probs_all, preds_all, trues_all)

    print(
        f"Accuracy: {accuracy_score(trues_all, preds_all)*100:.2f}% | "
        f"Macro-F1: {f1_score(trues_all, preds_all, average='macro')*100:.2f}% | "
        f"Weighted-F1: {f1_score(trues_all, preds_all, average='weighted')*100:.2f}% | "
        f"ECE: {ece:.4f}"
    )
    print(classification_report(trues_all, preds_all, digits=4))

if __name__ == "__main__":
    X_vis = np.load("features/herlev_clean_X.npy")
    X_morph = np.load("features/herlev_clean_morph.npy")
    y = np.load("features/herlev_clean_y.npy")

    print("=== [1] Leak-Free UniCAS Baseline: Binary Normal vs. Abnormal (Paper Claim: 96.02% F1) ===")
    evaluate_5fold(X_vis, X_morph, (y >= 3).astype(int), num_classes=2, use_morph=False)

    print("=== [2] Leak-Free UniCAS Baseline: 7-Class Fine-Grained Grading (Visual Only) ===")
    evaluate_5fold(X_vis, X_morph, y, num_classes=7, use_morph=False)

    print("=== [3] OURS: UniCAS + Morphometric Fusion MLP (7-Class Fine-Grained Grading) ===")
    evaluate_5fold(X_vis, X_morph, y, num_classes=7, use_morph=True)
