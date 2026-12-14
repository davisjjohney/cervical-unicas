import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, classification_report

device = "cuda" if torch.cuda.is_available() else "cpu"

class LinearProbeHead(nn.Module):
    def __init__(self, in_dim=1024, hidden_dim=768, num_classes=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        return self.net(x)

def run_5fold(X, y, num_classes, seed=42):
    torch.manual_seed(seed)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    preds_all, trues_all, probs_all = [], [], []

    for tr_idx, te_idx in skf.split(X, y):
        tr_ds = TensorDataset(
            torch.tensor(X[tr_idx], dtype=torch.float32),
            torch.tensor(y[tr_idx], dtype=torch.long),
        )
        te_X = torch.tensor(X[te_idx], dtype=torch.float32).to(device)
        loader = DataLoader(tr_ds, batch_size=32, shuffle=True)

        clf = LinearProbeHead(1024, 768, num_classes).to(device)
        opt = torch.optim.Adam(clf.parameters(), lr=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30)
        crit = nn.CrossEntropyLoss()

        for _ in range(30):
            clf.train()
            for bx, by in loader:
                bx, by = bx.to(device), by.to(device)
                opt.zero_grad()
                loss = crit(clf(bx), by)
                loss.backward()
                opt.step()
            sched.step()

        clf.eval()
        with torch.no_grad():
            probs = torch.softmax(clf(te_X), dim=1).cpu().numpy()
        preds_all.extend(probs.argmax(axis=1))
        probs_all.extend(probs)
        trues_all.extend(y[te_idx])

    trues_all = np.array(trues_all)
    preds_all = np.array(preds_all)
    probs_all = np.array(probs_all)

    # Expected Calibration Error (ECE, 10 bins)
    conf = probs_all.max(axis=1)
    acc_vec = (preds_all == trues_all).astype(float)
    ece = sum(
        ((conf > b) & (conf <= b + 0.1)).mean()
        * abs(acc_vec[(conf > b) & (conf <= b + 0.1)].mean() - conf[(conf > b) & (conf <= b + 0.1)].mean())
        for b in np.linspace(0, 1, 11)[:-1]
        if ((conf > b) & (conf <= b + 0.1)).any()
    )

    print(
        f"Accuracy: {accuracy_score(trues_all, preds_all)*100:.2f}% | "
        f"Macro-F1: {f1_score(trues_all, preds_all, average='macro')*100:.2f}% | "
        f"Weighted-F1: {f1_score(trues_all, preds_all, average='weighted')*100:.2f}% | "
        f"ECE: {ece:.4f}"
    )
    print(classification_report(trues_all, preds_all, digits=4))

if __name__ == "__main__":
    X_h = np.load("features/herlev_X.npy")
    y_h = np.load("features/herlev_y.npy")

    print("=== 1. Herlev Binary (Paper Reported F1: 96.02%) ===")
    run_5fold(X_h, (y_h >= 3).astype(int), num_classes=2)

    print("=== 2. Herlev 7-Class Fine-Grained Dysplasia Grading (Unreported in Paper) ===")
    run_5fold(X_h, y_h, num_classes=7)