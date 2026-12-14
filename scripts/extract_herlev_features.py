import functools
import os
from pathlib import Path
import numpy as np
import torch
import timm
from PIL import Image
from torchvision import transforms

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Running on device:", device)

params = {
    "patch_size": 16,
    "embed_dim": 1024,
    "depth": 24,
    "num_heads": 16,
    "init_values": 1e-5,
    "mlp_ratio": 2.671875 * 2,
    "mlp_layer": functools.partial(timm.layers.mlp.GluMlp, gate_last=False),
    "act_layer": torch.nn.SiLU,
    "no_embed_class": False,
    "img_size": 224,
    "num_classes": 0,
    "in_chans": 3,
}

backbone = timm.models.VisionTransformer(**params)
state = torch.load("weights/UniCAS.pth", map_location="cpu")
print("Weight load status:", backbone.load_state_dict(state, strict=False))
backbone.to(device).eval()

transform = transforms.Compose([
    transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
])

herlev_keywords = [
    ("superfic", 0),
    ("intermed", 1),
    ("columnar", 2),
    ("light", 3),
    ("moderate", 4),
    ("severe", 5),
    ("carcinoma", 6),
]

X_h, y_h, ids_h = [], [], []
all_dirs = [d for d in Path("data/Herlev").rglob("*") if d.is_dir()]

with torch.no_grad():
    for kw, label_id in herlev_keywords:
        matched = [d for d in all_dirs if kw in d.name.lower()]
        assert len(matched) > 0, f"Could not find folder matching '{kw}'"
        folder = matched[0]
        imgs = [
            p for p in sorted(folder.glob("*.*"))
            if p.suffix.lower() in {".bmp", ".png", ".jpg"} and not p.stem.endswith("-d")
        ]
        print(f"Class {label_id} ({folder.name}): {len(imgs)} cells")
        for img_path in imgs:
            img = Image.open(img_path).convert("RGB")
            emb = backbone(transform(img).unsqueeze(0).to(device)).squeeze(0).cpu().numpy()
            X_h.append(emb)
            y_h.append(label_id)
            ids_h.append(img_path.stem)

os.makedirs("features", exist_ok=True)
np.save("features/herlev_X.npy", np.array(X_h))
np.save("features/herlev_y.npy", np.array(y_h))
np.save("features/herlev_ids.npy", np.array(ids_h))
print(f"\nSaved {len(y_h)} embeddings (shape: {np.array(X_h).shape}) to features/")
