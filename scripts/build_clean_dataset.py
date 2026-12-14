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
backbone.load_state_dict(state, strict=False)
backbone.to(device).eval()

transform = transforms.Compose([
    transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
])

def extract_morphometrics(mask_arr: np.ndarray, img_arr: np.ndarray) -> np.ndarray:
    """Extract 8 clinical Bethesda morphometric & staining features from paired <id>.BMP mask."""
    R, G, B = mask_arr[:, :, 0].astype(int), mask_arr[:, :, 1].astype(int), mask_arr[:, :, 2].astype(int)
    nuc_mask = (B > 150) & (R < 100) & (G < 100)
    cyto_mask = (B > 150) & (G > 150) & (R < 100)

    if nuc_mask.sum() == 0:
        unique_cols, counts = np.unique(mask_arr.reshape(-1, 3), axis=0, return_counts=True)
        order = np.argsort(-counts)
        if len(order) >= 3:
            nuc_mask = np.all(mask_arr == unique_cols[order[2]], axis=-1)
            cyto_mask = np.all(mask_arr == unique_cols[order[1]], axis=-1)

    total_pixels = float(mask_arr.shape[0] * mask_arr.shape[1])
    nuc_area = float(nuc_mask.sum())
    cyto_area = float(cyto_mask.sum())
    cell_area = max(nuc_area + cyto_area, 1.0)

    nc_ratio = nuc_area / max(cyto_area, 1.0)
    nuc_cell_frac = nuc_area / cell_area
    rel_nuc_area = nuc_area / total_pixels
    rel_cyto_area = cyto_area / total_pixels

    if nuc_area > 0:
        padded = np.pad(nuc_mask, 1, mode="constant", constant_values=False)
        edges = (
            (padded[1:-1, 1:-1] != padded[:-2, 1:-1]) |
            (padded[1:-1, 1:-1] != padded[2:, 1:-1]) |
            (padded[1:-1, 1:-1] != padded[1:-1, :-2]) |
            (padded[1:-1, 1:-1] != padded[1:-1, 2:])
        ) & nuc_mask
        nuc_perim = max(float(edges.sum()), 1.0)
        circularity = min((4.0 * np.pi * nuc_area) / (nuc_perim ** 2), 1.0)
        ys, xs = np.where(nuc_mask)
        bbox_h = max(ys.max() - ys.min() + 1, 1)
        bbox_w = max(xs.max() - xs.min() + 1, 1)
        elongation = float(max(bbox_h, bbox_w)) / float(min(bbox_h, bbox_w))
    else:
        nuc_perim, circularity, elongation = 0.0, 0.0, 1.0

    gray = img_arr.mean(axis=-1) / 255.0
    nuc_intensity = float(gray[nuc_mask].mean()) if nuc_mask.any() else 0.5
    cyto_intensity = float(gray[cyto_mask].mean()) if cyto_mask.any() else 0.5
    hyperchromasia_contrast = cyto_intensity - nuc_intensity

    return np.array([
        nc_ratio,
        nuc_cell_frac,
        rel_nuc_area,
        rel_cyto_area,
        nuc_perim / np.sqrt(total_pixels),
        circularity,
        elongation,
        hyperchromasia_contrast,
    ], dtype=np.float32)

herlev_keywords = [
    ("superfic", 0),
    ("intermed", 1),
    ("columnar", 2),
    ("light", 3),
    ("moderate", 4),
    ("severe", 5),
    ("carcinoma", 6),
]

X_vis, X_morph, y_clean, ids_clean = [], [], [], []
all_dirs = [d for d in Path("data/Herlev").rglob("*") if d.is_dir()]

with torch.no_grad():
    for kw, label_id in herlev_keywords:
        folder = [d for d in all_dirs if kw in d.name.lower()][0]
        cell_files = sorted([p for p in folder.glob("*INPUT.*")])
        mask_map = {p.stem.upper(): p for p in folder.glob("*.BMP")}

        matched_masks = 0
        for p in cell_files:
            cell_id = p.stem.upper().replace("INPUT", "")
            img_pil = Image.open(p).convert("RGB")
            img_arr = np.array(img_pil)
            emb = backbone(transform(img_pil).unsqueeze(0).to(device)).squeeze(0).cpu().numpy()

            if cell_id in mask_map:
                # Resize mask with NEAREST to match img_pil.size (W, H) without blurring label colors
                mask_pil = Image.open(mask_map[cell_id]).convert("RGB").resize(img_pil.size, Image.Resampling.NEAREST)
                mask_arr = np.array(mask_pil)
                matched_masks += 1
            else:
                mask_arr = np.zeros_like(img_arr)

            morph = extract_morphometrics(mask_arr, img_arr)
            X_vis.append(emb)
            X_morph.append(morph)
            y_clean.append(label_id)
            ids_clean.append(f"{label_id}_{cell_id}")

        print(f"Class {label_id} ({folder.name}): {len(cell_files)} real cells | {matched_masks} paired masks")

X_morph = np.array(X_morph)
os.makedirs("features", exist_ok=True)
np.save("features/herlev_clean_X.npy", np.array(X_vis))
np.save("features/herlev_clean_morph.npy", X_morph)
np.save("features/herlev_clean_y.npy", np.array(y_clean))
np.save("features/herlev_clean_ids.npy", np.array(ids_clean))
print(f"\nSaved {len(y_clean)} leak-free cells: visual {np.array(X_vis).shape}, morphometric {X_morph.shape}")
print(f"Mean N:C ratio — Normal (0-2): {X_morph[np.array(y_clean) < 3, 0].mean():.4f} | Abnormal (3-6): {X_morph[np.array(y_clean) >= 3, 0].mean():.4f}")
