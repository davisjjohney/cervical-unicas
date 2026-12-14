from pathlib import Path
import numpy as np
from PIL import Image

herlev_keywords = [
    ("superfic", 0), ("intermed", 1), ("columnar", 2),
    ("light", 3), ("moderate", 4), ("severe", 5), ("carcinoma", 6),
]
all_dirs = [d for d in Path("data/Herlev").rglob("*") if d.is_dir()]

X_morph = []
for kw, label_id in herlev_keywords:
    folder = [d for d in all_dirs if kw in d.name.lower()][0]
    mask_map = {
        p.stem.upper().replace("INPUT", ""): p
        for p in folder.glob("*INPUT.*")
    }
    cell_files = sorted([
        p for p in folder.glob("*.BMP")
        if "INPUT" not in p.stem.upper()
    ])

    for p in cell_files:
        cell_id = p.stem.upper()
        img_pil = Image.open(p).convert("RGB")
        img_arr = np.array(img_pil)
        fg_pil = Image.open(mask_map[cell_id]).convert("L").resize(img_pil.size, Image.Resampling.NEAREST)
        fg_arr = np.array(fg_pil)

        # *INPUT.png masks out everything except the segmented nucleus (non-zero = nucleus)
        nuc_mask = fg_arr > 0
        # Estimate cytoplasm from the raw cell crop (.BMP) outside the nucleus and bright slide background
        gray = img_arr.mean(axis=-1) / 255.0
        cyto_mask = (~nuc_mask) & (gray < 0.88)

        total_px = float(fg_arr.shape[0] * fg_arr.shape[1])
        nuc_area = float(nuc_mask.sum())
        cyto_area = float(cyto_mask.sum())
        cell_area = max(nuc_area + cyto_area, 1.0)

        nc_ratio = nuc_area / max(cyto_area, 1.0)
        nuc_cell_frac = nuc_area / cell_area
        rel_nuc_area = nuc_area / total_px
        rel_cyto_area = cyto_area / total_px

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
            h = float(ys.max() - ys.min() + 1)
            w = float(xs.max() - xs.min() + 1)
            elongation = max(h, w) / max(min(h, w), 1.0)
        else:
            nuc_perim, circularity, elongation = 0.0, 0.0, 1.0

        nuc_int = float(gray[nuc_mask].mean()) if nuc_mask.any() else 0.5
        cyto_int = float(gray[cyto_mask].mean()) if cyto_mask.any() else 0.5
        hyperchromasia = cyto_int - nuc_int

        X_morph.append([
            np.log1p(nc_ratio), nuc_cell_frac, rel_nuc_area, rel_cyto_area,
            nuc_perim / np.sqrt(total_px), circularity, elongation, hyperchromasia
        ])

X_morph = np.array(X_morph, dtype=np.float32)
np.save("features/herlev_clean_morph.npy", X_morph)
y_clean = np.load("features/herlev_clean_y.npy")
print(f"Extracted shape: {X_morph.shape}")
print(f"Rel Nuclear Area — Normal (0-2): {X_morph[y_clean < 3, 2].mean():.4f} | Abnormal (3-6): {X_morph[y_clean >= 3, 2].mean():.4f}")
print(f"Nuclear Fraction — Normal (0-2): {X_morph[y_clean < 3, 1].mean():.4f} | Abnormal (3-6): {X_morph[y_clean >= 3, 1].mean():.4f}")
print(f"Hyperchromasia   — Normal (0-2): {X_morph[y_clean < 3, 7].mean():.4f} | Abnormal (3-6): {X_morph[y_clean >= 3, 7].mean():.4f}")
