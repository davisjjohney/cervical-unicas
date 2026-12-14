import functools
import gc
import os
import time
from pathlib import Path
import numpy as np
import torch
import timm
from PIL import Image, ImageDraw
from torchvision import transforms

torch.set_num_threads(min(4, os.cpu_count() or 2))
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Running lightweight resumable extractor on {device} (threads={torch.get_num_threads()})")

sipakmed_classes = [
    ("Superficial-Intermediate", 0),
    ("Parabasal", 1),
    ("Metaplastic", 2),
    ("Koilocytotic", 3),
    ("Dyskeratotic", 4),
]

def load_poly(dat_path: Path) -> np.ndarray:
    pts = []
    for line in dat_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.replace(",", " ").split()
        if len(parts) >= 2:
            pts.append([float(parts[0]), float(parts[1])])
    return np.array(pts, dtype=np.float32)

def rasterize_poly(pts: np.ndarray, origin_xy: np.ndarray, size_wh: tuple[int, int]) -> np.ndarray:
    mask_img = Image.new("L", size_wh, 0)
    if len(pts) >= 3:
        local_pts = [(float(x - origin_xy[0]), float(y - origin_xy[1])) for x, y in pts]
        ImageDraw.Draw(mask_img).polygon(local_pts, outline=1, fill=1)
    return np.array(mask_img, dtype=bool)

cropped_dirs = [d for d in Path("data/SIPaKMeD").rglob("CROPPED") if d.is_dir() and len(list(d.glob("*.bmp"))) > 0]
os.makedirs("features", exist_ok=True)

X_morph, y_all, ids_all, bmp_records = [], [], [], []
for class_name, label_id in sipakmed_classes:
    matched = [d for d in cropped_dirs if class_name.lower() in d.parent.name.lower()]
    folder = matched[0]
    for bmp_path in sorted(folder.glob("*.bmp")):
        stem = bmp_path.stem
        cyt_path = folder / f"{stem}_cyt.dat"
        nuc_path = folder / f"{stem}_nuc.dat"

        with Image.open(bmp_path) as raw_img:
            img_pil = raw_img.convert("RGB")
        w_img, h_img = img_pil.size
        gray = np.array(img_pil, dtype=np.float32).mean(axis=-1) / 255.0
        total_px = float(w_img * h_img)

        cyt_pts = load_poly(cyt_path) if cyt_path.exists() else np.empty((0, 2), dtype=np.float32)
        nuc_pts = load_poly(nuc_path) if nuc_path.exists() else np.empty((0, 2), dtype=np.float32)

        if len(cyt_pts) >= 3:
            all_pts = np.vstack([cyt_pts, nuc_pts]) if len(nuc_pts) >= 3 else cyt_pts
            origin = all_pts.min(axis=0)
            cell_mask = rasterize_poly(cyt_pts, origin, (w_img, h_img))
            nuc_mask = rasterize_poly(nuc_pts, origin, (w_img, h_img)) if len(nuc_pts) >= 3 else np.zeros((h_img, w_img), dtype=bool)
            cyto_mask = cell_mask & (~nuc_mask)
        else:
            cyto_mask = gray < 0.88
            nuc_mask = gray < 0.45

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
        y_all.append(label_id)
        ids_all.append(f"{class_name}_{stem}")
        bmp_records.append(bmp_path)

X_morph = np.array(X_morph, dtype=np.float32)
y_all = np.array(y_all, dtype=np.int64)
np.save("features/sipakmed_morph.npy", X_morph)
np.save("features/sipakmed_y.npy", y_all)
np.save("features/sipakmed_ids.npy", np.array(ids_all))
print(f"[1/2] Morphometric features saved immediately: {X_morph.shape}")

partial_x = Path("features/sipakmed_X_partial.npy")
partial_idx = Path("features/sipakmed_done.txt")
total_n = len(bmp_records)

if partial_x.exists() and partial_idx.exists():
    X_vis = np.load(partial_x)
    start_i = int(partial_idx.read_text().strip())
    print(f"[2/2] Resuming UniCAS encoding from cell {start_i}/{total_n}...")
else:
    X_vis = np.zeros((total_n, 1024), dtype=np.float32)
    start_i = 0
    print(f"[2/2] Starting UniCAS encoding for {total_n} cells (batch_size=2, auto-saves every 250 cells)...")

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
del state
gc.collect()
backbone.to(device).eval()

transform = transforms.Compose([
    transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
])

batch_size = 2
t0 = time.time()
with torch.inference_mode():
    for i in range(start_i, total_n, batch_size):
        batch_paths = bmp_records[i:i + batch_size]
        tensors = []
        for p in batch_paths:
            with Image.open(p) as raw_img:
                tensors.append(transform(raw_img.convert("RGB")))
        batch = torch.stack(tensors).to(device)
        X_vis[i:i + len(batch_paths)] = backbone(batch).cpu().numpy()
        del tensors, batch

        done = min(i + batch_size, total_n)
        if done % 250 == 0 or done == total_n:
            np.save(partial_x, X_vis)
            partial_idx.write_text(str(done))
            gc.collect()
            elapsed = time.time() - t0
            rate = max(done - start_i, 1) / max(elapsed, 0.1)
            eta_min = (total_n - done) / rate / 60.0
            print(f"  Checkpoint saved: {done}/{total_n} ({rate:.1f} cells/s, ETA ~{eta_min:.1f} min)")

np.save("features/sipakmed_X.npy", X_vis)
if partial_x.exists(): partial_x.unlink()
if partial_idx.exists(): partial_idx.unlink()
print("All 4,049 SIPaKMeD embeddings saved to features/sipakmed_X.npy!")
