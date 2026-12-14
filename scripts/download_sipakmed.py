from pathlib import Path
from huggingface_hub import snapshot_download

print("Downloading remaining CROPPED single-cell folders only...")
snapshot_download(
    repo_id="rjaditya/sipakmed-dataset",
    repo_type="dataset",
    local_dir="data/SIPaKMeD",
    allow_patterns="images/*/im_*/CROPPED/*",
    max_workers=1,
)

print("\nVerified Isolated Single-Cell CROPPED Counts:")
total = 0
for d in sorted(Path("data/SIPaKMeD").rglob("CROPPED")):
    bmps = len(list(d.glob("*.bmp")))
    dats = len(list(d.glob("*.dat")))
    if bmps > 0:
        total += bmps
        print(f"  {d.parent.name}: {bmps} .bmp | {dats} .dat")
print(f"Total isolated cells: {total} / 4049")
