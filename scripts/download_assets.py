import os
import urllib.request
import zipfile
from huggingface_hub import hf_hub_download

os.makedirs("weights", exist_ok=True)
os.makedirs("data/Herlev", exist_ok=True)

print("Downloading official UniCAS.pth weights from jianght/UniCAS...")
weights_path = hf_hub_download(
    repo_id="jianght/UniCAS",
    filename="UniCAS.pth",
    local_dir="weights",
)
print("Saved weights to:", weights_path)

zip_path = "data/herlev.zip"
url = "https://zenodo.org/records/20149084/files/Cervical%20Cell%20Image%20Database.zip?download=1"
print("Downloading Herlev dataset (44.7 MB)...")
urllib.request.urlretrieve(url, zip_path)

with zipfile.ZipFile(zip_path, "r") as zf:
    zf.extractall("data/Herlev")
print("Extracted Herlev dataset to data/Herlev/")
