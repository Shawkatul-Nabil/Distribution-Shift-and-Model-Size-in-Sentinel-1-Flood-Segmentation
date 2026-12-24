"""Print what the Radiance MAE Hugging Face repo contains (no weights downloaded)."""
import sys

from huggingface_hub import HfApi, hf_hub_download

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
REPO = "stratus-labs/radiance-mae-base-v1"

info = HfApi().model_info(REPO, files_metadata=True)
print("== repo:", REPO)
print("license:", getattr(info.card_data, "license", None) if info.card_data else None)
print("\n== files (size MB) ==")
for s in info.siblings:
    print(f"  {s.rfilename}  {(s.size or 0) / 1e6:.1f}")

names = [s.rfilename for s in info.siblings]
for fn in ("README.md", "model.py"):
    if fn in names:
        path = hf_hub_download(REPO, fn)
        print(f"\n\n======== {fn} ========")
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            print(f.read())
    else:
        print(f"\n[missing] {fn}")