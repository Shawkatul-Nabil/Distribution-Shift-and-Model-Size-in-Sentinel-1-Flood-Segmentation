import sys
from pathlib import Path
from collections import Counter
from PIL import Image
import numpy as np

root = Path(sys.argv[1])
files = [p for p in root.rglob("*") if p.is_file()]
print("File types:", Counter(p.suffix.lower() for p in files))
print("Per folder:", Counter(str(p.parent.relative_to(root)) for p in files))

images = [p for p in files if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
if images:  # YOLO-style
    def key(p):  # matches images/x/a.jpg with labels/x/a.txt
        parts = [s for s in p.relative_to(root).with_suffix("").parts
                 if s not in ("images", "labels")]
        return tuple(parts)

    labels = {key(p): p for p in files if p.suffix == ".txt"}
    c = Counter()
    for img in images:
        try:
            with Image.open(img) as im:
                im.verify()
        except Exception:
            c["corrupt"] += 1
            continue
        lab = labels.get(key(img))
        if lab is None:
            c["no label file"] += 1
        elif not lab.read_text().strip():
            c["empty label (background)"] += 1
        else:
            c["labeled"] += 1
    print("Images:", len(images), dict(c))

tifs = [p for p in files if p.suffix.lower() in {".tif", ".tiff"}]
if tifs:  # SAR chips and masks
    import rasterio
    c = Counter()
    for p in tifs:
        try:
            with rasterio.open(p) as src:
                a = src.read().astype("float32")
                nodata = src.nodata
            bad = ~np.isfinite(a)
            if nodata is not None:
                bad |= a == nodata
            frac = bad.mean()
            c["all invalid" if frac == 1 else "over 50% invalid" if frac > 0.5 else "ok"] += 1
        except Exception:
            c["corrupt"] += 1
    print("TIFFs (images and masks counted separately):", len(tifs), dict(c))