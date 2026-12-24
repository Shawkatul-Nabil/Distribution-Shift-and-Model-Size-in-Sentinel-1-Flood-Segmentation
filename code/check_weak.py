from pathlib import Path
from collections import Counter
import numpy as np, rasterio

base = Path("data/flood_events/WeaklyLabeled")
LABEL = "S2IndexLabelWeak"   # or "S1OtsuLabelWeak"
key = lambda p: "_".join(p.stem.split("_")[:2])

print("Listing files...", flush=True)
labels = {key(p): p for p in (base / LABEL).glob("*.tif")}
images = sorted((base / "S1Weak").glob("*.tif"))
print(f"Found {len(images)} images and {len(labels)} labels", flush=True)

c, values, keep = Counter(), set(), []
for i, img in enumerate(images, 1):
    if i == 1 or i % 100 == 0:
        print(f"checking {i}/{len(images)}", flush=True)

    k = key(img)
    if k.startswith("Bolivia"):
        c["Bolivia held out"] += 1
        continue
    if k not in labels:
        c["no label"] += 1
        continue

    try:
        with rasterio.open(img) as s:
            x = s.read()
        with rasterio.open(labels[k]) as s:
            y = s.read(1)
    except Exception as e:
        c["corrupt"] += 1
        print("corrupt:", img.name, e, flush=True)
        continue

    values.update(np.unique(y).tolist())
    valid = np.isin(y, [0, 1]) & np.isfinite(x).all(axis=0)
    if valid.mean() < 0.5:
        c["over 50% invalid"] += 1
        continue

    c["usable"] += 1
    keep.append(f"{img.name},{labels[k].name}")

out = f"weak_train_{LABEL}.csv"
Path(out).write_text("\n".join(keep))
print("\nResult:", dict(c))
print("Label values found:", sorted(values)[:20])
print("Saved:", out)