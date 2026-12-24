"""Data access for Sen1Floods11: CSV parsing, record building, scanning, Dataset."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import torch
from rasterio.warp import transform_bounds
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from config import (CHIP_SIZE, DIRS, IGNORE_INDEX, ROOT, SEED, SPLITS,
                    TRAIN_CROP)


# ----------------------------------------------------------------------------
# CSV handling
# ----------------------------------------------------------------------------
def find_csv(name: str) -> Path:
    """Locate a split CSV under ROOT (prefers ROOT/splits). Fails loudly if absent."""
    hits = sorted((ROOT / "splits").rglob(name)) if (ROOT / "splits").exists() else []
    if not hits:
        hits = sorted(ROOT.rglob(name))
    if not hits:
        raise FileNotFoundError(f"CSV '{name}' not found anywhere under {ROOT}")
    if len(hits) > 1:
        print(f"[warn] multiple copies of {name}: {[str(h) for h in hits]}; using {hits[0]}")
    return hits[0]


def read_csv_pairs(path: Path):
    """Header-less CSV with two columns: image,label."""
    pairs = []
    with open(path, "r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) != 2:
                raise ValueError(f"{path}: expected 2 columns, got {len(parts)}: {line!r}")
            pairs.append((parts[0], parts[1]))
    return pairs


def chip_id_from_image(name: str) -> str:
    stem = Path(name).stem
    for suf in ("_S1Hand", "_S1Weak"):
        if stem.endswith(suf):
            return stem[: -len(suf)]
    return stem


def build_records(assert_counts: bool = True):
    """Return (records, csv_paths). Each record is a dict describing one chip."""
    records, csv_paths = [], {}
    for split, (csv_name, img_key, lbl_key, expected, group) in SPLITS.items():
        csv_path = find_csv(csv_name)
        csv_paths[split] = str(csv_path)
        pairs = read_csv_pairs(csv_path)
        if assert_counts:
            assert len(pairs) == expected, (
                f"{split}: {csv_path.name} has {len(pairs)} rows, expected {expected}")
        for img, lbl in pairs:
            cid = chip_id_from_image(img)
            records.append(dict(
                uid=f"{split}:{cid}", split=split, group=group, id=cid,
                event=cid.split("_")[0],
                image_path=str(DIRS[img_key] / img),
                label_path=str(DIRS[lbl_key] / lbl),
            ))
    return records, csv_paths


def check_files_exist(records):
    missing = [r["image_path"] for r in records if not Path(r["image_path"]).is_file()]
    missing += [r["label_path"] for r in records if not Path(r["label_path"]).is_file()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} files missing; first 10:\n" + "\n".join(missing[:10]))


# ----------------------------------------------------------------------------
# Reading chips
# ----------------------------------------------------------------------------
def read_chip(image_path: str, label_path: str):
    """Return image (2,H,W) float32 and label (H,W) int16 (raw values, incl. -1)."""
    with rasterio.open(image_path) as src:
        img = src.read().astype(np.float32)
    with rasterio.open(label_path) as src:
        lab = src.read(1)
    lab = np.rint(lab).astype(np.int16) if lab.dtype.kind == "f" else lab.astype(np.int16)
    if img.ndim != 3 or img.shape[0] != 2:
        raise ValueError(f"{image_path}: expected 2 bands, got shape {img.shape}")
    if img.shape[1:] != lab.shape:
        raise ValueError(f"shape mismatch {img.shape} vs {lab.shape} for {image_path}")
    return img, lab


def scan_one(rec):
    """Header + statistics for a single chip (used for manifest and leakage checks)."""
    with rasterio.open(rec["image_path"]) as src:
        img = src.read().astype(np.float32)
        b, crs, dtype = src.bounds, src.crs, src.dtypes[0]
        h, w, cnt = src.height, src.width, src.count
    with rasterio.open(rec["label_path"]) as ls:
        lab = ls.read(1)
        lb, lcrs, lshape = ls.bounds, ls.crs, (ls.height, ls.width)
    if crs is not None:
        lon_min, lat_min, lon_max, lat_max = transform_bounds(
            crs, "EPSG:4326", b.left, b.bottom, b.right, b.top)
    else:
        lon_min = lat_min = lon_max = lat_max = np.nan

    fin_all = np.isfinite(img).all(axis=0)
    lab_valid = np.isin(lab, (0, 1))
    both = fin_all & lab_valid
    vals, cnts = np.unique(lab, return_counts=True)
    finite_vv = img[0][np.isfinite(img[0])]
    finite_vh = img[1][np.isfinite(img[1])] if cnt > 1 else np.array([])
    out = dict(rec)
    out.update(
        h=h, w=w, bands=cnt, dtype=dtype, crs=str(crs),
        left=b.left, bottom=b.bottom, right=b.right, top=b.top,
        lon_min=lon_min, lat_min=lat_min, lon_max=lon_max, lat_max=lat_max,
        nonfinite_frac=float(1.0 - fin_all.mean()),
        label_invalid_frac=float(1.0 - lab_valid.mean()),
        label_water_frac=float((lab[both] == 1).mean()) if both.any() else np.nan,
        n_valid_px=int(both.sum()),
        label_values=";".join(f"{int(v)}:{int(c)}" for v, c in zip(vals, cnts)),
        label_values_ok=bool(set(vals.tolist()) <= {-1, 0, 1}),
        vv_mean=float(finite_vv.mean()) if finite_vv.size else np.nan,
        vh_mean=float(finite_vh.mean()) if finite_vh.size else np.nan,
        geom_match=bool(lshape == (h, w) and lcrs == crs and
                        np.allclose([lb.left, lb.bottom, lb.right, lb.top],
                                    [b.left, b.bottom, b.right, b.top])),
    )
    return out


def scan_records(records, workers: int = 8, desc: str = "scan") -> pd.DataFrame:
    with ThreadPoolExecutor(max_workers=workers) as ex:
        rows = list(tqdm(ex.map(scan_one, records), total=len(records), desc=desc))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------------
class Sen1Floods11Dataset(Dataset):
    """
    Returns dict(image=(2,H,W) float32, label=(H,W) int64 with IGNORE_INDEX where
    the label is -1 or any radar band is non-finite, uid, event).
    Normalisation (mean/std, length-2 sequences) must come from TRAINING data only;
    if None the raw dB values are returned. Non-finite radar pixels are set to 0
    after normalisation. Augmentation (random crop, flips, 90-degree rotations) is
    applied only when train=True.
    """

    def __init__(self, records, train=False, mean=None, std=None,
                 crop_size=TRAIN_CROP):
        self.records = list(records)
        self.train = train
        self.crop_size = crop_size
        self.mean = None if mean is None else torch.tensor(mean, dtype=torch.float32).view(2, 1, 1)
        self.std = None if std is None else torch.tensor(std, dtype=torch.float32).view(2, 1, 1)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        rec = self.records[i]
        img, lab = read_chip(rec["image_path"], rec["label_path"])
        fin = np.isfinite(img).all(axis=0)
        img = np.where(np.isfinite(img), img, 0.0).astype(np.float32)
        lab = lab.astype(np.int64)
        lab[(lab != 0) & (lab != 1)] = IGNORE_INDEX
        lab[~fin] = IGNORE_INDEX

        x = torch.from_numpy(img)
        y = torch.from_numpy(lab)
        fin_t = torch.from_numpy(fin)
        if self.mean is not None:
            x = (x - self.mean) / self.std
        x = x * fin_t.unsqueeze(0)          # non-finite pixels -> 0

        if self.train:
            x, y = self._augment(x, y)
        return dict(image=x.contiguous(), label=y.contiguous(),
                    uid=rec["uid"], event=rec["event"])

    def _augment(self, x, y):
        H, W = y.shape
        c = self.crop_size
        if c and H > c and W > c:
            top = int(torch.randint(0, H - c + 1, (1,)))
            left = int(torch.randint(0, W - c + 1, (1,)))
            x = x[:, top:top + c, left:left + c]
            y = y[top:top + c, left:left + c]
        if torch.rand(1) < 0.5:
            x, y = x.flip(2), y.flip(1)
        if torch.rand(1) < 0.5:
            x, y = x.flip(1), y.flip(0)
        k = int(torch.randint(0, 4, (1,)))
        if k:
            x, y = torch.rot90(x, k, (1, 2)), torch.rot90(y, k, (0, 1))
        return x, y


def _worker_init(worker_id):
    s = (SEED + worker_id) % (2 ** 32)
    np.random.seed(s)


def make_loader(dataset, batch_size, shuffle, num_workers=2, seed=SEED):
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, pin_memory=torch.cuda.is_available(),
                      worker_init_fn=_worker_init, generator=g,
                      persistent_workers=num_workers > 0, drop_last=False)