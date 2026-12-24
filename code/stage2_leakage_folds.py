"""Stage 2: leakage checks, weak-chip cleaning, pretrain split, grouped CV folds,
normalisation statistics and class weights (training data only)."""
import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from tqdm import tqdm

from config import SEED, out_dir
from data import read_chip

OVERLAP_TOL = 1e-6      # degrees; intersection width AND height must exceed this
NEIGHBOUR_BUF = 1e-4    # degrees (~11 m); touching / within this gap counts as neighbour
WEAK_VAL_FRAC = 0.15
HAND_ORDER = ["hand_train", "hand_valid", "hand_test", "bolivia"]


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def hash_all(df, workers):
    def one(i):
        return sha256_file(df.image_path.iloc[i]), sha256_file(df.label_path.iloc[i])
    with ThreadPoolExecutor(max_workers=workers) as ex:
        res = list(tqdm(ex.map(one, range(len(df))), total=len(df), desc="hash"))
    return [r[0] for r in res], [r[1] for r in res]


def boxes(df):
    return df[["lon_min", "lat_min", "lon_max", "lat_max"]].to_numpy(dtype=np.float64)


def box_pairs(A, B, mode, chunk=256):
    """All (i, j) with box A[i] vs B[j] overlapping (mode='overlap') or neighbouring."""
    out = []
    for s in range(0, len(A), chunk):
        a = A[s:s + chunk]
        dx = np.minimum(a[:, None, 2], B[None, :, 2]) - np.maximum(a[:, None, 0], B[None, :, 0])
        dy = np.minimum(a[:, None, 3], B[None, :, 3]) - np.maximum(a[:, None, 1], B[None, :, 1])
        if mode == "overlap":
            m = (dx > OVERLAP_TOL) & (dy > OVERLAP_TOL)
        else:
            m = (dx >= -NEIGHBOUR_BUF) & (dy >= -NEIGHBOUR_BUF)
        ii, jj = np.nonzero(m)
        out.append(np.stack([ii + s, jj], axis=1))
    return np.concatenate(out) if out else np.zeros((0, 2), dtype=int)


def components(n, edges):
    if len(edges) == 0:
        return np.arange(n)
    e = np.asarray(edges)
    g = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    return connected_components(g, directed=False)[1]


def print_section(t):
    print(f"\n== {t} ==")


# ----------------------------------------------------------------------------
# Weak pretrain split (spatially separate)
# ----------------------------------------------------------------------------
def pick_groups(groups, sizes, frac, rng, max_single=0.25):
    """Shuffle groups, add to validation until frac of chips reached."""
    n = sum(sizes[g] for g in groups)
    order = list(groups)
    rng.shuffle(order)
    chosen, tot = [], 0
    for g in order:
        if tot >= frac * n:
            break
        if sizes[g] > max_single * n:
            continue
        if tot + sizes[g] <= 1.5 * frac * n:
            chosen.append(g)
            tot += sizes[g]
    return chosen


def split_weak(R, smoke, rng):
    """R: dataframe of remaining weak chips. Returns boolean array val_mask."""
    ev_sizes = R.event.value_counts().to_dict()
    chosen = pick_groups(list(ev_sizes), ev_sizes, WEAK_VAL_FRAC, rng)
    val = R.event.isin(chosen).to_numpy()
    if 0 < val.sum() < len(R):
        print(f"  held-out events (pretrain-val): {chosen}")
        return val
    print("  [warn] event-level split not possible; falling back to spatial components")
    pairs = box_pairs(boxes(R), boxes(R), "neighbour")
    pairs = pairs[pairs[:, 0] < pairs[:, 1]]
    comp = components(len(R), pairs)
    sizes = pd.Series(comp).value_counts().to_dict()
    chosen = pick_groups(list(sizes), sizes, WEAK_VAL_FRAC, rng)
    val = np.isin(comp, chosen)
    if 0 < val.sum() < len(R):
        return val
    if smoke:
        print("  [warn][smoke] forcing one chip into pretrain-val")
        val = np.zeros(len(R), dtype=bool)
        val[0] = True
        return val
    raise RuntimeError("Could not form a spatially separate pretrain-validation set")


# ----------------------------------------------------------------------------
# Folds
# ----------------------------------------------------------------------------
def assign_folds(pool, comp, k, seed):
    """Greedy: place each group (largest first) in the fold where it INCREASES the
    imbalance (per-event counts + fold size) the least."""
    events = sorted(pool.event.unique())
    eidx = {e: i for i, e in enumerate(events)}
    ncomp = int(comp.max()) + 1
    comp_ev = np.zeros((ncomp, len(events)))
    for c, e in zip(comp, pool.event):
        comp_ev[c, eidx[e]] += 1
    sizes = comp_ev.sum(1)
    n = len(pool)
    target_e = comp_ev.sum(0) / k
    target_n = n / k
    w_e = 1.0 / np.maximum(target_e, 1.0)
    rng = np.random.RandomState(seed)
    perm = rng.permutation(ncomp)
    order = perm[np.argsort(-sizes[perm], kind="stable")]
    fold_ev = np.zeros((k, len(events)))
    fold_n = np.zeros(k)
    comp_fold = np.zeros(ncomp, dtype=int)
    for c in order:
        deltas = []
        for f in range(k):
            before = (w_e * (fold_ev[f] - target_e) ** 2).sum() + (fold_n[f] - target_n) ** 2 / target_n
            after = (w_e * (fold_ev[f] + comp_ev[c] - target_e) ** 2).sum() \
                + (fold_n[f] + sizes[c] - target_n) ** 2 / target_n
            deltas.append(after - before)
        f = int(np.argmin(deltas))
        comp_fold[c] = f
        fold_ev[f] += comp_ev[c]
        fold_n[f] += sizes[c]
    return comp_fold[comp]


# ----------------------------------------------------------------------------
# Normalisation statistics (training data only)
# ----------------------------------------------------------------------------
def chip_stats(rec):
    img, lab = read_chip(rec["image_path"], rec["label_path"])
    fin = np.isfinite(img).all(axis=0)
    x = img[:, fin].astype(np.float64)
    return dict(uid=rec["uid"], n=int(fin.sum()), s1=x.sum(axis=1), s2=(x ** 2).sum(axis=1),
                n_land=int(((lab == 0) & fin).sum()), n_water=int(((lab == 1) & fin).sum()))


def aggregate(stats):
    n = sum(s["n"] for s in stats)
    s1 = sum(s["s1"] for s in stats)
    s2 = sum(s["s2"] for s in stats)
    land = sum(s["n_land"] for s in stats)
    water = sum(s["n_water"] for s in stats)
    valid = land + water
    if n == 0 or land == 0 or water == 0:
        return dict(n_chips=len(stats), n_finite_px=int(n), mean=None, std=None,
                    n_land_px=int(land), n_water_px=int(water), water_fraction=None,
                    class_weights=None, degenerate=True)
    mean = s1 / n
    std = np.sqrt(np.maximum(s2 / n - mean ** 2, 1e-12))
    return dict(n_chips=len(stats), n_finite_px=int(n),
                mean=[float(m) for m in mean], std=[float(s) for s in std],
                n_land_px=int(land), n_water_px=int(water),
                water_fraction=float(water / valid),
                class_weights=[float(valid / (2 * land)), float(valid / (2 * water))],
                degenerate=False)


def fmt(d):
    if d["degenerate"]:
        return (f"chips={d['n_chips']} DEGENERATE (land px={d['n_land_px']}, "
                f"water px={d['n_water_px']}); no stats")
    return (f"chips={d['n_chips']} mean(VV,VH)={np.round(d['mean'], 3).tolist()} "
            f"std={np.round(d['std'], 3).tolist()} water={d['water_fraction']:.4f} "
            f"class_weights(land,water)={np.round(d['class_weights'], 3).tolist()}")


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    smoke = args.smoke
    out = out_dir(smoke)
    rng = np.random.RandomState(SEED)
    k = 2 if smoke else 5
    report = {"smoke": smoke}

    man = pd.read_csv(out / "manifest.csv")
    if not smoke:
        if len(man) != 4512:
            raise SystemExit(f"manifest has {len(man)} rows; run the FULL 'python stage1_check.py' first")
        exp = {"weak_train": 4066, "hand_train": 252, "hand_valid": 89, "hand_test": 90, "bolivia": 15}
        got = man.split.value_counts().to_dict()
        assert got == exp, f"split counts {got} != {exp}"
    print(f"manifest rows: {len(man)}  (smoke={smoke}, folds={k})")

    # ---------------- duplicates ----------------
    print_section("Hashing files")
    man["image_sha"], man["label_sha"] = hash_all(man, args.workers)

    print_section("Duplicate IDs")
    dup_within = man.groupby("split").id.apply(lambda s: int(s.duplicated().sum()))
    print("  duplicated IDs within each split:", dup_within.to_dict())
    nsplit = man.groupby("id").split.nunique()
    cross = nsplit[nsplit > 1].index.tolist()
    print(f"  IDs present in more than one split: {len(cross)}")
    for cid in cross[:10]:
        print("   ", cid, man.loc[man.id == cid, "split"].tolist())
    report["dup_ids_within_split"] = dup_within.to_dict()
    report["ids_in_multiple_splits"] = len(cross)

    print_section("Duplicate file hashes")
    g = man.groupby("image_sha").uid.apply(list)
    img_dups = g[g.apply(len) > 1]
    print(f"  identical IMAGE files: {len(img_dups)} groups")
    for u in img_dups.head(10):
        print("   ", u)
    gl = man.groupby("label_sha").uid.apply(list)
    print(f"  identical LABEL files: {int((gl.apply(len) > 1).sum())} groups "
          f"(informational; all-zero labels can legitimately coincide)")
    report["identical_image_groups"] = int(len(img_dups))

    # ---------------- roles ----------------
    man["role"] = ""
    man.loc[man.split.isin(["hand_train", "hand_valid"]), "role"] = "cv"
    man.loc[man.split == "hand_test", "role"] = "test"
    man.loc[man.split == "bolivia", "role"] = "bolivia"
    hand = man[man.group == "hand"].reset_index()
    wk_idx = man.index[man.split == "weak_train"].to_numpy()
    weak = man.loc[wk_idx]

    print_section("Weak-chip cleaning")
    f_dup_hand = weak.image_sha.isin(set(hand.image_sha)).to_numpy()
    f_dup_weak = weak.image_sha.duplicated(keep="first").to_numpy()
    f_id = weak.id.isin(set(hand.id)).to_numpy()
    pr = box_pairs(boxes(weak), boxes(hand), "overlap")
    f_overlap = np.zeros(len(weak), dtype=bool)
    f_overlap[np.unique(pr[:, 0])] = True
    bol_events = set(man.loc[man.split == "bolivia", "event"])
    f_bol = weak.event.isin(bol_events).to_numpy()
    nb = box_pairs(boxes(weak), boxes(hand), "neighbour")
    n_touch_only = len(set(nb[:, 0]) - set(pr[:, 0]))
    flags = [("removed_dup_hash_hand", f_dup_hand), ("removed_dup_hash_weak", f_dup_weak),
             ("removed_same_id_as_hand", f_id), ("removed_overlap_hand", f_overlap),
             ("removed_bolivia_event", f_bol)]
    role_w = np.array([""] * len(weak), dtype=object)
    for name, f in reversed(flags):          # first flag has priority
        role_w[f] = name
    for name, f in flags:
        print(f"  {name:26s} flagged (independent count): {int(f.sum())}")
    print("  weak chips overlapping a hand chip, by hand split:")
    for s in HAND_ORDER:
        js = np.nonzero((hand.split == s).to_numpy())[0]
        n_s = len(set(pr[np.isin(pr[:, 1], js), 0]))
        print(f"    {s:11s} {n_s}")
        report[f"weak_overlapping_{s}"] = n_s
    print(f"  weak chips only touching/near (not overlapping) a hand chip, kept: {n_touch_only}")
    print(f"  total weak chips removed: {int((role_w != '').sum())} of {len(weak)}")
    report["weak_removed_total"] = int((role_w != "").sum())
    report["weak_touching_only_kept"] = int(n_touch_only)
    report["weak_flag_counts"] = {n: int(f.sum()) for n, f in flags}

    print_section("Pretrain train / validation split (weak, spatially separate)")
    remain = np.nonzero(role_w == "")[0]
    R = weak.iloc[remain].reset_index(drop=True)
    val = split_weak(R, smoke, rng)
    tr_pos, va_pos = np.nonzero(~val)[0], np.nonzero(val)[0]
    npairs = box_pairs(boxes(R.iloc[tr_pos]), boxes(R.iloc[va_pos]), "neighbour")
    drop_tr = np.unique(npairs[:, 0]) if len(npairs) else np.array([], dtype=int)
    role_r = np.array(["pretrain_train"] * len(R), dtype=object)
    role_r[va_pos] = "pretrain_val"
    role_r[tr_pos[drop_tr]] = "removed_neighbour_of_val"
    role_w[remain] = role_r
    man.loc[wk_idx, "role"] = role_w
    for r in ["pretrain_train", "pretrain_val", "removed_neighbour_of_val"]:
        print(f"  {r:26s} {int((man.role == r).sum())}")
    print("  events in pretrain_train:", man[man.role == "pretrain_train"].event.value_counts().to_dict())
    print("  events in pretrain_val:  ", man[man.role == "pretrain_val"].event.value_counts().to_dict())
    assert (man.loc[man.role.isin(["pretrain_train", "pretrain_val"]), "event"].isin(bol_events)).sum() == 0
    report["pretrain_counts"] = {r: int((man.role == r).sum()) for r in
                                 ["pretrain_train", "pretrain_val", "removed_neighbour_of_val"]}

    # ---------------- hand-split overlap report ----------------
    print_section("Spatial overlap among hand-labelled splits")
    rows, pair_rows = [], []
    for ia, sa in enumerate(HAND_ORDER):
        for sb in HAND_ORDER[ia:]:
            A = hand[hand.split == sa]
            B = hand[hand.split == sb]
            for mode in ("overlap", "neighbour"):
                p = box_pairs(boxes(A), boxes(B), mode)
                if sa == sb:
                    p = p[p[:, 0] < p[:, 1]]
                for i, j in p:
                    pair_rows.append(dict(mode=mode, split_a=sa, uid_a=A.uid.iloc[i],
                                          split_b=sb, uid_b=B.uid.iloc[j]))
                rows.append(dict(a=sa, b=sb, mode=mode, n_pairs=len(p),
                                 chips_a=len(set(p[:, 0])), chips_b=len(set(p[:, 1]))))
    ov = pd.DataFrame(rows)
    print(ov.to_string(index=False))
    pd.DataFrame(pair_rows).to_csv(out / "hand_overlap_pairs.csv", index=False)
    report["hand_overlap"] = ov.to_dict(orient="records")
    cross_ov = ov[(ov.a != ov.b) & (ov["mode"] == "overlap") & (ov.n_pairs > 0)]
    if len(cross_ov):
        print("\n  [ATTENTION] overlapping chips exist ACROSS hand splits (see table). "
              "Nothing was removed automatically. Tell me how to handle it before Stage 4.")
    else:
        print("\n  No overlapping chips across different hand splits.")

    # ---------------- Bolivia checks ----------------
    print_section("Bolivia exclusion checks")
    cv_mask = man.role == "cv"
    assert not man.loc[cv_mask, "event"].isin(bol_events).any(), "Bolivia event inside CV pool"
    bol = man[man.split == "bolivia"]
    assert not man.loc[man.role.isin(["pretrain_train", "pretrain_val", "cv"]), "uid"] \
        .isin(bol.uid).any(), "a Bolivia chip has a training/validation role"
    pre_like = man[man.role.isin(["pretrain_train", "pretrain_val"])]
    pb_pre = box_pairs(boxes(pre_like), boxes(bol), "overlap")
    n_pre = len(set(pb_pre[:, 0])) if len(pb_pre) else 0
    print(f"  weak pretrain chips overlapping a Bolivia chip: {n_pre}")
    if n_pre:
        raise SystemExit("Weak pretrain chips overlap Bolivia; this should be impossible after cleaning.")
    cv_like = man[cv_mask]
    pb_cv = box_pairs(boxes(cv_like), boxes(bol), "overlap")
    n_cv = len(set(pb_cv[:, 0])) if len(pb_cv) else 0
    print(f"  CV-pool (hand train/valid) chips overlapping a Bolivia chip: {n_cv}")
    if n_cv:
        print("  [ATTENTION] some CV-pool chips overlap Bolivia. Nothing removed; tell me how to handle it.")
    print("  Bolivia chips are never assigned a training or validation role: OK")
    report["pretrain_overlapping_bolivia"] = n_pre
    report["cv_overlapping_bolivia"] = n_cv

    # ---------------- folds ----------------
    print_section(f"{k}-fold grouped, event-balanced CV on train+valid")
    pool = man[cv_mask].reset_index()                   # 'index' = row in man
    if not smoke:
        assert len(pool) == 341, f"CV pool has {len(pool)} chips, expected 341"
    pp = box_pairs(boxes(pool), boxes(pool), "neighbour")
    pp = pp[pp[:, 0] < pp[:, 1]]
    edges = [tuple(e) for e in pp]
    sha_groups = pool.groupby("image_sha").apply(lambda d: list(d.index))
    n_hash_edges = 0
    for idxs in sha_groups:
        for a in idxs[1:]:
            edges.append((idxs[0], a))
            n_hash_edges += 1
    comp = components(len(pool), edges)
    ncomp = int(comp.max()) + 1
    print(f"  chips: {len(pool)}  neighbour/overlap pairs: {len(pp)}  hash-duplicate links: {n_hash_edges}")
    print(f"  spatial groups (components): {ncomp}; largest group: {np.bincount(comp).max()} chips")
    if ncomp < k:
        if smoke:
            k = ncomp
            print(f"  [warn][smoke] only {ncomp} groups, using k={k}")
        else:
            raise RuntimeError(f"fewer groups ({ncomp}) than folds ({k})")
    fold = assign_folds(pool, comp, k, SEED)
    pool["fold"] = fold
    assert all((fold[a] == fold[b]) for a, b in edges), "linked chips ended up in different folds"
    print("  verified: no overlapping/neighbouring/duplicate chips cross folds")
    ctab = pd.crosstab(pool.event, pool.fold)
    ctab.loc["TOTAL"] = ctab.sum()
    print("\n  chips per event x fold:")
    print(ctab.to_string())
    pool["water_px"] = pool.label_water_frac.fillna(0) * pool.n_valid_px
    fs = pool.groupby("fold").agg(chips=("uid", "size"), valid_px=("n_valid_px", "sum"),
                                  water_px=("water_px", "sum"))
    fs["water_frac"] = fs.water_px / fs.valid_px.replace(0, np.nan)
    print("\n  per-fold pixel statistics:")
    print(fs.round(4).to_string())
    report["fold_sizes"] = {int(f): int(n) for f, n in pool.fold.value_counts().sort_index().items()}
    report["n_folds"] = k
    man["fold"] = -1
    man.loc[pool["index"].to_numpy(), "fold"] = pool.fold.to_numpy()

    # ---------------- normalisation + class weights ----------------
    print_section("Normalisation and class weights (training data only)")
    recs = man.to_dict(orient="records")
    need = [r for r in recs if r["role"] in ("pretrain_train", "cv")]
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        stats = list(tqdm(ex.map(chip_stats, need), total=len(need), desc="stats"))
    by_uid = {s["uid"]: s for s in stats}
    pre = [by_uid[r["uid"]] for r in recs if r["role"] == "pretrain_train"]
    norm = {"pretrain_train": aggregate(pre), "note":
            "mean/std from pretrain_train weak chips, used for ALL stages; "
            "fold stats are for reference and loss class weights."}
    norm["folds"] = []
    for f in range(k):
        tr = [by_uid[r["uid"]] for r in recs if r["role"] == "cv" and r["fold"] != f]
        d = aggregate(tr)
        d["fold"] = f
        norm["folds"].append(d)
    if norm["pretrain_train"]["degenerate"] or (not smoke and any(d["degenerate"] for d in norm["folds"])):
        raise SystemExit("A training set has no land or no water pixels; cannot compute statistics.")
    norm["used_mean"] = norm["pretrain_train"]["mean"]
    norm["used_std"] = norm["pretrain_train"]["std"]
    print("  pretrain_train:", fmt(norm["pretrain_train"]))
    for d in norm["folds"]:
        print(f"  fold {d['fold']} train:", fmt(d))
    if smoke and any(d["degenerate"] for d in norm["folds"]):
        print("  [warn][smoke] a fold training set is degenerate because the smoke sample is tiny; "
              "this cannot happen with the full data (full mode would stop here).")
    with open(out / "normalization.json", "w") as fh:
        json.dump(norm, fh, indent=2)

    # ---------------- save ----------------
    keep = ["uid", "split", "group", "id", "event", "role", "fold", "image_path", "label_path",
            "lon_min", "lat_min", "lon_max", "lat_max", "n_valid_px", "label_water_frac",
            "image_sha", "label_sha"]
    man[keep].to_csv(out / "splits.csv", index=False)
    print_section("Final role counts")
    print(man.role.value_counts().to_string())
    report["role_counts"] = man.role.value_counts().to_dict()
    with open(out / "stage2_report.json", "w") as fh:
        json.dump(report, fh, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(f"\nSTAGE 2 {'SMOKE ' if smoke else ''}COMPLETE. Files in {out}:")
    print("  splits.csv  normalization.json  hand_overlap_pairs.csv  stage2_report.json")


if __name__ == "__main__":
    main()