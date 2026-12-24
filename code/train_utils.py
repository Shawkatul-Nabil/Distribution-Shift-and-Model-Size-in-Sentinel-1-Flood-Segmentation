"""Training utilities for Stage 4: hyper-parameters, metrics, evaluation, resumable training."""
import json
import math
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from config import IGNORE_INDEX, set_seed
from data import Sen1Floods11Dataset, make_loader
from models import build_model, count_params, train_crop

warnings.filterwarnings("ignore", message=".*lr_scheduler.*")

EFF_BATCH = 16            # effective batch via gradient accumulation (same for every model)
MIN_LR_FRAC = 0.01
GRAD_CLIP = 1.0
FINETUNE_LR_FACTOR = 0.1  # fine-tuning uses 0.1 x the pretraining learning rate

# Untuned defaults (no model was tuned on test or Bolivia). batch = per-step micro-batch.
HP = {
    "segformer":       dict(lr=2e-4, wd=0.01, batch=8, pre_epochs=40, cv_epochs=40, amp="fp16"),
    "mask2former":     dict(lr=1e-4, wd=0.05, batch=4, pre_epochs=25, cv_epochs=30, amp="bf16"),
    "radiance":        dict(lr=5e-4, wd=0.05, batch=8, pre_epochs=25, cv_epochs=30, amp="fp16"),
    "db_sen1floodnet": dict(lr=5e-4, wd=0.01, batch=8, pre_epochs=40, cv_epochs=40, amp="fp16"),
    "polarfusenet":    dict(lr=1e-3, wd=0.01, batch=8, pre_epochs=40, cv_epochs=40, amp="fp16"),
}
RADIANCE_ENCODER_LR_MULT = 0.1


def amp_dtype(name):
    return torch.bfloat16 if HP[name]["amp"] == "bf16" else torch.float16


# ----------------------------------------------------------------------------
# Metrics from a confusion matrix over valid pixels (class 1 = water)
# ----------------------------------------------------------------------------
def metrics_from_conf(c):
    tp, fp, fn, tn = [float(v) for v in c]
    n = tp + fp + fn + tn

    def div(a, b):
        return a / b if b > 0 else float("nan")
    iou_w = div(tp, tp + fp + fn)
    iou_l = div(tn, tn + fp + fn)
    po = div(tp + tn, n)
    pe = div((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp), n * n)
    return dict(iou_water=iou_w, iou_land=iou_l, miou=np.nanmean([iou_w, iou_l]),
                precision=div(tp, tp + fp), recall=div(tp, tp + fn),
                f1=div(2 * tp, 2 * tp + fp + fn), accuracy=po,
                kappa=div(po - pe, 1 - pe), tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn))


@torch.no_grad()
def evaluate(model, loader, device, amp):
    """Returns metrics dict + 'val_loss' (class-weighted pixel CE of the final 2-class output;
    comparable across models, not the models' own training objectives)."""
    model.eval()
    conf = np.zeros(4, dtype=np.int64)
    loss_sum, n_valid = 0.0, 0
    for b in loader:
        x = b["image"].to(device, non_blocking=True)
        y = b["label"].to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=amp):
            lg = model(x)
        nv = int((y != IGNORE_INDEX).sum())
        if nv == 0:
            continue
        loss_sum += float(model._ce(lg, y)) * nv
        n_valid += nv
        pred = lg.float().argmax(1)
        conf += np.array([int(((pred == 1) & (y == 1)).sum()), int(((pred == 1) & (y == 0)).sum()),
                          int(((pred == 0) & (y == 1)).sum()), int(((pred == 0) & (y == 0)).sum())])
    m = metrics_from_conf(conf)
    m["val_loss"] = loss_sum / max(n_valid, 1)
    return m


@torch.no_grad()
def predict_probs(model, loader, device, amp):
    """Water probability (softmax) per pixel, float16, in loader order."""
    model.eval()
    uids, out = [], []
    for b in loader:
        x = b["image"].to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=amp):
            lg = model(x)
        out.append(torch.softmax(lg.float(), 1)[:, 1].half().cpu().numpy())
        uids += list(b["uid"])
    return uids, np.concatenate(out)


# ----------------------------------------------------------------------------
def param_groups(model, name, lr, wd):
    parts = [(model, 1.0)]
    if name == "radiance":
        parts = [(model.encoder, RADIANCE_ENCODER_LR_MULT), (model.head, 1.0)]
    groups = []
    for mod, mult in parts:
        dec = [p for p in mod.parameters() if p.requires_grad and p.ndim > 1]
        nod = [p for p in mod.parameters() if p.requires_grad and p.ndim <= 1]
        if dec:
            groups.append(dict(params=dec, lr=lr * mult, weight_decay=wd))
        if nod:
            groups.append(dict(params=nod, lr=lr * mult, weight_decay=0.0))
    n_grouped = sum(p.numel() for g in groups for p in g["params"])
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert n_grouped == n_train, "optimizer groups do not cover all trainable parameters"
    return groups


def make_scheduler(opt, total_steps, warm_steps):
    def f(step):
        if step < warm_steps:
            return (step + 1) / max(warm_steps, 1)
        prog = (step - warm_steps) / max(total_steps - warm_steps, 1)
        return MIN_LR_FRAC + (1 - MIN_LR_FRAC) * 0.5 * (1 + math.cos(math.pi * min(prog, 1.0)))
    return torch.optim.lr_scheduler.LambdaLR(opt, f)


def atomic_save(obj, path):
    tmp = str(path) + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


# ----------------------------------------------------------------------------
def train_phase(name, run_dir, train_recs, val_recs, init_path, epochs, lr, warmup_epochs,
                class_weights, mean, std, workers, patience, repeat, seed, tag):
    """Resumable training. Selects the epoch with the best validation water IoU.
    Never accepts test or Bolivia records."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    done_path = run_dir / "done.json"
    if done_path.exists():
        print(f"[{tag}] already complete -> skipped ({done_path})")
        with open(done_path) as f:
            return json.load(f)

    allowed = {"pretrain_train", "pretrain_val", "cv"}
    assert all(r["role"] in allowed for r in train_recs + val_recs), \
        "training/validation may only use pretrain_train, pretrain_val or cv chips"
    assert not ({r["uid"] for r in train_recs} & {r["uid"] for r in val_recs}), \
        "train and validation sets overlap"

    set_seed(seed)
    device = "cuda"
    hp = HP[name]
    batch = hp["batch"]
    accum = max(1, EFF_BATCH // batch)
    amp = amp_dtype(name)
    use_scaler = amp == torch.float16

    ds_tr = Sen1Floods11Dataset(train_recs * repeat, train=True, mean=mean, std=std,
                                crop_size=train_crop(name))
    ds_va = Sen1Floods11Dataset(val_recs, train=False, mean=mean, std=std)
    ld_tr = make_loader(ds_tr, batch, True, workers, seed)
    ld_va = make_loader(ds_va, 4, False, max(1, workers // 2), seed)

    model = build_model(name, None, class_weights=class_weights, norm=(mean, std)).to(device)
    if init_path is not None:
        model.load_state_dict(torch.load(init_path, map_location="cpu", weights_only=True))
    opt = torch.optim.AdamW(param_groups(model, name, lr, hp["wd"]), betas=(0.9, 0.999))
    steps_per_epoch = math.ceil(math.ceil(len(ds_tr) / batch) / accum)
    sched = make_scheduler(opt, epochs * steps_per_epoch, warmup_epochs * steps_per_epoch)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    sig = dict(name=name, lr=lr, epochs=epochs, warmup=warmup_epochs, batch=batch, accum=accum,
               repeat=repeat, n_train=len(train_recs), n_val=len(val_recs), seed=seed,
               init=init_path is not None)
    last_path, best_path = run_dir / "last.pt", run_dir / "best.pt"
    start, best_iou, best_epoch, bad_epochs, history = 0, -1.0, -1, 0, []
    if last_path.exists():
        ck = torch.load(last_path, map_location="cpu", weights_only=False)
        if ck["sig"] != sig:
            raise RuntimeError(f"{last_path} was made with a different configuration:\n"
                               f"  saved: {ck['sig']}\n  now:   {sig}\n"
                               f"Delete the folder {run_dir} to start this phase again.")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        start, best_iou, best_epoch = ck["epoch"] + 1, ck["best_iou"], ck["best_epoch"]
        bad_epochs, history = ck["bad_epochs"], ck["history"]
        print(f"[{tag}] RESUMING from epoch {start} (best IoU so far {best_iou:.4f} @ {best_epoch})")
        del ck

    print(f"[{tag}] {name}: {count_params(model):.2f}M params | train {len(train_recs)} chips x{repeat} "
          f"| val {len(val_recs)} | batch {batch} x accum {accum} | amp {HP[name]['amp']} "
          f"| lr {lr:g} | epochs {epochs} | crop {train_crop(name)} | cw {np.round(class_weights, 3).tolist()}")
    t_start = time.time()
    stopped_early = False
    for epoch in range(start, epochs):
        t0 = time.time()
        ld_tr.generator.manual_seed(seed * 1000 + epoch)
        torch.manual_seed(seed * 1000 + epoch)
        model.train()
        opt.zero_grad(set_to_none=True)
        run_loss, n_ok, n_bad, n_skip, pending = 0.0, 0, 0, 0, 0

        def do_step():
            nonlocal n_skip, pending
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            if use_scaler:
                before = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                if scaler.get_scale() < before:
                    n_skip += 1
            elif torch.isfinite(gn):
                opt.step()
            else:
                n_skip += 1
            opt.zero_grad(set_to_none=True)
            sched.step()
            pending = 0

        for b in tqdm(ld_tr, desc=f"{tag} ep{epoch + 1}/{epochs}", leave=False, mininterval=5):
            x = b["image"].to(device, non_blocking=True)
            y = b["label"].to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=amp):
                loss = model.compute_loss(x, y)
            if not torch.isfinite(loss):
                n_bad += 1
                continue
            scaler.scale(loss / accum).backward()
            run_loss += float(loss)
            n_ok += 1
            pending += 1
            if pending == accum:
                do_step()
        if pending:
            do_step()
        if n_ok == 0 or n_bad > 0.05 * (n_ok + n_bad):
            raise RuntimeError(f"[{tag}] {n_bad} of {n_ok + n_bad} batches had a non-finite loss")

        m = evaluate(model, ld_va, device, amp)
        iou = m["iou_water"] if m["iou_water"] == m["iou_water"] else -1.0
        rec = dict(epoch=epoch + 1, train_loss=run_loss / n_ok, bad_batches=n_bad,
                   skipped_steps=n_skip, lr_end=sched.get_last_lr()[-1], seconds=time.time() - t0, **m)
        history.append(rec)
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
        improved = iou > best_iou
        if improved:
            best_iou, best_epoch, bad_epochs = iou, epoch + 1, 0
            atomic_save(model.state_dict(), best_path)
        else:
            bad_epochs += 1
        print(f"[{tag}] ep {epoch + 1:3d}/{epochs} loss {rec['train_loss']:.4f} val_loss {m['val_loss']:.4f} "
              f"IoU_w {m['iou_water']:.4f} mIoU {m['miou']:.4f} F1 {m['f1']:.4f} kappa {m['kappa']:.4f} "
              f"skips {n_skip} {rec['seconds']:.0f}s{'  *best*' if improved else ''}")
        atomic_save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                         scaler=scaler.state_dict(), epoch=epoch, best_iou=best_iou,
                         best_epoch=best_epoch, bad_epochs=bad_epochs, history=history, sig=sig),
                    last_path)
        if patience and bad_epochs >= patience:
            print(f"[{tag}] early stop: no improvement for {patience} epochs")
            stopped_early = True
            break

    summary = dict(tag=tag, model=name, best_epoch=best_epoch, best_val_iou_water=best_iou,
                   epochs_run=len(history), stopped_early=stopped_early, sig=sig,
                   peak_gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2),
                   train_seconds_this_session=round(time.time() - t_start, 1))
    with open(done_path, "w") as f:
        json.dump(summary, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    if last_path.exists():
        last_path.unlink()
    del ld_tr, ld_va, model, opt
    torch.cuda.empty_cache()
    print(f"[{tag}] done: best val water IoU {best_iou:.4f} at epoch {best_epoch}")
    return summary