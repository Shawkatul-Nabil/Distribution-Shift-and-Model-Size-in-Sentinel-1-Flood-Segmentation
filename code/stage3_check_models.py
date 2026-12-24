"""Stage 3: build each model, run forward/backward on SYNTHETIC tensors.
Checks shapes, finite loss, AMP gradient-scaler behaviour, determinism, peak GPU memory, speed.
Nothing here is a result; it only tells us the models run on this machine."""
import argparse
import json
import time

import torch

from config import IGNORE_INDEX, SEED, out_dir, set_seed
from models import (ALL_MODELS, build_model, count_params, load_norm, radiance_provenance,
                    train_crop)


def synth(bs, crop, device):
    x = torch.randn(bs, 2, crop, crop, device=device)
    y = torch.zeros(bs, crop, crop, dtype=torch.long, device=device)
    y[:, crop // 4: crop // 2, crop // 4: crop // 2] = 1
    y[:, :8, :] = IGNORE_INDEX
    return x, y


def run_case(name, variant, bs, dtype, iters, device, norm):
    set_seed(SEED)
    crop = train_crop(name)
    res = dict(model=name, variant=variant, batch=bs, crop=crop, amp=str(dtype).split(".")[-1])
    try:
        m = build_model(name, variant, class_weights=[0.58, 3.66], norm=norm).to(device)
        res["params_M"] = round(count_params(m), 2)
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-4)
        use_scaler = dtype == torch.float16
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
        torch.cuda.reset_peak_memory_stats()
        losses, times, skips = [], [], []
        m.train()
        for i in range(iters):
            x, y = synth(bs, crop, device)
            torch.cuda.synchronize()
            t0 = time.time()
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=dtype):
                loss = m.compute_loss(x, y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            if use_scaler:
                before = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                skipped = scaler.get_scale() < before      # overflow -> step skipped, scale halved
            else:
                skipped = not bool(torch.isfinite(gn))
                if not skipped:
                    opt.step()
            torch.cuda.synchronize()
            times.append(time.time() - t0)
            losses.append(float(loss))
            skips.append(bool(skipped))
        res["train_peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        res["sec_per_iter"] = round(sum(times[1:]) / max(len(times) - 1, 1), 3)
        res["losses"] = [round(l, 4) for l in losses]
        res["skipped_steps"] = int(sum(skips))
        res["skip_pattern"] = "".join("x" if s else "." for s in skips)   # x = skipped, . = stepped
        if use_scaler:
            res["final_scale"] = scaler.get_scale()
        loss_ok = all(l == l and abs(l) < 1e6 for l in losses)
        settled = not all(skips[-3:]) and not all(skips)
        res["loss_finite"] = loss_ok
        res["steps_settled"] = settled
        res["finite"] = loss_ok and settled
        if hasattr(m, "last_n_layers"):
            res["loss_layers"] = m.last_n_layers
        m.eval()
        torch.cuda.reset_peak_memory_stats()
        xin = torch.randn(2, 2, 512, 512, device=device)
        with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
            lg = m(xin)
            lg2 = m(xin)
        p = torch.softmax(lg.float(), 1)
        res["eval_shape"] = list(lg.shape)
        res["eval_peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        res["probs_sum_to_1"] = bool(torch.allclose(p.sum(1), torch.ones_like(p[:, 0]), atol=1e-3))
        res["eval_finite"] = bool(torch.isfinite(lg).all())
        res["determinism_maxdiff"] = float((lg.float() - lg2.float()).abs().max())
        del m, opt
    except Exception as e:                                   # report, do not hide
        res["error"] = f"{type(e).__name__}: {str(e)[:400]}"
    torch.cuda.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available")
    device = "cuda"
    out = out_dir(args.smoke)
    norm = load_norm()
    print(f"normalisation used by Radiance wrapper: mean={norm[0]} std={norm[1]}")

    f16, b16 = torch.float16, torch.bfloat16
    if args.smoke:
        n = 12
        cases = [("segformer", "b0", 2, f16, n), ("mask2former", "swin_t", 2, f16, n),
                 ("mask2former", "swin_t", 2, b16, n),
                 ("radiance", None, 2, f16, n), ("db_sen1floodnet", None, 2, f16, n),
                 ("polarfusenet", None, 2, f16, n)]
    else:
        n = 16
        cases = [("segformer", "b0", 8, f16, n), ("segformer", "b2", 8, f16, n),
                 ("mask2former", "swin_t", 4, f16, n), ("mask2former", "swin_t", 4, b16, n),
                 ("radiance", None, 8, f16, n), ("radiance", None, 8, b16, n),
                 ("db_sen1floodnet", None, 8, f16, n), ("polarfusenet", None, 8, f16, n)]
    results = []
    print("\n== Forward/backward on synthetic tensors ==")
    for c in cases:
        r = run_case(*c, device, norm)
        results.append(r)
        print(json.dumps(r))

    report = {"cases": results}
    if any(r["model"] == "radiance" and "error" not in r for r in results):
        report["radiance_provenance"] = radiance_provenance()
        print("\nRadiance provenance:", json.dumps(report["radiance_provenance"], indent=1))
    with open(out / "stage3_report.json", "w") as f:
        json.dump(report, f, indent=2)
    bad = [r for r in results if "error" in r or not r.get("finite", False)]
    print(f"\nSTAGE 3 {'SMOKE ' if args.smoke else ''}CHECK "
          f"{'HAS PROBLEMS (see above)' if bad else 'PASSED'}. Report: {out / 'stage3_report.json'}")


if __name__ == "__main__":
    main()