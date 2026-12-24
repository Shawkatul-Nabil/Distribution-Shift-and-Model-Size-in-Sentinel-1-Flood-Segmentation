"""
bench_all.py - fair cost comparison: parameters, inference time and peak GPU memory for the
original, L4 and L5, measured in ONE process, interleaved over several rounds, median reported.
(Single separate timings fluctuate by tens of percent on a laptop/desktop GPU.)

    python bench_all.py            # close other GPU programs first
It writes the numbers into report_m2f_L4\\efficiency.json and report_m2f_L5\\efficiency.json, which
ladder_summary.py reads; run ladder_summary.py again afterwards. Batch 1, 512x512, bf16, no_grad.
"""
import argparse
import json
import statistics
import time

import torch

import light_m2f as L

L.register()
from config import out_dir      # noqa: E402

NAMES = ["mask2former", "m2f_L4", "m2f_L5"]


@torch.no_grad()
def run(model, x, n):
    for _ in range(n):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            model(x)
    torch.cuda.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--iters", type=int, default=40)
    a = ap.parse_args()
    x = torch.randn(1, 2, 512, 512, device="cuda")
    res = {n: {} for n in NAMES}

    for n in NAMES:                                   # memory: one model on the GPU at a time
        m = L.build(n, class_weights=[1.0, 1.0]).cuda().eval()
        res[n]["params_M"] = L.M.count_params(m)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        run(m, x, 3)
        res[n]["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9
        del m
        torch.cuda.empty_cache()

    models = {n: L.build(n, class_weights=[1.0, 1.0]).cuda().eval() for n in NAMES}
    for n in NAMES:
        run(models[n], x, 20)                         # warm-up
    times = {n: [] for n in NAMES}
    for _ in range(a.rounds):                         # timing: interleaved rounds
        for n in NAMES:
            torch.cuda.synchronize()
            t0 = time.time()
            run(models[n], x, a.iters)
            times[n].append(1000 * (time.time() - t0) / a.iters)
    for n in NAMES:
        res[n]["ms_per_chip"] = statistics.median(times[n])
        res[n]["ms_min"], res[n]["ms_max"] = min(times[n]), max(times[n])
        print(f"{n:12s} {res[n]['params_M']:6.2f} M  {res[n]['ms_per_chip']:6.1f} ms "
              f"(min {res[n]['ms_min']:.1f}, max {res[n]['ms_max']:.1f})  peak {res[n]['peak_gpu_gb']:.3f} GB")
    OUT = out_dir(False)
    for d in ("report_m2f_L4", "report_m2f_L5"):
        (OUT / d).mkdir(exist_ok=True)
        json.dump(res, open(OUT / d / "efficiency.json", "w"), indent=1)
    print("saved efficiency.json in both report folders")


if __name__ == "__main__":
    main()
