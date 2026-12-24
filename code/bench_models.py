"""
bench_models.py - parameters, inference time and peak GPU memory for ANY set of models, measured in
one process (interleaved rounds, median). Batch 1, 512x512, each model's own autocast dtype, no_grad.
Close other GPU programs first.

    python bench_models.py                       # all 7 models
    python bench_models.py --names mask2former m2f_L4
Output: <runs_v2\\main>\\ladder_summary\\cost_all.json (read by compare_all_models.py)
"""
import argparse
import json
import statistics
import time

import torch

import light_m2f as L

L.register()
from config import out_dir                 # noqa: E402
from train_utils import amp_dtype          # noqa: E402

ALL = ["segformer", "mask2former", "radiance", "db_sen1floodnet", "polarfusenet", "m2f_L4", "m2f_L5"]


@torch.no_grad()
def run(model, x, n, dt):
    for _ in range(n):
        with torch.autocast("cuda", dtype=dt):
            model(x)
    torch.cuda.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", nargs="+", default=ALL)
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--iters", type=int, default=30)
    a = ap.parse_args()
    OUT = out_dir(False)
    norm = json.load(open(OUT / "normalization.json"))
    nm = (norm["used_mean"], norm["used_std"])
    x = torch.randn(1, 2, 512, 512, device="cuda")
    res = {n: {} for n in a.names}

    for n in a.names:                          # memory: one model on the GPU at a time
        m = L.build(n, class_weights=[1.0, 1.0], norm=nm).cuda().eval()
        res[n]["params_M"] = L.M.count_params(m)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        run(m, x, 3, amp_dtype(n))
        res[n]["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9
        del m
        torch.cuda.empty_cache()

    models = {n: L.build(n, class_weights=[1.0, 1.0], norm=nm).cuda().eval() for n in a.names}
    for n in a.names:
        run(models[n], x, 15, amp_dtype(n))    # warm-up
    times = {n: [] for n in a.names}
    for _ in range(a.rounds):                  # timing: interleaved rounds
        for n in a.names:
            torch.cuda.synchronize()
            t0 = time.time()
            run(models[n], x, a.iters, amp_dtype(n))
            times[n].append(1000 * (time.time() - t0) / a.iters)
    for n in a.names:
        res[n]["ms_per_chip"] = statistics.median(times[n])
        res[n]["ms_min"], res[n]["ms_max"] = min(times[n]), max(times[n])
        print(f"{n:16s} {res[n]['params_M']:7.2f} M  {res[n]['ms_per_chip']:7.1f} ms "
              f"(min {res[n]['ms_min']:.1f}, max {res[n]['ms_max']:.1f})  peak {res[n]['peak_gpu_gb']:.3f} GB")
    d = OUT / "ladder_summary"
    d.mkdir(exist_ok=True)
    json.dump(res, open(d / "cost_all.json", "w"), indent=1)
    print("saved", d / "cost_all.json")


if __name__ == "__main__":
    main()
