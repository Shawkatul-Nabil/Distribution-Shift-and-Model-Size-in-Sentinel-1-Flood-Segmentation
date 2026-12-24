"""
light_m2f.py - reduced-size Mask2Former rungs, added WITHOUT editing any existing file.

It reuses your Mask2FormerSeg class (same forward, same custom Hungarian loss, same semantic
read-out) and only builds a smaller Hugging Face config. register() makes the names
m2f_L1 ... m2f_L5 work inside your own train_phase / stage4 functions by pointing their
`build_model` at a wrapper; the original five models are routed to your original code untouched.

Rungs (embed, hidden, queries, enc layers, dec layers, ffn, enc ffn, heads); Swin depths [2,2,2,2]:
"""
import torch
from transformers import Mask2FormerConfig, Mask2FormerForUniversalSegmentation, SwinConfig

import models as M
import train_utils as TU
from config import IGNORE_INDEX

LADDER = {
    "L1": dict(embed=96, hidden=128, queries=50, enc=4, dec=6, ffn=1024, enc_ffn=512, heads=8),
    "L2": dict(embed=64, hidden=128, queries=50, enc=3, dec=4, ffn=512,  enc_ffn=512, heads=8),
    "L3": dict(embed=48, hidden=96,  queries=30, enc=3, dec=3, ffn=384,  enc_ffn=384, heads=4),
    "L4": dict(embed=24, hidden=96,  queries=20, enc=2, dec=3, ffn=128,  enc_ffn=512, heads=4),
    "L5": dict(embed=16, hidden=64,  queries=20, enc=2, dec=3, ffn=128,  enc_ffn=256, heads=4),
}
NAMES = {f"m2f_{k}": k for k in LADDER}
_ORIG_BUILD = M.build_model          # your original dispatcher, kept as is


def _swin_heads(embed):
    return [3, 6, 12, 24] if embed == 96 else [1, 2, 4, 8] if embed == 16 else [2, 4, 8, 16]


class LadderMask2Former(M.Mask2FormerSeg):
    """Same class as your original model; only the config differs."""

    def __init__(self, rung, class_weights=None):
        M.SegModel.__init__(self, class_weights)
        s = LADDER[rung]
        h, heads = s["hidden"], _swin_heads(s["embed"])
        assert h % 32 == 0 and h % s["heads"] == 0, f"{rung}: hidden must divide by 32 and by heads"
        assert all((s["embed"] * 2 ** i) % n == 0 for i, n in enumerate(heads)), f"{rung}: swin heads"
        bb = SwinConfig(num_channels=2, window_size=7, drop_path_rate=0.1,
                        out_features=["stage1", "stage2", "stage3", "stage4"],
                        embed_dim=s["embed"], depths=[2, 2, 2, 2], num_heads=heads)
        cfg = Mask2FormerConfig(
            backbone_config=bb, num_labels=2, num_queries=s["queries"], ignore_value=IGNORE_INDEX,
            feature_size=h, mask_feature_size=h, hidden_dim=h,
            encoder_layers=s["enc"], decoder_layers=s["dec"],
            dim_feedforward=s["ffn"], encoder_feedforward_dim=s["enc_ffn"],
            num_attention_heads=s["heads"])
        self.net = Mask2FormerForUniversalSegmentation(cfg)
        self.num_queries = s["queries"]
        self.register_buffer("ce_w", torch.tensor([1.0, 1.0, M.W_NOOBJ]), persistent=False)


def build(name, variant=None, class_weights=None, norm=None):
    if name in NAMES:
        return LadderMask2Former(NAMES[name], class_weights)
    return _ORIG_BUILD(name, variant, class_weights, norm)


_done = False


def register():
    """Make 'm2f_Lk' names work in train_utils.train_phase and stage4_train (idempotent)."""
    global _done
    if _done:
        return
    TU.build_model = build
    import stage4_train as S4
    S4.build_model = build
    for n in NAMES:                       # SAME hyper-parameters as your original Mask2Former
        TU.HP[n] = dict(TU.HP["mask2former"])
    _done = True


def params_m(name):
    return M.count_params(build(name, class_weights=[1.0, 1.0]))
