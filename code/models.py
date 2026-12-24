"""Segmentation models. Common interface for every model:
    model(x)                -> (B, 2, H, W) logits at input resolution (class 0 = land, 1 = water)
    model.compute_loss(x,y) -> scalar training loss (pixels with label IGNORE_INDEX are ignored)
    model.set_class_weights([w_land, w_water])
The DB-SEN1FloodNet, PolarFuseNet and Radiance networks are imported UNCHANGED from the user's
own files (db_sen1floodnet_model.py, polarfusenet_model.py, radiance.py)."""
import hashlib
import importlib.util
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from transformers import (Mask2FormerConfig, Mask2FormerForUniversalSegmentation,
                          SegformerConfig, SegformerForSemanticSegmentation, SwinConfig)

from config import IGNORE_INDEX, RUNS

ALL_MODELS = ["segformer", "mask2former", "radiance", "db_sen1floodnet", "polarfusenet"]
DEFAULT_CROP = 256
TRAIN_CROP_BY_MODEL = {"radiance": 224}          # ViT with fixed 224 position embedding
POLAR_AUX_WEIGHT = 0.4                           # ASSUMPTION: not specified in the model file
RADIANCE_REPO = "stratus-labs/radiance-mae-base-v1"
RADIANCE_TILE = 224
RADIANCE_STRIDE = 144                            # starts 0,144,288 cover a 512 chip exactly


def train_crop(name):
    return TRAIN_CROP_BY_MODEL.get(name, DEFAULT_CROP)


def load_norm(path=None):
    """(mean, std) used for ALL stages, written by Stage 2 from pretrain-train chips only."""
    p = Path(path) if path else RUNS / "main" / "normalization.json"
    if not p.is_file():
        raise FileNotFoundError(f"{p} not found; run stage2_leakage_folds.py first")
    with open(p) as f:
        d = json.load(f)
    return d["used_mean"], d["used_std"]


# ----------------------------------------------------------------------------
class SegModel(nn.Module):
    """Base: holds class weights and the weighted, ignore-aware cross-entropy."""

    def __init__(self, class_weights=None):
        super().__init__()
        cw = torch.tensor(class_weights if class_weights is not None else [1.0, 1.0],
                          dtype=torch.float32)
        self.register_buffer("cw", cw, persistent=False)

    def set_class_weights(self, cw):
        self.cw.copy_(torch.as_tensor(cw, dtype=torch.float32))

    def _ce(self, logits, y):
        logits = logits.float()
        if not (y != IGNORE_INDEX).any():
            return logits.sum() * 0.0
        return F.cross_entropy(logits, y, weight=self.cw, ignore_index=IGNORE_INDEX)


def _two_class(z):
    """Single water logit z -> [0, z]; softmax then gives sigmoid(z) for water."""
    return torch.cat([torch.zeros_like(z), z], dim=1)


# ----------------------------------------------------------------------------
# SegFormer (Xie et al., 2021): MiT encoder + all-MLP decoder, random init
# ----------------------------------------------------------------------------
_SEGF_COMMON = dict(patch_sizes=[7, 3, 3, 3], strides=[4, 2, 2, 2],
                    sr_ratios=[8, 4, 2, 1], mlp_ratios=[4, 4, 4, 4],
                    num_attention_heads=[1, 2, 5, 8])
SEGFORMER_VARIANTS = {
    "b0": dict(depths=[2, 2, 2, 2], hidden_sizes=[32, 64, 160, 256], decoder_hidden_size=256),
    "b2": dict(depths=[3, 4, 6, 3], hidden_sizes=[64, 128, 320, 512], decoder_hidden_size=768),
}


class SegFormerSeg(SegModel):
    def __init__(self, variant="b2", class_weights=None):
        super().__init__(class_weights)
        cfg = SegformerConfig(num_channels=2, num_labels=2, drop_path_rate=0.1,
                              classifier_dropout_prob=0.1,
                              semantic_loss_ignore_index=IGNORE_INDEX,
                              **_SEGF_COMMON, **SEGFORMER_VARIANTS[variant])
        self.net = SegformerForSemanticSegmentation(cfg)

    def forward(self, x):
        logits = self.net(pixel_values=x).logits
        return F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)

    def compute_loss(self, x, y):
        return self._ce(self(x), y)


# ----------------------------------------------------------------------------
# Mask2Former (Cheng et al., 2022): Swin backbone, random init
# ----------------------------------------------------------------------------
_SWIN_VARIANTS = {
    "swin_t": dict(embed_dim=96, depths=[2, 2, 6, 2], num_heads=[3, 6, 12, 24]),
    "swin_s": dict(embed_dim=96, depths=[2, 2, 18, 2], num_heads=[3, 6, 12, 24]),
}
W_CLS, W_BCE, W_DICE, W_NOOBJ = 2.0, 5.0, 5.0, 0.1   # Mask2Former paper values


class Mask2FormerSeg(SegModel):
    def __init__(self, variant="swin_t", num_queries=100, class_weights=None):
        super().__init__(class_weights)
        bb = SwinConfig(num_channels=2, window_size=7, drop_path_rate=0.1,
                        out_features=["stage1", "stage2", "stage3", "stage4"],
                        **_SWIN_VARIANTS[variant])
        cfg = Mask2FormerConfig(backbone_config=bb, num_labels=2, num_queries=num_queries,
                                ignore_value=IGNORE_INDEX)
        self.net = Mask2FormerForUniversalSegmentation(cfg)
        self.num_queries = num_queries
        self.register_buffer("ce_w", torch.tensor([1.0, 1.0, W_NOOBJ]), persistent=False)

    def set_class_weights(self, cw):          # Mask2Former loss does not use pixel class weights
        pass

    @staticmethod
    def _semantic_logits(cls_logits, mask_logits, size):
        pc = cls_logits.float().softmax(-1)[..., :2]
        pm = mask_logits.float().sigmoid()
        sem = torch.einsum("bqc,bqhw->bchw", pc, pm)
        sem = F.interpolate(sem, size=size, mode="bilinear", align_corners=False)
        return torch.log(sem.clamp_min(1e-6))

    def forward(self, x):
        out = self.net(pixel_values=x)
        return self._semantic_logits(out.class_queries_logits, out.masks_queries_logits,
                                     x.shape[-2:])

    def _targets(self, y):
        return [[c for c in (0, 1) if bool((y[b] == c).any())] for b in range(y.shape[0])]

    def _layer_loss(self, cls_logits, mask_logits, y, tgt_cls):
        B, Q, _ = cls_logits.shape
        masks = F.interpolate(mask_logits.float(), size=y.shape[-2:], mode="bilinear",
                              align_corners=False)
        cls_logits = cls_logits.float()
        cls_target = torch.full((B, Q), 2, dtype=torch.long, device=y.device)
        bce_sum, dice_sum, n_tgt = 0.0, 0.0, 0
        prob = cls_logits.softmax(-1)
        for b in range(B):
            cl = tgt_cls[b]
            if not cl:
                continue
            v = y[b] != IGNORE_INDEX
            p = masks[b][:, v]
            t = torch.stack([(y[b][v] == c) for c in cl]).float()
            N = max(p.shape[1], 1)
            with torch.no_grad():
                pd = p.detach()
                c_bce = (F.softplus(-pd) @ t.T + F.softplus(pd) @ (1 - t).T) / N
                s = pd.sigmoid()
                c_dice = 1 - (2 * (s @ t.T) + 1) / (s.sum(1, keepdim=True) + t.sum(1)[None] + 1)
                c_cls = -prob[b][:, cl].detach()
                cost = W_CLS * c_cls + W_BCE * c_bce + W_DICE * c_dice
                cost = torch.nan_to_num(cost, nan=1e6, posinf=1e6, neginf=-1e6)
                qi, ti = linear_sum_assignment(cost.cpu().numpy())
            qi_t = torch.as_tensor(qi, device=y.device)
            ti_t = torch.as_tensor(ti, device=y.device)
            pm, tm = p[qi_t], t[ti_t]
            bce_sum = bce_sum + F.binary_cross_entropy_with_logits(pm, tm, reduction="none").mean(1).sum()
            sg = pm.sigmoid()
            dice_sum = dice_sum + (1 - (2 * (sg * tm).sum(1) + 1) / (sg.sum(1) + tm.sum(1) + 1)).sum()
            n_tgt += len(qi)
            cls_target[b, qi_t] = torch.tensor([cl[i] for i in ti], device=y.device)
        ce = F.cross_entropy(cls_logits.transpose(1, 2), cls_target, self.ce_w)
        loss = W_CLS * ce
        if n_tgt > 0:
            loss = loss + (W_BCE * bce_sum + W_DICE * dice_sum) / n_tgt
        return loss

    def compute_loss(self, x, y):
        out = self.net(pixel_values=x, output_auxiliary_logits=True)
        tgt_cls = self._targets(y)
        layers = [(out.class_queries_logits, out.masks_queries_logits)]
        for a in (getattr(out, "auxiliary_logits", None) or []):
            layers.append((a["class_queries_logits"], a["masks_queries_logits"]))
        loss = 0.0
        for c, m in layers:
            loss = loss + self._layer_loss(c, m, y, tgt_cls)
        self.last_n_layers = len(layers)
        return loss


# ----------------------------------------------------------------------------
# DB-SEN1FloodNet (user's implementation, imported unchanged)
# ----------------------------------------------------------------------------
class DBSeg(SegModel):
    def __init__(self, class_weights=None):
        super().__init__(class_weights)
        from db_sen1floodnet_model import DBSEN1FloodNet
        self.net = DBSEN1FloodNet(in_channels=2)

    def forward(self, x):
        return _two_class(self.net(x))

    def compute_loss(self, x, y):
        return self._ce(self(x), y)


# ----------------------------------------------------------------------------
# PolarFuseNet (user's implementation, imported unchanged; auxiliary head in training)
# ----------------------------------------------------------------------------
class PolarSeg(SegModel):
    def __init__(self, class_weights=None):
        super().__init__(class_weights)
        from polarfusenet_model import PolarFuseNet
        self.net = PolarFuseNet()

    def forward(self, x):
        return _two_class(self.net(x))

    def compute_loss(self, x, y):
        main, aux = self.net(x, return_aux=True)
        return self._ce(_two_class(main), y) + POLAR_AUX_WEIGHT * self._ce(_two_class(aux), y)


# ----------------------------------------------------------------------------
# Radiance MAE ViT-B/16 encoder (pretrained on external SSL4EO-S12) + user's seg head
# ----------------------------------------------------------------------------
def _hf_file(name):
    from huggingface_hub import hf_hub_download
    try:
        return hf_hub_download(RADIANCE_REPO, name)
    except Exception as e:
        print(f"[warn] online fetch of {name} failed ({type(e).__name__}); trying local cache")
        return hf_hub_download(RADIANCE_REPO, name, local_files_only=True)


def radiance_provenance():
    out = {"repo": RADIANCE_REPO}
    for name in ("model.py", "epoch_099.pt"):
        p = _hf_file(name)
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                h.update(chunk)
        out[name] = {"path": p, "sha256": h.hexdigest()}
    return out


def _load_radiance_encoder():
    model_py, ckpt_path = _hf_file("model.py"), _hf_file("epoch_099.pt")
    spec = importlib.util.spec_from_file_location("radiance_hf_model", model_py)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    enc = mod.radiance_mae_vit_base(img_size=224, patch_size=16, in_chans=2)
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except Exception as e:
        print(f"[warn] weights_only load failed ({type(e).__name__}); "
              f"falling back to full pickle load of the checkpoint you downloaded")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    missing, unexpected = enc.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"Radiance checkpoint mismatch: missing={list(missing)[:5]} "
                           f"unexpected={list(unexpected)[:5]}")
    del ckpt, sd
    for name in ("decoder_embed", "mask_token", "decoder_pos_embed", "decoder_blocks",
                 "decoder_norm", "decoder_pred"):          # MAE decoder is unused for segmentation
        delattr(enc, name)
    return enc


class RadianceSeg(SegModel):
    def __init__(self, in_mean, in_std, class_weights=None):
        super().__init__(class_weights)
        from radiance import RADIANCE_MEAN, RADIANCE_STD, RadianceSegHead
        self.encoder = _load_radiance_encoder()
        self.head = RadianceSegHead(embed_dim=768, mid=256, num_classes=1)
        f32 = dict(dtype=torch.float32)
        for k, v in (("in_mean", in_mean), ("in_std", in_std),
                     ("r_mean", RADIANCE_MEAN.tolist()), ("r_std", RADIANCE_STD.tolist())):
            self.register_buffer(k, torch.tensor(v, **f32).view(1, 2, 1, 1), persistent=False)

    def _to_radiance(self, x):
        """Stage-2-normalised input -> dB -> Radiance preprocessing (clip, z-score)."""
        x = x.float()
        invalid = (x == 0).all(dim=1, keepdim=True)          # loader sets non-finite px to 0
        raw = (x * self.in_std + self.in_mean).clamp(-60.0, 20.0)
        z = (raw - self.r_mean) / self.r_std
        return torch.nan_to_num(z.masked_fill(invalid, 0.0))

    def _tile(self, z):
        _, patches = self.encoder.encode(z)                  # raster-ordered tokens (B,196,768)
        return self.head(patches)                            # (B,1,224,224)

    @staticmethod
    def _starts(n):
        if n < RADIANCE_TILE:
            raise ValueError(f"Radiance needs inputs of at least {RADIANCE_TILE} px, got {n}")
        s = list(range(0, n - RADIANCE_TILE + 1, RADIANCE_STRIDE))
        if s[-1] != n - RADIANCE_TILE:
            s.append(n - RADIANCE_TILE)
        return s

    def forward(self, x):
        z = self._to_radiance(x)
        B, _, H, W = z.shape
        if (H, W) == (RADIANCE_TILE, RADIANCE_TILE):
            return _two_class(self._tile(z).float())
        acc = torch.zeros(B, 1, H, W, device=z.device, dtype=torch.float32)
        cnt = torch.zeros(1, 1, H, W, device=z.device, dtype=torch.float32)
        T = RADIANCE_TILE
        for y0 in self._starts(H):
            for x0 in self._starts(W):
                acc[:, :, y0:y0 + T, x0:x0 + T] += self._tile(z[:, :, y0:y0 + T, x0:x0 + T]).float()
                cnt[:, :, y0:y0 + T, x0:x0 + T] += 1.0
        return _two_class(acc / cnt)

    def compute_loss(self, x, y):
        return self._ce(self(x), y)


# ----------------------------------------------------------------------------
def build_model(name, variant=None, class_weights=None, norm=None):
    """norm = (mean, std) from Stage 2 (required for 'radiance')."""
    if name == "segformer":
        return SegFormerSeg(variant or "b2", class_weights)
    if name == "mask2former":
        return Mask2FormerSeg(variant or "swin_t", class_weights=class_weights)
    if name == "db_sen1floodnet":
        return DBSeg(class_weights)
    if name == "polarfusenet":
        return PolarSeg(class_weights)
    if name == "radiance":
        if norm is None:
            raise ValueError("radiance needs norm=(mean, std); use load_norm()")
        return RadianceSeg(norm[0], norm[1], class_weights)
    raise ValueError(f"unknown model {name}; choose from {ALL_MODELS}")


def count_params(m):
    return sum(p.numel() for p in m.parameters()) / 1e6