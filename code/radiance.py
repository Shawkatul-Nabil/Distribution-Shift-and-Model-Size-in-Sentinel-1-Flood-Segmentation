from pathlib import Path
import math
import sys

import numpy as np
import rasterio
import torch
import torch.nn as nn

from huggingface_hub import snapshot_download


# ============================================================
# CONFIGURATION
# ============================================================

DATASET_ROOT = Path(
    r"D:\sen1floods11\v1.1"
)

SAMPLE_IMAGE = (
    DATASET_ROOT
    / "data"
    / "flood_events"
    / "HandLabeled"
    / "S1Hand"
    / "Ghana_24858_S1Hand.tif"
)

RADIANCE_MAE_REPO = (
    "stratus-labs/radiance-mae-base-v1"
)

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# Official Radiance / SSL4EO-S12 statistics.
RADIANCE_MEAN = np.array(
    [-12.577, -20.265],
    dtype=np.float32,
)

RADIANCE_STD = np.array(
    [5.176, 5.870],
    dtype=np.float32,
)


# ============================================================
# DOWNLOAD / LOCATE OFFICIAL RADIANCE MAE
# ============================================================

def load_radiance_mae():
    """
    Lazily download/locate the official Radiance MAE and
    return the official radiance_mae_vit_base constructor.

    IMPORTANT:
    This function is intentionally lazy so that importing
    models.radiance does not trigger a Hugging Face download,
    checkpoint loading, or GPU work.
    """

    print()
    print("Locating official Radiance MAE...")

    mae_path = snapshot_download(
        RADIANCE_MAE_REPO
    )

    print(
        f"Radiance MAE path: {mae_path}"
    )

    # The official repository contains model.py.
    if str(mae_path) not in sys.path:
        sys.path.insert(
            0,
            str(mae_path)
        )

    from model import radiance_mae_vit_base

    return radiance_mae_vit_base, Path(mae_path)


# ============================================================
# OFFICIAL RADIANCE SEGMENTATION HEAD
# ============================================================

class RadianceSegHead(nn.Module):
    """
    Official Radiance SEN1Floods11 v2 segmentation head.

    Input:
        patch tokens [B, 196, 768]

    These correspond to:
        14 x 14 spatial patches

    Output:
        flood logits [B, 1, 224, 224]
    """

    def __init__(
        self,
        embed_dim=768,
        mid=256,
        num_classes=1,
    ):
        super().__init__()

        self.up = nn.Sequential(

            # 14 x 14
            nn.Conv2d(
                embed_dim,
                mid,
                kernel_size=3,
                padding=1,
            ),
            nn.GELU(),

            # 14 -> 28
            nn.ConvTranspose2d(
                mid,
                mid,
                kernel_size=4,
                stride=2,
                padding=1,
            ),
            nn.GELU(),

            nn.Conv2d(
                mid,
                mid // 2,
                kernel_size=3,
                padding=1,
            ),
            nn.GELU(),

            # 28 -> 56
            nn.ConvTranspose2d(
                mid // 2,
                mid // 2,
                kernel_size=4,
                stride=2,
                padding=1,
            ),
            nn.GELU(),

            nn.Conv2d(
                mid // 2,
                mid // 4,
                kernel_size=3,
                padding=1,
            ),
            nn.GELU(),

            # 56 -> 112
            nn.ConvTranspose2d(
                mid // 4,
                mid // 4,
                kernel_size=4,
                stride=2,
                padding=1,
            ),
            nn.GELU(),

            nn.Conv2d(
                mid // 4,
                mid // 8,
                kernel_size=3,
                padding=1,
            ),
            nn.GELU(),

            # 112 -> 224
            nn.ConvTranspose2d(
                mid // 8,
                mid // 8,
                kernel_size=4,
                stride=2,
                padding=1,
            ),
            nn.GELU(),

            # Binary flood output
            nn.Conv2d(
                mid // 8,
                num_classes,
                kernel_size=1,
            ),
        )

    def forward(self, patch_tokens):

        batch_size, num_tokens, embed_dim = (
            patch_tokens.shape
        )

        grid_size = int(
            math.sqrt(num_tokens)
        )

        if grid_size * grid_size != num_tokens:
            raise ValueError(
                "Number of patch tokens must form "
                f"a square grid, got {num_tokens}."
            )

        x = patch_tokens.transpose(
            1,
            2,
        )

        x = x.reshape(
            batch_size,
            embed_dim,
            grid_size,
            grid_size,
        )

        return self.up(x)


# ============================================================
# COMPLETE RADIANCE SEGMENTATION MODEL
# ============================================================

class RadianceFloodModel(nn.Module):
    """
    Radiance MAE ViT-B/16 + official
    SEN1Floods11 v2 segmentation head.

    IMPORTANT:
    This model starts from the pretrained MAE
    checkpoint epoch_099.pt.

    It does NOT load the official downstream
    SEN1Floods11 best.pt checkpoint.
    """

    def __init__(
        self,
        encoder=None,
    ):
        super().__init__()

        if encoder is None:

            radiance_mae_vit_base, _ = (
                load_radiance_mae()
            )

            encoder = radiance_mae_vit_base(
                img_size=224,
                patch_size=16,
                in_chans=2,
            )

        self.encoder = encoder

        # Dense downstream task requires all patches.
        self.encoder.mask_ratio = 0.0

        self.head = RadianceSegHead(
            embed_dim=768,
            mid=256,
            num_classes=1,
        )

    def forward(self, x):
        """
        Forward pass.

        Input:
            [B, 2, 224, 224]

        Output:
            [B, 1, 224, 224]
        """

        latent, _, ids_restore = (
            self.encoder.forward_encoder(x)
        )

        # Remove CLS token.
        patch_tokens = latent[:, 1:, :]

        # ----------------------------------------------------
        # CRITICAL V2 FIX
        #
        # forward_encoder() returns tokens in the
        # shuffled order produced by random_masking.
        #
        # Even when mask_ratio = 0, the official MAE
        # implementation still performs a permutation.
        #
        # Restore raster order before spatial reshape.
        # ----------------------------------------------------

        patch_tokens = torch.gather(
            patch_tokens,
            1,
            ids_restore.unsqueeze(-1).expand(
                -1,
                -1,
                patch_tokens.shape[2],
            ),
        )

        logits = self.head(
            patch_tokens
        )

        return logits


# ============================================================
# LOAD PRETRAINED MAE WEIGHTS
# ============================================================

def load_pretrained_model():

    print()
    print(
        "Building Radiance MAE encoder..."
    )

    radiance_mae_vit_base, mae_path = (
        load_radiance_mae()
    )

    encoder = radiance_mae_vit_base(
        img_size=224,
        patch_size=16,
        in_chans=2,
    )

    checkpoint_path = (
        mae_path
        / "epoch_099.pt"
    )

    if not checkpoint_path.exists():

        raise FileNotFoundError(
            "Radiance MAE checkpoint not found:\n"
            f"{checkpoint_path}"
        )

    print(
        f"Loading MAE checkpoint:\n"
        f"{checkpoint_path}"
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    if isinstance(checkpoint, dict):

        if "model" in checkpoint:
            state_dict = checkpoint["model"]

        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]

        else:
            state_dict = checkpoint

    else:

        state_dict = checkpoint

    missing, unexpected = (
        encoder.load_state_dict(
            state_dict,
            strict=False,
        )
    )

    print()
    print(
        "MAE checkpoint loading:"
    )

    print(
        f"Missing keys    : {len(missing)}"
    )

    print(
        f"Unexpected keys : {len(unexpected)}"
    )

    if missing:

        print()
        print("Missing keys:")

        for key in missing[:10]:
            print(f"  {key}")

    if unexpected:

        print()
        print("Unexpected keys:")

        for key in unexpected[:10]:
            print(f"  {key}")

    if missing or unexpected:

        raise RuntimeError(
            "Radiance MAE checkpoint did not load "
            "cleanly."
        )

    model = RadianceFloodModel(
        encoder=encoder
    )

    return model


# ============================================================
# PREPROCESSING
# ============================================================

def preprocess_radiance(
    image,
):
    """
    Official Radiance preprocessing:

    1. Sentinel-1 VV/VH dB input
    2. clip to [-60, 20]
    3. z-score using SSL4EO-S12 statistics
    4. replace NaN / Inf with zero
    """

    image = image.copy()

    image = np.clip(
        image,
        -60.0,
        20.0,
    )

    for channel in range(2):

        image[channel] = (
            image[channel]
            - RADIANCE_MEAN[channel]
        ) / RADIANCE_STD[channel]

    image = np.nan_to_num(
        image,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    return image.astype(
        np.float32
    )


# ============================================================
# FIND VALID 224x224 CROP
# ============================================================

def find_valid_crop(
    image,
    crop_size=224,
    minimum_valid_ratio=0.99,
):
    """
    Find a sufficiently valid 224x224 crop.

    Used only for this model verification test.
    """

    height = image.shape[1]
    width = image.shape[2]

    for y in range(
        0,
        height - crop_size + 1,
        16,
    ):

        for x in range(
            0,
            width - crop_size + 1,
            16,
        ):

            crop = image[
                :,
                y:y + crop_size,
                x:x + crop_size,
            ]

            valid_mask = np.all(
                np.isfinite(crop),
                axis=0,
            )

            valid_ratio = (
                valid_mask.mean()
            )

            if valid_ratio >= minimum_valid_ratio:

                return (
                    crop.copy(),
                    x,
                    y,
                    valid_ratio,
                )

    raise RuntimeError(
        "Could not find a sufficiently valid "
        "224x224 crop."
    )


# ============================================================
# PARAMETER COUNT
# ============================================================

def count_parameters(model):

    total = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    return total, trainable


# ============================================================
# MAIN ARCHITECTURE TEST
# ============================================================

if __name__ == "__main__":

    print()
    print("=" * 70)
    print(
        "RADIANCE FLOOD SEGMENTATION "
        "ARCHITECTURE TEST"
    )
    print("=" * 70)

    print()
    print(
        f"Device: {DEVICE}"
    )

    if DEVICE.type == "cuda":

        print(
            "GPU:",
            torch.cuda.get_device_name(0),
        )

    # --------------------------------------------------------
    # Check dataset sample
    # --------------------------------------------------------

    print()
    print(
        "Loading Sentinel-1 sample..."
    )

    if not SAMPLE_IMAGE.exists():

        raise FileNotFoundError(
            f"Sample image not found:\n"
            f"{SAMPLE_IMAGE}"
        )

    with rasterio.open(
        SAMPLE_IMAGE
    ) as src:

        image = src.read().astype(
            np.float32
        )

    print(
        "Original image:",
        image.shape,
    )

    assert image.shape == (
        2,
        512,
        512,
    )

    # --------------------------------------------------------
    # Valid crop
    # --------------------------------------------------------

    crop, crop_x, crop_y, valid_ratio = (
        find_valid_crop(image)
    )

    print()
    print(
        "Selected crop:"
    )

    print(
        f"X      : {crop_x}"
    )

    print(
        f"Y      : {crop_y}"
    )

    print(
        f"Shape  : {crop.shape}"
    )

    print(
        f"Valid  : {valid_ratio * 100:.2f}%"
    )

    # --------------------------------------------------------
    # Preprocess
    # --------------------------------------------------------

    crop = preprocess_radiance(
        crop
    )

    image_tensor = (
        torch.from_numpy(crop)
        .unsqueeze(0)
        .to(DEVICE)
    )

    print()
    print(
        "Model input:"
    )

    print(
        "Shape:",
        tuple(image_tensor.shape),
    )

    print(
        "Dtype:",
        image_tensor.dtype,
    )

    print(
        f"Min: {image_tensor.min().item():.4f}"
    )

    print(
        f"Max: {image_tensor.max().item():.4f}"
    )

    print(
        f"Mean: {image_tensor.mean().item():.4f}"
    )

    # --------------------------------------------------------
    # Load pretrained model
    # --------------------------------------------------------

    model = load_pretrained_model()

    model = model.to(
        DEVICE
    )

    model.eval()

    # --------------------------------------------------------
    # Parameters
    # --------------------------------------------------------

    total_params, trainable_params = (
        count_parameters(model)
    )

    print()
    print(
        "Parameters:"
    )

    print(
        f"Total     : {total_params:,}"
    )

    print(
        f"Trainable : {trainable_params:,}"
    )

    print()
    print(
        "Expected approximately:"
    )

    print(
        "Encoder   : ~111.6M"
    )

    print(
        "Head      : ~3.55M"
    )

    print(
        "Total     : ~115.1M"
    )

    # --------------------------------------------------------
    # GPU memory reset
    # --------------------------------------------------------

    if DEVICE.type == "cuda":

        torch.cuda.empty_cache()

        torch.cuda.reset_peak_memory_stats()

    # --------------------------------------------------------
    # Forward pass
    # --------------------------------------------------------

    print()
    print(
        "Running Radiance segmentation forward pass..."
    )

    with torch.no_grad():

        logits = model(
            image_tensor
        )

    # --------------------------------------------------------
    # Output
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print(
        "FORWARD PASS RESULTS"
    )
    print("=" * 70)

    print(
        "Input:",
        tuple(image_tensor.shape),
    )

    print(
        "Output:",
        tuple(logits.shape),
    )

    print(
        f"Logit min : {logits.min().item():.6f}"
    )

    print(
        f"Logit max : {logits.max().item():.6f}"
    )

    print(
        f"Logit mean: {logits.mean().item():.6f}"
    )

    print(
        "Finite:",
        torch.isfinite(
            logits
        ).all().item(),
    )

    # --------------------------------------------------------
    # Probability
    # --------------------------------------------------------

    probabilities = torch.sigmoid(
        logits
    )

    print()
    print(
        "Flood probability:"
    )

    print(
        "Shape:",
        tuple(probabilities.shape),
    )

    print(
        f"Min : {probabilities.min().item():.6f}"
    )

    print(
        f"Max : {probabilities.max().item():.6f}"
    )

    print(
        f"Mean: {probabilities.mean().item():.6f}"
    )

    print(
        f"Std : {probabilities.std().item():.6f}"
    )

    print(
        "Finite:",
        torch.isfinite(
            probabilities
        ).all().item(),
    )

    # --------------------------------------------------------
    # GPU memory
    # --------------------------------------------------------

    if DEVICE.type == "cuda":

        allocated = (
            torch.cuda.memory_allocated()
            / 1024**3
        )

        reserved = (
            torch.cuda.memory_reserved()
            / 1024**3
        )

        peak = (
            torch.cuda.max_memory_allocated()
            / 1024**3
        )

        print()
        print(
            "GPU memory:"
        )

        print(
            f"Allocated : {allocated:.3f} GB"
        )

        print(
            f"Reserved  : {reserved:.3f} GB"
        )

        print(
            f"Peak      : {peak:.3f} GB"
        )

    # --------------------------------------------------------
    # Assertions
    # --------------------------------------------------------

    assert logits.shape == (
        1,
        1,
        224,
        224,
    )

    assert probabilities.shape == (
        1,
        1,
        224,
        224,
    )

    assert torch.isfinite(
        logits
    ).all()

    assert torch.isfinite(
        probabilities
    ).all()

    assert (
        probabilities.min() >= 0.0
    )

    assert (
        probabilities.max() <= 1.0
    )

    print()
    print("=" * 70)
    print(
        "RADIANCE FLOOD SEGMENTATION "
        "ARCHITECTURE TEST PASSED"
    )
    print("=" * 70)