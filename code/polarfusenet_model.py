import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# Residual ConvBlock
# ============================================================

class ConvBlock(nn.Module):
    """
    Residual ConvBlock used by PolarFuseNet.

    Two 3x3 convolutions:
        Conv -> BN -> ReLU -> Conv -> BN

    Projection shortcut:
        1x1 Conv -> BN

    The projection shortcut is present even when
    input and output channels are equal.
    """

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            bias=True,
        )

        self.bn1 = nn.BatchNorm2d(
            out_channels,
            eps=1e-5,
            momentum=0.1,
        )

        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            bias=True,
        )

        self.bn2 = nn.BatchNorm2d(
            out_channels,
            eps=1e-5,
            momentum=0.1,
        )

        self.shortcut = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=1,
                bias=True,
            ),
            nn.BatchNorm2d(
                out_channels,
                eps=1e-5,
                momentum=0.1,
            ),
        )

        self.relu = nn.ReLU(
            inplace=True
        )

    def forward(self, x):

        identity = self.shortcut(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out = out + identity

        out = self.relu(out)

        return out


# ============================================================
# Squeeze-and-Excitation
# ============================================================

class SEBlock(nn.Module):
    """
    Squeeze-and-Excitation block.

    Reduction ratio = 4.
    """

    def __init__(
        self,
        channels,
        reduction=4,
    ):
        super().__init__()

        hidden = channels // reduction

        self.pool = nn.AdaptiveAvgPool2d(1)

        self.fc1 = nn.Conv2d(
            channels,
            hidden,
            kernel_size=1,
            bias=True,
        )

        self.relu = nn.ReLU(
            inplace=True
        )

        self.fc2 = nn.Conv2d(
            hidden,
            channels,
            kernel_size=1,
            bias=True,
        )

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):

        scale = self.pool(x)

        scale = self.fc1(scale)
        scale = self.relu(scale)
        scale = self.fc2(scale)
        scale = self.sigmoid(scale)

        return x * scale


# ============================================================
# Cross-Polarization Fusion Block
# ============================================================

class CPFBlock(nn.Module):
    """
    Cross-Polarization Fusion Block.

    1. Independent SE recalibration
    2. Bidirectional cross-gating
    3. Concatenation
    4. 1x1 projection from 128 -> 64
    """

    def __init__(self, channels=64):
        super().__init__()

        # ----------------------------------------------------
        # Independent SE recalibration
        # ----------------------------------------------------

        self.se_vv = SEBlock(
            channels,
            reduction=4,
        )

        self.se_vh = SEBlock(
            channels,
            reduction=4,
        )

        # ----------------------------------------------------
        # Cross-gating
        #
        # VH generates gate for VV
        # VV generates gate for VH
        # ----------------------------------------------------

        self.gate_vv = nn.Conv2d(
            channels,
            channels,
            kernel_size=1,
            bias=True,
        )

        self.gate_vh = nn.Conv2d(
            channels,
            channels,
            kernel_size=1,
            bias=True,
        )

        # ----------------------------------------------------
        # Fusion projection
        # ----------------------------------------------------

        self.projection = nn.Conv2d(
            channels * 2,
            channels,
            kernel_size=1,
            bias=True,
        )

    def forward(self, vv, vh):

        # ----------------------------------------------------
        # Step 1: independent SE
        # ----------------------------------------------------

        vv = self.se_vv(vv)
        vh = self.se_vh(vh)

        # ----------------------------------------------------
        # Step 2: bidirectional cross-gating
        # ----------------------------------------------------

        # VH guides VV
        vv_gate = torch.sigmoid(
            self.gate_vv(vh)
        )

        # VV guides VH
        vh_gate = torch.sigmoid(
            self.gate_vh(vv)
        )

        vv = vv * vv_gate
        vh = vh * vh_gate

        # ----------------------------------------------------
        # Step 3: concatenate
        # ----------------------------------------------------

        fused = torch.cat(
            [vv, vh],
            dim=1,
        )

        # ----------------------------------------------------
        # Step 4: 128 -> 64
        # ----------------------------------------------------

        fused = self.projection(
            fused
        )

        return fused


# ============================================================
# PolarFuseNet
# ============================================================

class PolarFuseNet(nn.Module):
    """
    PolarFuseNet research-faithful reconstruction.

    Input:
        [B, 2, H, W]

    Channel 0:
        VV

    Channel 1:
        VH

    Main output:
        [B, 1, H, W]

    Auxiliary output:
        [B, 1, H, W]

    Auxiliary head is used during training only.
    """

    def __init__(self):
        super().__init__()

        # ====================================================
        # 1. Independent polarization encoders
        # ====================================================

        self.vv_encoder = ConvBlock(
            1,
            64,
        )

        self.vh_encoder = ConvBlock(
            1,
            64,
        )

        # ====================================================
        # 2. Cross-Polarization Fusion
        # ====================================================

        self.cpf = CPFBlock(
            channels=64,
        )

        # ====================================================
        # 3. Shared encoder
        #
        # Downsampling occurs ONLY through MaxPool.
        # ====================================================

        self.pool1 = nn.MaxPool2d(
            kernel_size=2,
            stride=2,
        )

        self.encoder1 = ConvBlock(
            64,
            128,
        )

        self.pool2 = nn.MaxPool2d(
            kernel_size=2,
            stride=2,
        )

        self.encoder2 = ConvBlock(
            128,
            256,
        )

        # ====================================================
        # 4. Decoder stage 1
        # ====================================================

        self.up1 = nn.ConvTranspose2d(
            256,
            128,
            kernel_size=2,
            stride=2,
            bias=True,
        )

        # Skip:
        # encoder1 -> 128
        #
        # Concatenation:
        # up1 = 128
        # skip = 128
        # total = 256
        #
        # Therefore ConvBlock is 256 -> 128.

        self.skip1 = nn.Conv2d(
            128,
            128,
            kernel_size=1,
            bias=True,
        )

        self.decoder1 = ConvBlock(
            256,
            128,
        )

        # ====================================================
        # 5. Decoder stage 2
        # ====================================================

        self.up2 = nn.ConvTranspose2d(
            128,
            64,
            kernel_size=2,
            stride=2,
            bias=True,
        )

        # Skip:
        # CPF output -> 64
        #
        # Concatenation:
        # up2 = 64
        # skip = 64
        # total = 128
        #
        # Therefore ConvBlock is 128 -> 64.

        self.skip2 = nn.Conv2d(
            64,
            64,
            kernel_size=1,
            bias=True,
        )

        self.decoder2 = ConvBlock(
            128,
            64,
        )

        # ====================================================
        # 6. Main segmentation head
        # ====================================================

        self.main_head = nn.Conv2d(
            64,
            1,
            kernel_size=1,
            bias=True,
        )

        # ====================================================
        # 7. Auxiliary head
        #
        # Attached directly to CPF output.
        # ====================================================

        self.aux_head = nn.Conv2d(
            64,
            1,
            kernel_size=1,
            bias=True,
        )

    # ========================================================
    # Forward
    # ========================================================

    def forward(
        self,
        x,
        return_aux=False,
    ):

        original_size = x.shape[-2:]

        # ====================================================
        # Split Sentinel-1 polarizations
        # ====================================================

        vv = x[:, 0:1, :, :]
        vh = x[:, 1:2, :, :]

        # ====================================================
        # Independent VV / VH feature extraction
        # ====================================================

        vv_features = self.vv_encoder(vv)

        vh_features = self.vh_encoder(vh)

        # ====================================================
        # Cross-Polarization Fusion
        # ====================================================

        fused = self.cpf(
            vv_features,
            vh_features,
        )

        # ====================================================
        # Auxiliary prediction
        #
        # Auxiliary head is attached directly to CPF output.
        # ====================================================

        aux_logits = self.aux_head(
            fused
        )

        # ====================================================
        # Shared encoder stage 1
        # ====================================================

        x1 = self.pool1(
            fused
        )

        x1 = self.encoder1(
            x1
        )

        # ====================================================
        # Shared encoder stage 2
        # ====================================================

        x2 = self.pool2(
            x1
        )

        x2 = self.encoder2(
            x2
        )

        # ====================================================
        # Decoder stage 1
        # ====================================================

        d1 = self.up1(
            x2
        )

        # Refine skip
        skip1 = self.skip1(
            x1
        )

        # Safety alignment
        if d1.shape[-2:] != skip1.shape[-2:]:
            d1 = F.interpolate(
                d1,
                size=skip1.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        # Concatenative skip connection
        d1 = torch.cat(
            [
                d1,
                skip1,
            ],
            dim=1,
        )

        d1 = self.decoder1(
            d1
        )

        # ====================================================
        # Decoder stage 2
        # ====================================================

        d2 = self.up2(
            d1
        )

        # Refine CPF skip
        skip2 = self.skip2(
            fused
        )

        # Safety alignment
        if d2.shape[-2:] != skip2.shape[-2:]:
            d2 = F.interpolate(
                d2,
                size=skip2.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        # Concatenative skip connection
        d2 = torch.cat(
            [
                d2,
                skip2,
            ],
            dim=1,
        )

        d2 = self.decoder2(
            d2
        )

        # ====================================================
        # Main prediction
        # ====================================================

        logits = self.main_head(
            d2
        )

        # ====================================================
        # Restore original resolution
        # ====================================================

        if logits.shape[-2:] != original_size:

            logits = F.interpolate(
                logits,
                size=original_size,
                mode="bilinear",
                align_corners=False,
            )

        if aux_logits.shape[-2:] != original_size:

            aux_logits = F.interpolate(
                aux_logits,
                size=original_size,
                mode="bilinear",
                align_corners=False,
            )

        # ====================================================
        # Return
        # ====================================================

        if return_aux:

            return logits, aux_logits

        return logits


# ============================================================
# Parameter counter
# ============================================================

def count_parameters(model):

    total = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    return total, trainable


# ============================================================
# Architecture test
# ============================================================

if __name__ == "__main__":

    print("=" * 60)
    print(
        "PolarFuseNet Architecture Test"
    )
    print("=" * 60)

    # --------------------------------------------------------
    # Device
    # --------------------------------------------------------

    if torch.cuda.is_available():

        device = torch.device(
            "cuda"
        )

        print(
            "Device:",
            device,
        )

        print(
            "GPU:",
            torch.cuda.get_device_name(0),
        )

    else:

        device = torch.device(
            "cpu"
        )

        print(
            "Device:",
            device,
        )

    # --------------------------------------------------------
    # CUDA memory
    # --------------------------------------------------------

    if torch.cuda.is_available():

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    # --------------------------------------------------------
    # Create model
    # --------------------------------------------------------

    model = PolarFuseNet().to(
        device
    )

    print(
        "Model created successfully."
    )

    # --------------------------------------------------------
    # Parameters
    # --------------------------------------------------------

    total_params, trainable_params = (
        count_parameters(model)
    )

    print(
        "Total parameters:",
        f"{total_params:,}",
    )

    print(
        "Trainable parameters:",
        f"{trainable_params:,}",
    )

    # --------------------------------------------------------
    # Test input
    # --------------------------------------------------------

    x = torch.randn(
        1,
        2,
        512,
        512,
        device=device,
    )

    print(
        "Input shape:",
        tuple(x.shape),
    )

    # --------------------------------------------------------
    # Evaluation
    # --------------------------------------------------------

    model.eval()

    with torch.no_grad():

        logits, aux_logits = model(
            x,
            return_aux=True,
        )

    # --------------------------------------------------------
    # Output shapes
    # --------------------------------------------------------

    print(
        "Main output:",
        tuple(logits.shape),
    )

    print(
        "Auxiliary output:",
        tuple(aux_logits.shape),
    )

    expected_shape = (
        1,
        1,
        512,
        512,
    )

    if tuple(logits.shape) != expected_shape:

        raise RuntimeError(
            f"Unexpected main output shape: "
            f"{tuple(logits.shape)}"
        )

    if tuple(aux_logits.shape) != expected_shape:

        raise RuntimeError(
            f"Unexpected auxiliary output shape: "
            f"{tuple(aux_logits.shape)}"
        )

    # --------------------------------------------------------
    # Numerical checks
    # --------------------------------------------------------

    if not torch.isfinite(
        logits
    ).all():

        raise RuntimeError(
            "Main logits contain NaN/Inf."
        )

    if not torch.isfinite(
        aux_logits
    ).all():

        raise RuntimeError(
            "Auxiliary logits contain NaN/Inf."
        )

    print(
        "Main output contains only finite values."
    )

    print(
        "Auxiliary output contains only finite values."
    )

    # --------------------------------------------------------
    # Statistics
    # --------------------------------------------------------

    print(
        "Main output min:",
        logits.min().item(),
    )

    print(
        "Main output max:",
        logits.max().item(),
    )

    print(
        "Main output mean:",
        logits.mean().item(),
    )

    # --------------------------------------------------------
    # CUDA memory
    # --------------------------------------------------------

    if torch.cuda.is_available():

        allocated = (
            torch.cuda.memory_allocated()
            / (1024 ** 3)
        )

        reserved = (
            torch.cuda.memory_reserved()
            / (1024 ** 3)
        )

        peak = (
            torch.cuda.max_memory_allocated()
            / (1024 ** 3)
        )

        print(
            f"GPU allocated: {allocated:.3f} GB"
        )

        print(
            f"GPU reserved:  {reserved:.3f} GB"
        )

        print(
            f"Peak VRAM:     {peak:.3f} GB"
        )

    # --------------------------------------------------------
    # Final
    # --------------------------------------------------------

    print("=" * 60)
    print(
        "PolarFuseNet architecture test PASSED"
    )
    print("=" * 60)