import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18


# ============================================================
# Maxout Convolution
# ============================================================

class MaxoutConv(nn.Module):
    """
    Convolution + BatchNorm + optional Dropout + Maxout.

    Maxout creates multiple candidate feature responses for
    every output channel and selects the maximum response.
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        stride=1,
        padding=1,
        dilation=1,
        pieces=2,
        dropout=0.0,
    ):
        super().__init__()

        self.out_channels = out_channels
        self.pieces = pieces

        self.conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels * pieces,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            bias=False,
        )

        self.bn = nn.BatchNorm2d(
            out_channels * pieces
        )

        if dropout > 0:
            self.dropout = nn.Dropout2d(
                p=dropout
            )
        else:
            self.dropout = nn.Identity()

    def forward(self, x):

        x = self.conv(x)

        x = self.bn(x)

        x = self.dropout(x)

        batch_size = x.shape[0]
        height = x.shape[2]
        width = x.shape[3]

        x = x.view(
            batch_size,
            self.out_channels,
            self.pieces,
            height,
            width,
        )

        x = torch.max(
            x,
            dim=2
        ).values

        return x


# ============================================================
# Maxout ASPP
# ============================================================

class MaxoutASPP(nn.Module):
    """
    Maxout-enhanced Atrous Spatial Pyramid Pooling.

    Branches:

        1x1 convolution
        3x3 convolution, dilation 6
        3x3 convolution, dilation 12
        3x3 convolution, dilation 18
        image-level pooling

    All branches produce the same spatial resolution.
    """

    def __init__(
        self,
        in_channels,
        out_channels=256,
    ):
        super().__init__()

        # ----------------------------------------------------
        # 1x1 branch
        # ----------------------------------------------------

        self.branch1 = MaxoutConv(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=1,
            padding=0,
            dilation=1,
            pieces=2,
            dropout=0.10,
        )

        # ----------------------------------------------------
        # 3x3 dilation 6
        # ----------------------------------------------------

        self.branch2 = MaxoutConv(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=3,
            padding=6,
            dilation=6,
            pieces=2,
            dropout=0.10,
        )

        # ----------------------------------------------------
        # 3x3 dilation 12
        # ----------------------------------------------------

        self.branch3 = MaxoutConv(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=3,
            padding=12,
            dilation=12,
            pieces=2,
            dropout=0.10,
        )

        # ----------------------------------------------------
        # 3x3 dilation 18
        # ----------------------------------------------------

        self.branch4 = MaxoutConv(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=3,
            padding=18,
            dilation=18,
            pieces=2,
            dropout=0.10,
        )

        # ----------------------------------------------------
        # Image-level pooling
        # ----------------------------------------------------

        self.global_pool = nn.AdaptiveAvgPool2d(
            output_size=1
        )

        # IMPORTANT:
        #
        # Do NOT use BatchNorm here.
        #
        # After global pooling:
        #
        # [B, C, 1, 1]
        #
        # With B=1, BatchNorm cannot calculate training
        # statistics.
        #
        # Therefore we use Conv + ReLU only.
        # ----------------------------------------------------

        self.global_conv = nn.Sequential(
            nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=1,
                bias=True,
            ),
            nn.ReLU(inplace=True),
        )

        # ----------------------------------------------------
        # ASPP feature projection
        # ----------------------------------------------------

        self.project = MaxoutConv(
            in_channels=out_channels * 5,
            out_channels=out_channels,
            kernel_size=1,
            padding=0,
            dilation=1,
            pieces=2,
            dropout=0.10,
        )

    def forward(self, x):

        height = x.shape[-2]
        width = x.shape[-1]

        # ----------------------------------------------------
        # Multi-scale branches
        # ----------------------------------------------------

        branch1 = self.branch1(x)

        branch2 = self.branch2(x)

        branch3 = self.branch3(x)

        branch4 = self.branch4(x)

        # ----------------------------------------------------
        # Global context branch
        # ----------------------------------------------------

        global_features = self.global_pool(x)

        global_features = self.global_conv(
            global_features
        )

        global_features = F.interpolate(
            global_features,
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )

        # ----------------------------------------------------
        # Safety check
        # ----------------------------------------------------

        if branch1.shape[-2:] != (height, width):
            raise RuntimeError(
                f"ASPP branch1 has wrong size: "
                f"{branch1.shape}"
            )

        if branch2.shape[-2:] != (height, width):
            raise RuntimeError(
                f"ASPP branch2 has wrong size: "
                f"{branch2.shape}"
            )

        if branch3.shape[-2:] != (height, width):
            raise RuntimeError(
                f"ASPP branch3 has wrong size: "
                f"{branch3.shape}"
            )

        if branch4.shape[-2:] != (height, width):
            raise RuntimeError(
                f"ASPP branch4 has wrong size: "
                f"{branch4.shape}"
            )

        if global_features.shape[-2:] != (height, width):
            raise RuntimeError(
                f"ASPP global branch has wrong size: "
                f"{global_features.shape}"
            )

        # ----------------------------------------------------
        # Concatenate ASPP branches
        # ----------------------------------------------------

        x = torch.cat(
            [
                branch1,
                branch2,
                branch3,
                branch4,
                global_features,
            ],
            dim=1,
        )

        # ----------------------------------------------------
        # Project ASPP features
        # ----------------------------------------------------

        x = self.project(x)

        return x


# ============================================================
# DB-SEN1FloodNet Decoder
# ============================================================

class DBDecoder(nn.Module):
    """
    DeepLabV3+-style decoder.

    High-level ASPP features are combined with low-level
    encoder features.
    """

    def __init__(
        self,
        low_channels,
        high_channels=256,
        low_projection=48,
    ):
        super().__init__()

        # ----------------------------------------------------
        # Low-level feature projection
        # ----------------------------------------------------

        self.low_project = MaxoutConv(
            in_channels=low_channels,
            out_channels=low_projection,
            kernel_size=1,
            padding=0,
            dilation=1,
            pieces=2,
            dropout=0.05,
        )

        # ----------------------------------------------------
        # First decoder refinement
        # ----------------------------------------------------

        self.refine1 = MaxoutConv(
            in_channels=(
                high_channels
                + low_projection
            ),
            out_channels=256,
            kernel_size=3,
            padding=1,
            dilation=1,
            pieces=2,
            dropout=0.10,
        )

        # ----------------------------------------------------
        # Second decoder refinement
        # ----------------------------------------------------

        self.refine2 = MaxoutConv(
            in_channels=256,
            out_channels=256,
            kernel_size=3,
            padding=1,
            dilation=1,
            pieces=2,
            dropout=0.10,
        )

        # ----------------------------------------------------
        # Binary segmentation classifier
        # ----------------------------------------------------

        self.classifier = nn.Conv2d(
            in_channels=256,
            out_channels=1,
            kernel_size=1,
        )

    def forward(
        self,
        high,
        low,
    ):

        # ----------------------------------------------------
        # Upsample high-level features
        # ----------------------------------------------------

        high = F.interpolate(
            high,
            size=low.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        # ----------------------------------------------------
        # Project low-level features
        # ----------------------------------------------------

        low = self.low_project(low)

        # ----------------------------------------------------
        # Concatenate
        # ----------------------------------------------------

        x = torch.cat(
            [
                high,
                low,
            ],
            dim=1,
        )

        # ----------------------------------------------------
        # Decoder refinement
        # ----------------------------------------------------

        x = self.refine1(x)

        x = self.refine2(x)

        # ----------------------------------------------------
        # Flood logits
        # ----------------------------------------------------

        x = self.classifier(x)

        return x


# ============================================================
# DB-SEN1FloodNet
# ============================================================

class DBSEN1FloodNet(nn.Module):
    """
    DB-SEN1FloodNet / DeeplabV3PlusMX.

    Maxout-enhanced DeepLabV3+-style model for
    Sentinel-1 SAR flood segmentation.

    Input:
        [B, 2, H, W]

    Channel 0:
        VV

    Channel 1:
        VH

    Output:
        [B, 1, H, W]

    Output contains raw binary segmentation logits.
    """

    def __init__(
        self,
        in_channels=2,
    ):
        super().__init__()

        # ====================================================
        # ResNet18 encoder
        # ====================================================

        backbone = resnet18(
            weights=None
        )

        # ----------------------------------------------------
        # Change RGB input to Sentinel-1 VV/VH input
        # ----------------------------------------------------

        backbone.conv1 = nn.Conv2d(
            in_channels=in_channels,
            out_channels=64,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False,
        )

        nn.init.kaiming_normal_(
            backbone.conv1.weight,
            mode="fan_out",
            nonlinearity="relu",
        )

        # ----------------------------------------------------
        # Encoder stem
        # ----------------------------------------------------

        self.stem = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
        )

        # ----------------------------------------------------
        # ResNet stages
        # ----------------------------------------------------

        self.layer1 = backbone.layer1

        self.layer2 = backbone.layer2

        self.layer3 = backbone.layer3

        self.layer4 = backbone.layer4

        # ====================================================
        # Maxout ASPP
        # ====================================================

        self.aspp = MaxoutASPP(
            in_channels=512,
            out_channels=256,
        )

        # ====================================================
        # Decoder
        # ====================================================

        self.decoder = DBDecoder(
            low_channels=64,
            high_channels=256,
            low_projection=48,
        )

    def forward(self, x):

        # ----------------------------------------------------
        # Save original input resolution
        # ----------------------------------------------------

        input_size = x.shape[-2:]

        # ----------------------------------------------------
        # Stem
        # ----------------------------------------------------

        x = self.stem(x)

        # ----------------------------------------------------
        # Low-level features
        #
        # 512x512 input
        # approximately becomes
        # 128x128 here
        # ----------------------------------------------------

        low = self.layer1(x)

        # ----------------------------------------------------
        # High-level encoder
        # ----------------------------------------------------

        x = self.layer2(low)

        x = self.layer3(x)

        x = self.layer4(x)

        # ----------------------------------------------------
        # ASPP
        # ----------------------------------------------------

        x = self.aspp(x)

        # ----------------------------------------------------
        # Decoder
        # ----------------------------------------------------

        x = self.decoder(
            high=x,
            low=low,
        )

        # ----------------------------------------------------
        # Restore original resolution
        # ----------------------------------------------------

        x = F.interpolate(
            x,
            size=input_size,
            mode="bilinear",
            align_corners=False,
        )

        return x


# ============================================================
# Model Information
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
# Architecture Test
# ============================================================

if __name__ == "__main__":

    print("=" * 60)
    print(
        "DB-SEN1FloodNet Architecture Test"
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
    # Clear CUDA memory
    # --------------------------------------------------------

    if torch.cuda.is_available():

        torch.cuda.empty_cache()

        torch.cuda.reset_peak_memory_stats()

    # --------------------------------------------------------
    # Create model
    # --------------------------------------------------------

    model = DBSEN1FloodNet(
        in_channels=2
    ).to(device)

    print(
        "Model created successfully."
    )

    # --------------------------------------------------------
    # Parameter count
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
    # Inference mode
    # --------------------------------------------------------

    model.eval()

    with torch.no_grad():

        y = model(x)

    # --------------------------------------------------------
    # Output
    # --------------------------------------------------------

    print(
        "Output shape:",
        tuple(y.shape),
    )

    # --------------------------------------------------------
    # Expected output
    # --------------------------------------------------------

    expected_shape = (
        1,
        1,
        512,
        512,
    )

    if tuple(y.shape) != expected_shape:

        raise RuntimeError(
            "\nUnexpected output shape.\n"
            f"Got:      {tuple(y.shape)}\n"
            f"Expected: {expected_shape}"
        )

    # --------------------------------------------------------
    # Check NaN / Inf
    # --------------------------------------------------------

    if not torch.isfinite(y).all():

        raise RuntimeError(
            "Model output contains "
            "NaN or Inf values."
        )

    print(
        "Output contains only finite values."
    )

    # --------------------------------------------------------
    # Output statistics
    # --------------------------------------------------------

    print(
        "Output min:",
        y.min().item(),
    )

    print(
        "Output max:",
        y.max().item(),
    )

    print(
        "Output mean:",
        y.mean().item(),
    )

    # --------------------------------------------------------
    # GPU memory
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
    # Final status
    # --------------------------------------------------------

    print("=" * 60)
    print(
        "DB-SEN1FloodNet architecture test PASSED"
    )
    print("=" * 60)