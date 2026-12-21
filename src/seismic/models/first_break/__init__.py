"""First-break logits variants with original segmentation-head parameter keys."""

from ..common.unet import UNet
from ..common.res_unet import UNet as ResUNet
from ..common.atten_unet import UNet as AttentionUNet
from .dncnn_seg import DnCNNSeg
from .dsu_net import DSUNet
from .stunet import STUNet
from .hunet import HUNet


class FirstBreakUNet(UNet):
    """Retained first-break U-Net; shared math, explicit checkpoint head identity."""

    _head_name = "segmentation_head"


class FirstBreakResUNet(ResUNet):
    """Retained first-break residual U-Net."""

    _head_name = "segmentation_head"


class FirstBreakAttentionUNet(AttentionUNet):
    """Retained first-break attention U-Net."""

    _head_name = "segmentation_head"


__all__ = [
    "FirstBreakUNet",
    "FirstBreakResUNet",
    "FirstBreakAttentionUNet",
    "DnCNNSeg",
    "DSUNet",
    "STUNet",
    "HUNet",
]
