"""Ordinary interpolation architectures with independent processing and losses."""

from .li2022_caunet import Li2022CAUNet
from .liu2022_wrdl import Liu2022WRDL
from .yu2022_anet import Yu2022ANet

from .park2022_cfunet import Park2022CFUNet

__all__ = ["Li2022CAUNet", "Liu2022WRDL", "Yu2022ANet", "Park2022CFUNet"]
