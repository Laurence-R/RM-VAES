"""RM-VAES: real-time machine-preferred HDR-to-LDR preprocessing.

Typical use::

    from rmvaes import get_device, load_hdr_image, load_segmenter, process_batch

    device = get_device()
    model = load_segmenter().to(device)
    hdr = load_hdr_image("frame.png").unsqueeze(0).to(device)
    ldr = process_batch(hdr, model).fused
"""

from rmvaes.device import get_device
from rmvaes.io import load_hdr_image
from rmvaes.pipeline import PipelineResult, process_batch, process_batch_gpu
from rmvaes.segmenter import load_segmenter

__all__ = [
    "PipelineResult",
    "get_device",
    "load_hdr_image",
    "load_segmenter",
    "process_batch",
    "process_batch_gpu",
]
