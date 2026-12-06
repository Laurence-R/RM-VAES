"""RM-VAES: real-time machine-preferred high-bit-depth preprocessing for night driving.

Typical use::

    from rmvaes import get_device, load_hdr_image, load_segmenter, process_batch

    device = get_device()
    model = load_segmenter().to(device)
    hdr = load_hdr_image("frame.png").unsqueeze(0).to(device)  # LOD RAW_dark / 65535
    result = process_batch(hdr, model)  # result.fused: BT.709-encoded, high bit depth
    later = process_batch(next_hdr, model, noise=result.noise)  # video: reuse the noise estimate
"""

from rmvaes.device import get_device
from rmvaes.io import load_hdr_image
from rmvaes.pipeline import NoiseParams, PipelineResult, process_batch, process_batch_gpu
from rmvaes.segmenter import load_segmenter

__all__ = [
    "NoiseParams",
    "PipelineResult",
    "get_device",
    "load_hdr_image",
    "load_segmenter",
    "process_batch",
    "process_batch_gpu",
]
