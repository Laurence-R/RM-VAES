"""RM-VAES: learnable, interpretable preprocessing of ROD's raw frames for a night-time detector.

Typical use::

    from rmvaes.preprocess import RodPreprocessor

    pre = RodPreprocessor(predict=True).cuda().eval()
    rgb = pre(codes)  # (N, 4, H, W) square-root codes in [0, 1] -> (N, 3, H, W) RGB in [0, 1]

The IMP2026 version (L-R, HDR to 8-bit LDR) lives in its own repository,
Laurence-R/rmvaes-imp2026; the LOD-era code is under the tag ``imp2026-lod``.
"""
