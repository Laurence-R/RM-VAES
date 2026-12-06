"""Bit-exact regression check for the RM-VAES pipeline.

Record outputs before touching ``rmvaes/``, then compare after:

    uv run python scripts/regression.py record
    ... edit code ...
    uv run python scripts/regression.py compare

Outputs live in ``.regression/`` (git-ignored). ``compare`` exits non-zero on
any difference. A pure refactor must report ``ALL IDENTICAL``; an intended
algorithm change should be recorded again and noted in ``docs/STATUS.md``.
Needs CUDA, the TensorRT engines of both segmenters (the HBD one and
IMP2026's, for the ``l-r`` baseline) and of the object protector
(``scripts/export_engine.py --protector``), and a few LOD ``RAW_dark`` PNGs in
``input-images/``.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import torch

from rmvaes.io import load_hdr_image
from rmvaes.methods import imp2026_lr
from rmvaes.paths import LEGACY_SEGMENTER_WEIGHTS, REPO_ROOT
from rmvaes.pipeline import process_batch
from rmvaes.protector import load_protector
from rmvaes.segmenter import load_segmenter
from rmvaes.tonemap import linear_tm_gpu, reinhard_tm_gpu

STORE = REPO_ROOT / ".regression" / "tensors.npz"


def collect(image_count: int) -> dict[str, np.ndarray]:
    """Run every public pipeline path on a fixed sample and return CPU arrays.

    Args:
        image_count: How many images from ``input-images/`` to use (sorted by name).

    Returns:
        results: Name to float32 array.

    Raises:
        SystemExit: CUDA or the sample images are missing.
    """
    if not torch.cuda.is_available():
        sys.exit("需要 CUDA。")
    paths = sorted((REPO_ROOT / "input-images").glob("*.png"))[:image_count]
    if not paths:
        sys.exit("input-images/ 沒有 PNG。")
    device = torch.device("cuda")
    model = load_segmenter().to(device)
    legacy = load_segmenter(LEGACY_SEGMENTER_WEIGHTS).to(device)
    hdrs = [load_hdr_image(str(path)).to(device) for path in paths]
    out: dict[str, torch.Tensor] = {}
    with torch.inference_mode():
        for index, hdr in enumerate(hdrs):
            result = process_batch(hdr.unsqueeze(0), model)
            out[f"single{index}"] = result.fused
            out[f"noise{index}"] = torch.cat([result.noise.a, result.noise.b], dim=1)
        if len({tuple(h.shape) for h in hdrs}) == 1:
            out["batch"] = process_batch(torch.stack(hdrs), model).fused
        shown = process_batch(hdrs[0].unsqueeze(0), model, previews=True)
        out["preview_clahe"], out["preview_mask"] = shown.clahe, shown.mask
        out["reused_noise"] = process_batch(hdrs[1 % len(hdrs)].unsqueeze(0), model, noise=shown.noise).fused
        out["no_denoise"] = process_batch(hdrs[0].unsqueeze(0), model, denoise=False).fused
        protected = process_batch(hdrs[0].unsqueeze(0), model, previews=True, protector=load_protector())
        out["protected"], out["protected_objects"] = protected.fused, protected.objects
        otsu = process_batch(hdrs[0].unsqueeze(0), None, previews=True, weight_source="otsu")
        out["otsu"], out["otsu_weight"] = otsu.fused, otsu.mask
        out["imp2026_lr"] = imp2026_lr(hdrs[0].unsqueeze(0), legacy)
        out["linear"] = linear_tm_gpu(hdrs[0])
        out["reinhard"] = reinhard_tm_gpu(hdrs[0], gamma=2.2, intensity=0.5, color_adapt=0.3)
    return {name: tensor.detach().float().cpu().numpy() for name, tensor in out.items()}


def main() -> None:
    """Record or compare, depending on the first argument."""
    parser = argparse.ArgumentParser(description="RM-VAES 輸出逐位元回歸檢查")
    parser.add_argument("action", choices=("record", "compare"))
    parser.add_argument("--images", type=int, default=4, help="使用 input-images/ 前幾張，預設 4")
    args = parser.parse_args()

    results = collect(args.images)
    if args.action == "record":
        STORE.parent.mkdir(exist_ok=True)
        np.savez_compressed(STORE, **results)
        print(f"已記錄 {len(results)} 組輸出到 {STORE}")
        return

    if not STORE.is_file():
        sys.exit(f"找不到 {STORE}，先在修改前執行 record。")
    reference = np.load(STORE)
    identical = set(reference.files) == set(results)
    for name in sorted(set(reference.files) | set(results)):
        if name not in reference.files or name not in results:
            print(f"MISSING {name}")
            continue
        diff = float(np.abs(reference[name] - results[name]).max()) if reference[name].shape == results[name].shape else float("inf")
        identical &= diff == 0
        print(f"{'OK  ' if diff == 0 else 'DIFF'} {name:17s} maxabs={diff:.3g}")
    print("ALL IDENTICAL" if identical else "MISMATCH")
    sys.exit(0 if identical else 1)


if __name__ == "__main__":
    main()
