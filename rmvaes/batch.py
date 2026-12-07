"""Folder-level processing: chunks of 32 are loaded, processed, written as 16-bit PNGs, then freed."""

from __future__ import annotations

import os
import time

import torch
from tqdm import tqdm
from ultralytics import YOLO

from rmvaes.config import CHUNK_SIZE
from rmvaes.device import release_gpu_memory
from rmvaes.io import (
    get_image_paths,
    iter_chunks,
    load_all_hdr_images,
    save_hbd_images,
    stack_same_size,
    upload_to_gpu,
)
from rmvaes.pipeline import process_batch_gpu
from rmvaes.protector import Protector


def run_gpu_pipeline(
    gpu_images: list[torch.Tensor],
    model: YOLO | None,
    denoise: bool = True,
    protector: Protector | None = None,
    weight_source: str = "segmenter",
) -> list[torch.Tensor]:
    """Process every GPU-resident HDR image.

    Same-size images are stacked and run as one batch; each image still gets
    its own noise estimate. Mixed sizes stay on GPU and are processed one by one.

    Args:
        gpu_images: BT.709-encoded RGB tensors of shape (3, H, W) already on GPU.
        model: High-bit-depth segmenter on the same device.
        denoise: ``False`` skips the noise estimate and the denoiser.
        protector: Object protector, or ``None``.
        weight_source: ``"segmenter"`` or ``"otsu"`` (the #58 ablation).

    Returns:
        outputs: Fused high-bit-depth tensors of shape (3, H, W) still on GPU.
    """
    batch = stack_same_size(gpu_images)
    if batch is not None:
        fused = process_batch_gpu(batch, model, denoise, protector, weight_source)
        return list(fused.unbind(dim=0))

    outputs: list[torch.Tensor] = []
    for hdr in tqdm(gpu_images, desc="GPU 前處理"):
        outputs.append(process_batch_gpu(hdr.unsqueeze(0), model, denoise, protector, weight_source)[0])
    return outputs


def process_image_chunk(
    image_paths: list[str],
    model: YOLO | None,
    device: torch.device,
    output_folder: str,
    denoise: bool = True,
    protector: Protector | None = None,
    weight_source: str = "segmenter",
) -> int:
    """Load, process, and save one chunk, then free its tensors.

    Args:
        image_paths: Paths for this chunk.
        model: YOLO model already on ``device``.
        device: Compute device.
        output_folder: Directory for the 16-bit PNG outputs.
        denoise: ``False`` skips the noise estimate and the denoiser.
        protector: Object protector, or ``None``.
        weight_source: ``"segmenter"`` or ``"otsu"`` (the #58 ablation).

    Returns:
        count: Number of images written.
    """
    cpu_images, valid_paths = load_all_hdr_images(image_paths)
    if not cpu_images:
        return 0

    gpu_images = upload_to_gpu(cpu_images, device)
    del cpu_images
    gpu_outputs = run_gpu_pipeline(gpu_images, model, denoise, protector, weight_source)
    del gpu_images
    save_hbd_images(gpu_outputs, valid_paths, output_folder)
    count = len(valid_paths)
    del gpu_outputs
    release_gpu_memory()
    return count


def process_folder(
    input_folder: str,
    output_folder: str,
    model: YOLO | None,
    device: torch.device,
    pattern: str = "*.png",
    chunk_size: int = CHUNK_SIZE,
    denoise: bool = True,
    protector: Protector | None = None,
    weight_source: str = "segmenter",
) -> int:
    """Run the pipeline over every matching image in a folder.

    Args:
        input_folder: Directory of HDR images.
        output_folder: Directory for the fused 16-bit PNGs. Created when missing.
        model: Dark-region segmenter already on ``device``.
        device: Compute device.
        pattern: Glob for input file names. Default ``*.png``.
        chunk_size: Images held in memory at once. Default 32.
        denoise: ``False`` skips the noise estimate and the denoiser.
        protector: Object protector, or ``None``.
        weight_source: ``"segmenter"`` or ``"otsu"`` (the #58 ablation).

    Returns:
        written: Number of images written.
    """
    os.makedirs(output_folder, exist_ok=True)
    image_paths = get_image_paths(input_folder, pattern)
    if not image_paths:
        print(f"在 {input_folder} 中找不到任何影像。")
        return 0

    chunks = iter_chunks(image_paths, chunk_size)
    print(f"\n找到 {len(image_paths)} 張影像，每 {chunk_size} 張一輪載入、處理、寫出。")
    written = 0
    start_time = time.time()
    for index, chunk in enumerate(chunks, start=1):
        print(f"\n第 {index}/{len(chunks)} 輪（{len(chunk)} 張）")
        written += process_image_chunk(chunk, model, device, output_folder, denoise, protector, weight_source)
    elapsed = time.time() - start_time
    print(f"\n已處理 {written} 張影像，輸出至 {output_folder}，耗時 {elapsed:.1f} 秒。")
    return written
