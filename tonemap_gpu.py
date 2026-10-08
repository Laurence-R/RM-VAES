import cv2
import torch
from tqdm import tqdm

# This script implement many kinds of Tone Mapping methods On GPU

def linear_tm_gpu(cpu_images: list, device: torch.device, gamma: float = 1.0) -> list:
    """
    在指定的 GPU 上執行純粹的 Linear Tone Mapping 數學運算
    注意：因為我們只做純數學運算，所以不需要像卷積神經網路一樣把維度轉成 CHW
    直接保留 OpenCV 預設的 HWC 維度即可。
    """
    gpu_results = []
    
    for img_np in tqdm(cpu_images):
        # 1. 從 CPU 記憶體上傳至 GPU (Tensor)
        img_t = torch.from_numpy(img_np).to(device)
        
        # 2. Linear Tone Mapping 演算法
        # 找出整張影像中的最大亮度值
        max_val = torch.max(img_t)
        
        if max_val > 0:
            # 將數值線性縮放至 0.0 ~ 1.0
            img_t = img_t / max_val
            
        # Gamma 校正 (非 1.0 時才執行)
        if gamma != 1.0:
             img_t = torch.clamp(img_t, min=0.0)
             img_t = torch.pow(img_t, 1.0 / gamma)
             
        # 3. 轉回 [0, 255] 範圍
        img_t = img_t * 255.0
        
        # 限制極端值並轉換為 8-bit 整數型態 (uint8)
        img_t = torch.clamp(img_t, min=0, max=255).to(torch.uint8)
        
        # 將運算完畢的 Tensor 留在 GPU 記憶體中，只將參考加入清單
        gpu_results.append(img_t)
        
    # 等待 GPU 序列中的所有任務運算完畢，確保計時與後續抓取資料的準確性
    if device.type == 'cuda':
        torch.cuda.synchronize()
    elif device.type == 'mps':
        torch.mps.synchronize()
        
    return gpu_results

def reinhard_tm_gpu(cpu_images: list, device: torch.device, gamma: float = 1.0) -> list:
    """
    Applies Reinhard Tone Mapping.
    Converts processed images to PyTorch tensors on the specified device.
    
    Args:
        cpu_images: List of input images (NumPy arrays or PyTorch Tensors on CPU).
        device: Target PyTorch device (e.g., 'cuda:0').
        gamma: Gamma correction value (default 1.0).
    """
    tonemap_reinhard = cv2.createTonemapReinhard(gamma=gamma)
    out_images = []
    
    for img in tqdm(cpu_images):
        # Ensure input is a NumPy array for OpenCV processing
        img_np = img.cpu().numpy() if isinstance(img, torch.Tensor) else img
        
        # Apply tone mapping (OpenCV runs mathematically accurate algorithms)
        ldr_img = tonemap_reinhard.process(img_np)
        if ldr_img is None:
            continue
            
        # Convert 32-bit float [0.0, 1.0] back to 8-bit [0, 255] tensor on target device
        ldr_tensor = torch.from_numpy(ldr_img).to(device)
        ldr_tensor = torch.clamp(ldr_tensor * 255.0, 0, 255).to(torch.uint8)
        out_images.append(ldr_tensor)
        
    return out_images

def drago_tm_gpu(cpu_images: list, device: torch.device, gamma: float = 1.0) -> list:
    """
    Applies Drago Tone Mapping.
    Converts processed images to PyTorch tensors on the specified device.
    """
    # Drago typically retains detail well with these default bias/saturation settings
    tonemap_drago = cv2.createTonemapDrago(gamma=gamma, saturation=1.0, bias=0.85)
    out_images = []
    
    for img in tqdm(cpu_images):
        img_np = img.cpu().numpy() if isinstance(img, torch.Tensor) else img
        
        ldr_img = tonemap_drago.process(img_np)
        if ldr_img is None:
            continue
            
        ldr_tensor = torch.from_numpy(ldr_img).to(device)
        ldr_tensor = torch.clamp(ldr_tensor * 255.0, 0, 255).to(torch.uint8)
        out_images.append(ldr_tensor)
        
    return out_images

def mantiuk_tm_gpu(cpu_images: list, device: torch.device, gamma: float = 1.0) -> list:
    """
    Applies Mantiuk Tone Mapping.
    Converts processed images to PyTorch tensors on the specified device.
    """
    # Mantiuk boosts local contrast; scale controls the strength
    tonemap_mantiuk = cv2.createTonemapMantiuk(gamma=gamma, scale=0.7, saturation=1.0)
    out_images = []
    
    for img in tqdm(cpu_images):
        img_np = img.cpu().numpy() if isinstance(img, torch.Tensor) else img
        
        ldr_img = tonemap_mantiuk.process(img_np)
        if ldr_img is None:
            continue
            
        ldr_tensor = torch.from_numpy(ldr_img).to(device)
        ldr_tensor = torch.clamp(ldr_tensor * 255.0, 0, 255).to(torch.uint8)
        out_images.append(ldr_tensor)
        
    return out_images