import os
import glob
import cv2
import numpy as np
import time
import torch
from tqdm import tqdm

from tonemap_gpu import linear_tm_gpu, reinhard_tm_gpu, drago_tm_gpu, mantiuk_tm_gpu

# This script is for "Baseline + Tone Mapping" On GPU only

def get_device() -> torch.device:
    """
    自動偵測系統支援的硬體加速裝置 (CUDA, MPS, 或是 CPU)
    """
    if torch.cuda.is_available():
        print("偵測到 NVIDIA GPU (CUDA)，將使用 CUDA 進行加速。")
        return torch.device('cuda')
    elif torch.backends.mps.is_available():
        print("偵測到 Apple Silicon (MPS)，將使用 Mac GPU 進行加速。")
        return torch.device('mps')
    else:
        print("警告：未偵測到 GPU 加速環境，將退回使用 CPU。")
        return torch.device('cpu')

def get_image_paths(folder_path: str, extension: str = "*.png") -> list:
    """取得資料夾內所有特定副檔名的影像路徑"""
    if not os.path.exists(folder_path):
        print(f"錯誤：找不到資料夾 '{folder_path}'。")
        return []
    search_pattern = os.path.join(folder_path, extension)
    return [os.path.abspath(p) for p in glob.glob(search_pattern)]

def load_hdr_image(path: str) -> np.ndarray:
    """將影像讀取至 CPU 記憶體中，並轉為 3 通道 32-bit float"""
    img = cv2.imread(path, cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR)
    if img is None:
        print(f"無法讀取影像: {path}")
        return None
    if img.shape[-1] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img.astype(np.float32)

def main():
    input_folder = "./input-images"
    output_folder = "./output-images-mantiuk"
    os.makedirs(output_folder, exist_ok=True)
    
    # 決定運算裝置
    device = get_device()
    
    image_paths = get_image_paths(input_folder, "*.png")
    if not image_paths:
        print(f"在 {input_folder} 中找不到任何影像。")
        return
        
    print(f"\n找到 {len(image_paths)} 張影像，開始載入 CPU 記憶體...")
    
    # 【階段一】硬碟 I/O：讀取所有影像
    cpu_images = []
    valid_paths = []
    for path in tqdm(image_paths):
        img = load_hdr_image(path)
        if img is not None:
            cpu_images.append(img)
            valid_paths.append(path)
            
    print("\n開始進行 GPU Tone Mapping 運算...")
    start_time = time.time()
    
    # 【階段二】GPU 密集運算：將資料送上 GPU 處理並保留在 VRAM 中
    gpu_ldr_images = mantiuk_tm_gpu(cpu_images, device, gamma=1.0)
    
    gpu_time = time.time() - start_time
    print(f"GPU 運算完成！耗時: {gpu_time:.4f} 秒。")
    
    # 【階段三】硬碟 I/O：將結果下載回 CPU 並儲存
    print("\n將結果從 GPU 記憶體下載回 CPU 並寫入硬碟...")
    for i, gpu_img in enumerate(tqdm(gpu_ldr_images)):
        # 關鍵差異：使用 .cpu().numpy() 將 PyTorch Tensor 下載回 CPU 並轉為 NumPy 陣列
        cpu_ldr_img = gpu_img.cpu().numpy()
        
        original_filename = os.path.basename(valid_paths[i])
        save_path = os.path.join(output_folder, original_filename)
        
        cv2.imwrite(save_path, cpu_ldr_img)
        
    print("\n所有任務順利完成！")

if __name__ == "__main__":
    main()