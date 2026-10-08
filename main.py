import cv2
import torch
import kornia as K
import numpy as np
import os
from tqdm import tqdm
from ultralytics import YOLO
import torchvision.io as tv_io
import concurrent.futures
from tonemap import linear_tm, reinhard_tm, drago_tm, mantiuk_tm

disk_writer_pool = concurrent.futures.ThreadPoolExecutor(max_workers=4)


# This script is for Our main method

def img_file_path(folder_path: str) -> list[str]:
    img_paths = []

    if not os.path.exists(folder_path):
        print(f"Image folder {folder_path} does not exist")
        return img_paths

    for root, dirs, files in os.walk(folder_path):
        for file in files:
            if file.endswith(".png"):
                full_path = os.path.abspath(os.path.join(root, file))
                img_paths.append(full_path)

    return img_paths


def img_loader(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    return img


def to_float32(img: np.ndarray) -> np.ndarray:
    """Convert Image data type from uint8/uint16 to normalized float32 format"""
    if img.dtype == np.uint16:
        return img.astype(np.float32) / 65535.0
    if img.dtype == np.uint8:
        return img.astype(np.float32) / 255.0
    return img.astype(np.float32)


def get_dark_mask(img: np.ndarray) -> np.ndarray:
    """Use yolo model to segment the dark regions
    Args:
        img: np.ndarray, the image to be segmented
    Returns:
        mask: np.ndarray, the mask of the dark regions
    """
    model = YOLO("yolo26l-sem-dark.pt")
    results = model.predict(img, save=False, verbose=False)

    dark_mask = [result.semantic_mask.data.cpu().numpy() for result in results]
   
    return dark_mask[0]

    
def apply_clahe(img: np.ndarray, clip_limit=2.0, grid_size=(16, 16)) -> np.ndarray:
    if img.dtype != np.float32:
        raise ValueError("輸入影像必須是 float32 型態！")

    img_tensor = K.image.image_to_tensor(img).float()
    img_tensor = img_tensor.unsqueeze(0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    img_tensor = img_tensor.to(device)

    img_ycbcr = K.color.rgb_to_ycbcr(img_tensor)
    y_channel = img_ycbcr[:, :1, :, :]
    cbcr_channels = img_ycbcr[:, 1:, :, :]

    y_enhanced = K.enhance.equalize_clahe(y_channel, clip_limit=clip_limit, grid_size=grid_size)

    img_ycbcr_enhanced = torch.cat([y_enhanced, cbcr_channels], dim=1)
    tensor_out = K.color.ycbcr_to_rgb(img_ycbcr_enhanced)

    tensor_out = tensor_out.cpu()
    out_numpy = K.image.tensor_to_image(tensor_out.squeeze(0))

    clahe_float = out_numpy

    return clahe_float
    

def fuse_images(fclahe_hdr_float: np.ndarray, original_hdr_float: np.ndarray, dark_mask: np.ndarray) -> np.ndarray:
    """Fuse the "Full-CLAHE HDR", "Original HDR", and "Dark Mask" to get the final LDR Image
    Args:
        full_clahe_hdr_img: np.ndarray, the full-CLAHE HDR Image
        original_hdr_img: np.ndarray, the original HDR Image
        dark_mask: np.ndarray, the dark mask Boolean Map
    Returns:
        fused_ldr_img: np.ndarray, the final LDR Image
    """
    dark_mask = dark_mask.astype(np.float32)
    sigma = 7.0
    weight_map = cv2.GaussianBlur(dark_mask, (0, 0), sigmaX=sigma)
    weight_map = weight_map[:, :, np.newaxis]

    enhanced_region = fclahe_hdr_float * weight_map   # float32[0, 1]
    original_region = original_hdr_float * (1.0 - weight_map)  # float32[0, 1]
    
    fused_result = enhanced_region + original_region # float32[0, 1]
    
    return fused_result


def main():
    img_folder_path = "./input-images"
    output_folder_path = "./output-images-ours"

    os.makedirs(output_folder_path, exist_ok=True)

    img_paths = img_file_path(img_folder_path)  # get all HDR images file paths in the folder

    print(f"Processing {len(img_paths)} images")
    for img_path in tqdm(img_paths):
        hdr_img = img_loader(img_path)

        # 1A. Compute in float32[0, 1] format. Convert HDR Image to LDR Image with Linear Tone Mapping
        normalized_float = to_float32(hdr_img) # uint16[0, 65535] -> float32[0, 1]
        ldr_img = np.clip(np.nan_to_num(normalized_float) * 255.0, 0, 255).astype(np.uint8) # float32[0, 1] -> uint8[0, 255]

        # 2A. YOLO Model use the LDR Image to segment the dark regions
        dark_mask = get_dark_mask(ldr_img) # uint8[0, 1]

        # 1B. We apply CLAHE to entire HDR Image to enhance
        clahe_normalized_float = apply_clahe(normalized_float) # float32[0, 1] -> float32[0, 1]

        # 1C. We fuse the "Full-CLAHE HDR", "Original HDR", and "Dark Mask" to get the final LDR Image
        fused_hdr_float = fuse_images(clahe_normalized_float, normalized_float, dark_mask)  # float32[0, 1]
        fused_ldr_float = reinhard_tm(fused_hdr_float)

        fused_ldr_img = np.clip(np.nan_to_num(fused_ldr_float) * 255.0, 0, 255).astype(np.uint8)    # float32[0, 1] -> uint8[0, 255]

        file_name = os.path.basename(img_path)
        output_path = os.path.join(output_folder_path, file_name)

        cv2.imwrite(output_path, fused_ldr_img)
        
    print(f"Processed {len(img_paths)} images and saved to {output_folder_path}")

if __name__ == "__main__":
    main()
