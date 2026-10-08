import cv2
import numpy as np

# This script implement many kinds of Tone Mapping methods On CPU

def linear_tm(hdr_img: np.ndarray) -> np.ndarray:
    tonemap = cv2.createTonemap(gamma=1.0)
    ldr_img = tonemap.process(hdr_img)
    return ldr_img

def reinhard_tm(hdr_img: np.ndarray) -> np.ndarray:
    tonemap = cv2.createTonemapReinhard(gamma=1.0)
    ldr_img = tonemap.process(hdr_img)
    return ldr_img

def drago_tm(hdr_img: np.ndarray) -> np.ndarray:
    tonemap = cv2.createTonemapDrago(gamma=1.0)
    ldr_img = tonemap.process(hdr_img)
    return ldr_img

def mantiuk_tm(hdr_img: np.ndarray) -> np.ndarray:
    tonemap = cv2.createTonemapMantiuk(gamma=1.0)
    ldr_img = tonemap.process(hdr_img)
    return ldr_img
