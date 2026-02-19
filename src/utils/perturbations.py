
from __future__ import annotations
from typing import Callable, Dict
import numpy as np
import cv2

def illumination_shift(img: np.ndarray, delta: float = 25.0) -> np.ndarray:
    x = img.astype(np.float32) + delta
    return np.clip(x, 0, 255).astype(np.uint8)

def contrast_variation(img: np.ndarray, alpha: float = 1.2) -> np.ndarray:
    x = img.astype(np.float32) * alpha
    return np.clip(x, 0, 255).astype(np.uint8)

def color_balance_shift(img: np.ndarray, gains=(1.1, 1.0, 0.9)) -> np.ndarray:
    b,g,r = cv2.split(img)
    b = np.clip(b.astype(np.float32)*gains[0],0,255).astype(np.uint8)
    g = np.clip(g.astype(np.float32)*gains[1],0,255).astype(np.uint8)
    r = np.clip(r.astype(np.float32)*gains[2],0,255).astype(np.uint8)
    return cv2.merge([b,g,r])

def gaussian_noise(img: np.ndarray, sigma: float = 10.0) -> np.ndarray:
    noise = np.random.normal(0, sigma, img.shape).astype(np.float32)
    x = img.astype(np.float32) + noise
    return np.clip(x, 0, 255).astype(np.uint8)

def gaussian_blur(img: np.ndarray, k: int = 7) -> np.ndarray:
    k = k if k % 2 == 1 else k+1
    return cv2.GaussianBlur(img, (k,k), 0)

def jpeg_compression(img: np.ndarray, quality: int = 40) -> np.ndarray:
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
    ok, enc = cv2.imencode(".jpg", img, encode_param)
    if not ok:
        return img
    dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return dec

def resolution_degradation(img: np.ndarray, scale: float = 0.5) -> np.ndarray:
    h,w = img.shape[:2]
    nh, nw = max(1,int(h*scale)), max(1,int(w*scale))
    small = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    up = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    return up

PERTURBATIONS: Dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "illumination_shift": lambda x: illumination_shift(x, 25.0),
    "contrast_variation": lambda x: contrast_variation(x, 1.2),
    "color_balance_shift": lambda x: color_balance_shift(x, (1.1,1.0,0.9)),
    "gaussian_noise": lambda x: gaussian_noise(x, 10.0),
    "gaussian_blur": lambda x: gaussian_blur(x, 7),
    "jpeg_compression": lambda x: jpeg_compression(x, 40),
    "resolution_degradation": lambda x: resolution_degradation(x, 0.5),
}
