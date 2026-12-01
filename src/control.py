import sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

def center_crop_square(img, size=512):
    w, h = img.size
    m = min(w, h)
    left, top = (w - m) // 2, (h - m) // 2
    return img.crop((left, top, left + m, top + m)).resize((size, size), Image.LANCZOS)

def make_canny(img, low=100, high=200, size=512):
    img = center_crop_square(img.convert("RGB"), size)
    edges = cv2.Canny(np.array(img), low, high)
    edges = np.stack([edges] * 3, axis=-1)
    return img, Image.fromarray(edges)

if __name__ == "__main__":
    Path("outputs").mkdir(exist_ok=True)
    for p in sorted(Path("inputs").glob("*")):
        if p.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            continue
        src, canny = make_canny(Image.open(p))
        preview = Image.new("RGB", (1024, 512))
        preview.paste(src, (0, 0))
        preview.paste(canny, (512, 0))
        preview.save(f"outputs/canny_preview_{p.stem}.png")
        print("Saved preview for", p.name)
