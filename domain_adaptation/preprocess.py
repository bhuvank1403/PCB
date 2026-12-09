"""Geometry-preserving image variants and native-resolution tiles."""
import cv2


VARIANTS = {
    "C1": "original", "C2": "gray", "C3": "clahe",
    "C4": "otsu", "C4_inv": "otsu_inv",
    "C5": "adaptive", "C5_inv": "adaptive_inv",
    "C6": "lab", "C6_inv": "lab_inv",
    "C7_candidate": "clahe_otsu", "C7_inverse": "clahe_otsu_inv",
    "C8": "original",
}


def preprocess(image, variant):
    method = VARIANTS[variant].removesuffix("_inv")
    if method == "original":
        return image
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if method.startswith("clahe"):
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    if method in {"otsu", "clahe_otsu", "lab"}:
        # LAB a* separates red copper and green substrate when chroma is informative.
        channel = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)[:, :, 1] if method == "lab" else gray
        gray = cv2.threshold(channel, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
    elif method == "adaptive":
        gray = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY, 31, 5)
    if VARIANTS[variant].endswith("_inv"):
        gray = cv2.bitwise_not(gray)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def tile_origins(length, size=800, stride=600):
    last = max(0, length - size)
    return sorted(set(range(0, last + 1, stride)) | {last})
