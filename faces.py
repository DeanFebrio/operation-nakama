"""Read images and extract faces with Haar Cascade."""

from pathlib import Path

import cv2
import numpy as np


FACE_SIZE = (200, 200)


def detector():
    cascade = cv2.CascadeClassifier(
        str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml")
    )
    if cascade.empty():
        raise ValueError("Haar Cascade gagal dimuat.")
    return cascade


def read_image(path):
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"File gambar tidak ditemukan: {path}")
    # imdecode also supports Windows paths containing non-ASCII characters.
    data = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if image is None:
        raise ValueError(f"Gambar kosong atau tidak dapat dibaca: {path}")
    return image


def extract_face(image, cascade):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    boxes = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    if len(boxes) == 0:
        return None
    x, y, width, height = map(int, max(boxes, key=lambda box: int(box[2]) * int(box[3])))
    face = cv2.resize(gray[y:y + height, x:x + width], FACE_SIZE)
    return face, (x, y, width, height)
