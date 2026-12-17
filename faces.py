from pathlib import Path

import cv2 as cv
import numpy as np


FACE_SIZE = (200, 200)


def detector():
    face_cascade = cv.CascadeClassifier(cv.data.haarcascades + 'haarcascade_frontalface_default.xml')
    if face_cascade.empty():
        raise ValueError("Haar Cascade gagal dimuat.")
    return face_cascade


def read_image(path):
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"File gambar tidak ditemukan: {path}")
    # imdecode also supports Windows paths containing non-ASCII characters.
    data = np.fromfile(path, dtype=np.uint8)
    image = cv.imdecode(data, cv.IMREAD_COLOR) if data.size else None
    if image is None:
        raise ValueError(f"Gambar kosong atau tidak dapat dibaca: {path}")
    return image


def extract_face(img, face_cascade):
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.2, 5)
    if len(faces) == 0:
        return None
    x, y, width, height = map(int, max(faces, key=lambda box: int(box[2]) * int(box[3])))
    face = cv.resize(gray[y:y + height, x:x + width], FACE_SIZE)
    return face, (x, y, width, height)
