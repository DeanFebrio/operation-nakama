"""Train, evaluate, and load the LBPH model and its character labels."""

import json
from pathlib import Path
import tempfile

import cv2 as cv
import numpy as np

from faces import detector, extract_face, read_image


EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def split_files(files):
    """Split each person's sorted files before face detection."""
    files = sorted(files)
    split = int(len(files) * 0.8)
    return files[:split], files[split:]


def recognizer():
    if not hasattr(cv, "face"):
        raise ValueError("OpenCV contrib diperlukan. Periksa requirements dan instalasi OpenCV.")
    model = cv.face.LBPHFaceRecognizer_create()
    return model


def collect_faces(files, label, cascade):
    faces, labels = [], []
    for path in files:
        try:
            result = extract_face(read_image(path), cascade)
        except (ValueError, OSError, cv.error) as error:
            print(f"Dilewati: {path}: {error}")
            continue
        if result is None:
            print(f"Dilewati: {path}: wajah tidak terdeteksi.")
            continue
        faces.append(result[0])
        labels.append(label)
    return faces, labels


def train(dataset, output):
    dataset, output = Path(dataset), Path(output)
    if not dataset.is_dir():
        raise ValueError(f"Folder dataset tidak ditemukan: {dataset}")
    classes = sorted(path for path in dataset.iterdir() if path.is_dir())
    if not classes:
        raise ValueError("Dataset harus memiliki subfolder untuk setiap karakter.")

    cascade = detector()
    face_list, label_list, test_faces, test_labels = [], [], [], []
    names = {}
    total_train = total_test = 0
    for label, directory in enumerate(classes):
        files = [p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS]
        training, testing = split_files(files)
        if not training or not testing:
            raise ValueError(f"Kelas {directory.name} perlu minimal dua gambar untuk split 80:20.")
        faces, labels = collect_faces(training, label, cascade)
        evaluated_faces, evaluated_labels = collect_faces(testing, label, cascade)
        print(f"{directory.name}: train {len(faces)}/{len(training)}, test {len(evaluated_faces)}/{len(testing)}")
        if not faces or not evaluated_faces:
            raise ValueError(f"Kelas {directory.name} perlu wajah valid pada train dan test. Perbaiki dataset.")
        names[str(label)] = directory.name
        face_list.extend(faces)
        label_list.extend(labels)
        test_faces.extend(evaluated_faces)
        test_labels.extend(evaluated_labels)
        total_train += len(training)
        total_test += len(testing)

    model = recognizer()
    label_list = np.asarray(label_list, dtype=np.int32)
    model.train(face_list, np.array(label_list))
    correct = sum(int(model.predict(face)[0]) == label for face, label in zip(test_faces, test_labels))
    accuracy = correct / len(test_faces) * 100
    print(f"Average Accuracy : {accuracy:.2f}%")
    print(f"Prediksi benar: {correct}/{len(test_faces)} wajah uji.")
    print(f"Gambar dilewati: train {total_train - len(face_list)}, test {total_test - len(test_faces)}.")

    output.mkdir(parents=True, exist_ok=True)
    # Save a complete generation first; publish its pointer only after both files exist.
    # ponytail: old generations stay for recovery; add cleanup if storage becomes limited.
    generation = Path(tempfile.mkdtemp(prefix="model-", dir=output))
    model.write(str(generation / "model.yml"))
    (generation / "labels.json").write_text(json.dumps(names, ensure_ascii=False, indent=2), encoding="utf-8")
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output, delete=False) as handle:
        pointer = Path(handle.name)
        handle.write(generation.name)
    try:
        pointer.replace(output / "current.txt")
    finally:
        pointer.unlink(missing_ok=True)
    print(f"Model disimpan: {generation}")


def load_model(output):
    output = Path(output)
    pointer = output / "current.txt"
    if not pointer.is_file():
        raise ValueError("Model belum ditemukan. Jalankan Train and test model dahulu.")
    name = pointer.read_text(encoding="utf-8").strip()
    if not name.startswith("model-") or "/" in name or "\\" in name or ":" in name:
        raise ValueError("Penunjuk model tidak valid. Latih ulang model.")
    directory = output / name
    if not (directory / "model.yml").is_file() or not (directory / "labels.json").is_file():
        raise ValueError("File model atau label hilang. Latih ulang model.")
    names = json.loads((directory / "labels.json").read_text(encoding="utf-8"))
    if not isinstance(names, dict) or not names or any(
        not key.isdigit() or not isinstance(value, str) or not value.strip()
        for key, value in names.items()
    ):
        raise ValueError("Format labels.json tidak valid.")
    model = recognizer()
    model.read(str(directory / "model.yml"))
    if set(map(int, names)) != set(map(int, model.getLabels().ravel())):
        raise ValueError("Label tidak cocok dengan model. Latih ulang model.")
    return model, names
