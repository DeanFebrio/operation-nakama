"""Operation Nakama: Haar Cascade detection and LBPH recognition."""

import argparse
import json
from pathlib import Path
import tempfile

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
FACE_SIZE = (200, 200)


def split_files(files):
    """Split each person's sorted files before face detection."""
    files = sorted(files)
    split = int(len(files) * 0.8)
    return files[:split], files[split:]


def recognizer():
    if not hasattr(cv2, "face"):
        raise ValueError("OpenCV contrib diperlukan. Periksa requirements dan instalasi OpenCV.")
    return cv2.face.LBPHFaceRecognizer_create()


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


def collect_faces(files, label, cascade):
    faces, labels = [], []
    for path in files:
        try:
            result = extract_face(read_image(path), cascade)
        except (ValueError, OSError, cv2.error) as error:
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
    train_faces, train_labels, test_faces, test_labels = [], [], [], []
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
        train_faces.extend(faces)
        train_labels.extend(labels)
        test_faces.extend(evaluated_faces)
        test_labels.extend(evaluated_labels)
        total_train += len(training)
        total_test += len(testing)

    model = recognizer()
    model.train(train_faces, np.asarray(train_labels, dtype=np.int32))
    correct = sum(int(model.predict(face)[0]) == label for face, label in zip(test_faces, test_labels))
    accuracy = correct / len(test_faces) * 100
    print(f"Average Accuracy : {accuracy:.2f}%")
    print(f"Prediksi benar: {correct}/{len(test_faces)} wajah uji.")
    print(f"Gambar dilewati: train {total_train - len(train_faces)}, test {total_test - len(test_faces)}.")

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


def predict(image_path, output, no_gui=False, loaded=None):
    model, names = loaded if loaded is not None else load_model(output)
    image = read_image(image_path)
    result = extract_face(image, detector())
    if result is None:
        raise ValueError("Wajah tidak terdeteksi pada gambar input.")
    face, (x, y, width, height) = result
    label, distance = model.predict(face)
    if not np.isfinite(distance) or distance < 0:
        raise ValueError("Jarak prediksi LBPH tidak valid.")
    name = names.get(str(label))
    if name is None:
        raise ValueError("Label hasil prediksi tidak tersedia.")
    # Display-only similarity score, not calibrated probability or evaluation accuracy.
    score = 100.0 / (1.0 + distance / 100.0)
    cv2.rectangle(image, (x, y), (x + width, y + height), (0, 255, 0), 2)
    cv2.putText(image, f"{name} {score:.2f}% (score)", (x, max(20, y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    success, encoded = cv2.imencode(".jpg", image)
    if not success:
        raise ValueError("Gambar hasil gagal dikodekan.")
    encoded.tofile(output / "prediction.jpg")
    print(f"Prediksi: {name}; LBPH distance: {distance:.4f}; skor tampilan: {score:.2f}%")
    print(f"Hasil: {output / 'prediction.jpg'}")
    if not no_gui:
        try:
            cv2.imshow("Predict Result", image)
            cv2.waitKey(0)
        finally:
            close_windows()


def close_windows():
    try:
        cv2.destroyAllWindows()
    except cv2.error:
        pass  # Headless OpenCV has no window backend to close.


def menu(dataset, output, no_gui):
    try:
        while True:
            print("\n1. Train and test model\n2. Predict\n3. Exit")
            choice = input("Input your choice >> ").strip()
            try:
                if choice == "1":
                    train(dataset, output)
                elif choice == "2":
                    loaded = load_model(output)
                    path = Path(input("Input path for image to predict (absolute path) >> ").strip().strip('"'))
                    if not path.is_absolute():
                        raise ValueError("Masukkan absolute path gambar.")
                    predict(path, output, no_gui, loaded)
                elif choice == "3":
                    break
                else:
                    print("Pilihan tidak valid. Masukkan 1, 2, atau 3.")
            except (ValueError, OSError, cv2.error) as error:
                print(f"Error: {error}")
    except (EOFError, KeyboardInterrupt):
        print()
    finally:
        close_windows()
        print("Nakama-tachi, sayonara.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", choices=("train", "predict"))
    parser.add_argument("--dataset", type=Path, default=ROOT / "dataset")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    parser.add_argument("--image", type=Path)
    parser.add_argument("--no-gui", action="store_true", help="Save prediction without desktop window")
    args = parser.parse_args()
    if args.command == "predict" and args.image is None:
        parser.error("predict memerlukan --image")
    try:
        if args.command == "train":
            train(args.dataset, args.output)
        elif args.command == "predict":
            predict(args.image, args.output, args.no_gui)
        else:
            menu(args.dataset, args.output, args.no_gui)
    except (ValueError, OSError, cv2.error) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
