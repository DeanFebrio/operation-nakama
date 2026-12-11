"""Operation Nakama: Haar Cascade detection and LBPH recognition."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from faces import detector, extract_face, read_image
from model import load_model, train


ROOT = Path(__file__).resolve().parent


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
    cv2.putText(image, f"{name} {score:.2f}%", (x, max(20, y - 10)),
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
