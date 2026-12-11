"""Optional checks: python check.py. Uses synthetic images, not the dataset."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from faces import FACE_SIZE
from model import load_model, recognizer, split_files


def main():
    files = [Path(f"{index:02}.jpg") for index in reversed(range(10))]
    training, testing = split_files(files)
    assert len(training) == 8 and len(testing) == 2
    assert not set(training) & set(testing)
    assert training + testing == sorted(files)
    assert split_files([Path("single.jpg")])[0] == []

    rng = np.random.default_rng(42)
    images = [rng.integers(0, 256, FACE_SIZE, dtype=np.uint8) for _ in range(2)]
    model = recognizer()
    model.train(images, np.array([0, 1], dtype=np.int32))
    with TemporaryDirectory() as temporary:
        output = Path(temporary)
        directory = output / "model-check"
        directory.mkdir()
        model.write(str(directory / "model.yml"))
        (directory / "labels.json").write_text(json.dumps({"0": "Luffy", "1": "Zoro"}), encoding="utf-8")
        (output / "current.txt").write_text(directory.name, encoding="utf-8")
        loaded, names = load_model(output)
        assert names == {"0": "Luffy", "1": "Zoro"}
        for label, image in enumerate(images):
            predicted, distance = loaded.predict(image)
            assert predicted == label and abs(distance) < 1e-8
        (directory / "labels.json").write_text('{"0": "Luffy"}', encoding="utf-8")
        try:
            load_model(output)
        except ValueError:
            pass
        else:
            raise AssertionError("Mismatched labels must be rejected")
    print("OK: split, model round-trip, and label validation.")


if __name__ == "__main__":
    main()
