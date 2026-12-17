"""Apply a Ledger output-weight patch without MLX or the training data."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import NamedTuple

import numpy as np

from paths import RECORDS

EXPERT_BYTES = 800_000_000
OUTPUT_SHAPE = (128, 5000)


class Layout(NamedTuple):
    experts: int
    calibration_rows: int
    thresholds: int


LAYOUT = {
    b"LEDGER01": Layout(1, 0, 0),
    b"LEDGER03": Layout(15, 0, 14),
    b"LEDGERM1": Layout(1, 5, 0),
    b"LEDGERF1": Layout(1, 6, 0),
    b"LEDGERF3": Layout(15, 6, 9),
}


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def apply_patch(source, patch, directory=Path("edits")):
    if sha256(source) != patch["original_sha256"]:
        raise ValueError(f"Expected original checkpoint {source}")
    directory.mkdir(exist_ok=True)
    target = directory / source.name
    if target.resolve() == source.resolve() or target.is_symlink():
        raise ValueError("Output must be separate from the original")
    expected = patch.get("edited_sha256")
    if target.exists():
        if expected and sha256(target) == expected:
            return target
        raise FileExistsError(target)

    gains = np.asarray(patch["gain"], dtype="<f4")
    bands = np.asarray(patch["bands"], dtype="<f4")
    if gains.shape != (128,) or not ((gains >= 0) & (gains <= 2)).all():
        raise ValueError("Invalid output gains")
    with NamedTemporaryFile(dir=directory, delete=False) as f:
        temp = Path(f.name)
    try:
        shutil.copyfile(source, temp)
        with temp.open("r+b") as f:
            count, rows, cuts = LAYOUT[f.read(8)]
            if bands.shape != ((rows, 128) if rows else (0,)):
                raise ValueError("Incorrect calibration dimensions")
            if not (np.isfinite(bands) & (bands > 0)).all():
                raise ValueError("Invalid interval scale")
            header = temp.stat().st_size - count * EXPERT_BYTES
            f.seek(header - 4 * cuts - bands.nbytes)
            bands.tofile(f)
            for i in range(count):
                offset = header + (i + 1) * EXPERT_BYTES - 4 * 128 * 5000
                f.seek(offset)
                w = np.fromfile(f, "<f4", 128 * 5000).reshape(OUTPUT_SHAPE)
                w *= gains[:, None]
                f.seek(offset)
                w.tofile(f)
        if expected and sha256(temp) != expected:
            raise ValueError("Edited checkpoint hash mismatch")
        target.hardlink_to(temp)
        return target
    finally:
        temp.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    patch = json.loads((RECORDS / "weight-edits.json").read_text())[args.checkpoint.name]
    print(apply_patch(args.checkpoint, patch))
