from pathlib import Path

RECORDS = Path("research/records")
EXAMPLES = Path("examples")
SOURCE = Path("checksums/source.sha256")


def checksum_path(model):
    return Path("checksums") / Path(model).with_suffix(".sha256").name
