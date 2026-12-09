"""Download just one competition's public DSBench archive members by HTTP range."""

import argparse
import hashlib
import shutil
from pathlib import Path
from zipfile import ZipFile

import fsspec


DATA_PIN = "1196d6553ec200e1262841efc89cda5954ffe89f"
DATA_URL = f"https://huggingface.co/datasets/liqiang888/DSBench/resolve/{DATA_PIN}/data_modeling/data.zip"


def extract(task, output):
    members = (("data_resplit", "train.csv"), ("data_resplit", "test.csv"), ("answers", "test_answer.csv"))
    output.mkdir(parents=True, exist_ok=True)
    with fsspec.open(DATA_URL, block_size=2**22) as remote, ZipFile(remote) as archive:
        for partition, name in members:
            target = output / name
            with archive.open(f"data/{partition}/{task}/{name}") as source, target.open("xb") as destination:
                shutil.copyfileobj(source, destination, length=2**20)
            with target.open("rb") as stream:
                print(f"{hashlib.file_digest(stream, 'sha256').hexdigest()}  {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["tabular-playground-series-may-2022", "playground-series-s3e17"])
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    extract(args.task, args.output)
