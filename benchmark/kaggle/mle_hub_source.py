"""Read selected files from the pinned MLE-bench Lite ZIP hosted as HTTP parts."""

import argparse
import bisect
import hashlib
import io
import itertools
import shutil
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import fsspec


SOURCE_PIN = "9bd0d2d69793f68a57e7b148fd007898a0987abf"
BASE = f"https://huggingface.co/datasets/TIGER-Lab/mle-bench/resolve/{SOURCE_PIN}"
SELECTED_SOURCE_PIN = "7d80e886b77edcf64ebdf0ef6e117ec1f8665103"
SELECTED_URL = f"https://huggingface.co/datasets/xkcc/mle-bench-select/resolve/{SELECTED_SOURCE_PIN}/data.zip"
NAMES = tuple(f"data_part_a{suffix}" for suffix in "abcdef")
SIZES = (21_474_836_480,) * 5 + (4_858_287_276,)


class ArchiveParts(io.RawIOBase):
    def __init__(self):
        self.offsets = tuple(itertools.accumulate(SIZES, initial=0))
        self.position = 0
        self.part = None
        self.handle = None

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.offsets[-1]}[whence]
        position = base + offset
        if position < 0:
            raise ValueError("Cannot seek before the archive")
        self.position = position
        return position

    def read(self, size=-1):
        remaining = max(0, self.offsets[-1] - self.position)
        size = remaining if size < 0 else min(size, remaining)
        chunks = bytearray()
        while len(chunks) < size:
            part = bisect.bisect_right(self.offsets, self.position) - 1
            if self.part != part:
                if self.handle is not None:
                    self.handle.close()
                self.handle = fsspec.open(f"{BASE}/{NAMES[part]}", block_size=2**22).open()
                self.part = part
            count = min(size - len(chunks), self.offsets[part + 1] - self.position)
            self.handle.seek(self.position - self.offsets[part])
            block = self.handle.read(count)
            if len(block) != count:
                raise EOFError(f"Incomplete archive read in {NAMES[part]}")
            chunks.extend(block)
            self.position += count
        return bytes(chunks)

    def close(self):
        if self.handle is not None:
            self.handle.close()
            self.handle = None
        super().close()


def members(archive, task, *, geometry=False, public_zips=False, images=False):
    for info in archive.infolist():
        if info.is_dir():
            continue
        parts = PurePosixPath(info.filename).parts
        if "__MACOSX" in parts or parts[-1].startswith("._"):
            continue
        if len(parts) >= 4 and parts[-4:-2] == (task, "prepared") and parts[-2] in {"private", "public"}:
            ends = (".csv.zip",) if public_zips else (".csv", ".json")
            if parts[-1].endswith(ends) and (not public_zips or parts[-2] == "public"):
                yield info, Path(*parts[-4:])
        if (geometry and len(parts) >= 7 and parts[-7:-3] == ("data", task, "prepared", "public")
                and parts[-3] in {"train", "test"} and parts[-2].isdecimal() and parts[-1] == "geometry.xyz"):
            yield info, Path(*parts[-6:])
        if (images and len(parts) >= 5 and parts[-5:-2] == (task, "prepared", "public")
                and parts[-2] in {"train", "test"} and parts[-1].lower().endswith((".jpg", ".jpeg", ".png"))):
            yield info, Path(*parts[-5:])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--source", choices=("lite", "selected"), default="lite")
    parser.add_argument("--geometry", action="store_true", help="Include public per-row geometry.xyz files")
    parser.add_argument("--public-zips", action="store_true", help="Extract only public CSV ZIP files")
    parser.add_argument("--images", action="store_true", help="Include public train and test images")
    args = parser.parse_args()
    if args.public_zips and (args.geometry or args.images):
        parser.error("--public-zips cannot be combined with media extraction")
    archive_source = ArchiveParts() if args.source == "lite" else fsspec.open(SELECTED_URL, block_size=2**22).open()
    with archive_source as source, ZipFile(source) as archive:
        selected = list(members(archive, args.task, geometry=args.geometry, public_zips=args.public_zips,
                                images=args.images))
        if not selected:
            parser.error(f"No prepared tabular or JSON files found for {args.task!r}")
        for info, destination in selected:
            media = destination.suffix.lower() in {".xyz", ".jpg", ".jpeg", ".png"}
            if media:
                if not args.output:
                    print(info.filename, info.file_size)
            else:
                print(info.filename, info.file_size, flush=True)
            if args.output:
                target = args.output / destination
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(info) as data, target.open("xb") as output:
                    shutil.copyfileobj(data, output, length=2**20)
                if not media:
                    with target.open("rb") as output:
                        print(hashlib.file_digest(output, "md5").hexdigest(), flush=True)
