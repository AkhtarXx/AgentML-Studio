"""Probe: verify all candidate source URLs before committing to them.

Downloads each source into benchmark/real_data/banking/data/ and prints
member lists / first lines / row counts. NO harness run here.
"""
import io
import zipfile

from common import DATA_DIR, ensure_imports

runner = ensure_imports()

SOURCES = [
    (
        "german_credit",
        "https://archive.ics.uci.edu/static/public/144/statlog+german+credit+data.zip",
        "german_credit.zip",
    ),
    (
        "bank_marketing",
        "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip",
        "bank_marketing.zip",
    ),
    (
        "taiwan_default_mirror",
        "https://raw.githubusercontent.com/amirshnll/default-of-credit-card-clients-classification/master/dataset.csv",
        "taiwan_default.csv",
    ),
    (
        "gmsc_mirror",
        "https://raw.githubusercontent.com/JLZml/Credit-Scoring-Data-Sets/master/3.%20Kaggle/Give%20Me%20Some%20Credit/cs-training.csv",
        "gmsc_cs_training.csv",
    ),
]


def probe_zip(path):
    zf = zipfile.ZipFile(path)
    infos = sorted(zf.infolist(), key=lambda i: -i.file_size)
    print("    members (by size):")
    for i in infos[:12]:
        print(f"      {i.file_size:>10,}  {i.filename}")


def probe_text(path, nlines=3):
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for i in range(nlines):
            line = f.readline().rstrip("\r\n")
            print(f"    line{i + 1}: {line[:220]}{'...' if len(line) > 220 else ''}")


def main():
    for name, url, fname in SOURCES:
        local = f"{DATA_DIR}/{fname}"
        print(f"[{name}] {url}")
        try:
            runner.download(url, local)
            size = os.path.getsize(local) if (os := __import__("os")) else 0
            print(f"    downloaded OK -> {fname} ({size:,} bytes)")
            if zipfile.is_zipfile(local):
                probe_zip(local)
            else:
                probe_text(local)
        except Exception as exc:  # record honestly, move on
            print(f"    DOWNLOAD FAILED: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
