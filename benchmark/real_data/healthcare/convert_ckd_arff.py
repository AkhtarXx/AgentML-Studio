"""One-off: convert UCI 336 chronic_kidney_disease.arff to CSV (stdlib only).

The UCI 336 zip wraps a RAR (Chronic_Kidney_Disease.rar) that contains only
.arff files, so the shared runner's zip/csv loader cannot ingest it directly.
The rar was extracted once with Windows bsdtar; this converts the standard
400-row arff to a headered CSV preserving every value verbatim (including '?').
"""
import csv
import io

SRC = r"benchmark/real_data/healthcare/data/ckd_inner/Chronic_Kidney_Disease/chronic_kidney_disease.arff"
DST = r"benchmark/real_data/healthcare/data/chronic_kidney_disease.csv"


def main():
    names, data, in_data = [], [], False
    with open(SRC, encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            low = s.lower()
            if low.startswith("@attribute"):
                names.append(s.split()[1].strip("'\""))
            elif low.startswith("@data"):
                in_data = True
            elif in_data and not s.startswith("%"):
                data.append(s)
    with open(DST, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(names)
        for row in data:
            w.writerow(next(csv.reader(io.StringIO(row))))
    print("header:", names)
    print("data rows:", len(data))
    print("widths:", sorted({len(next(csv.reader(io.StringIO(r)))) for r in data}))


if __name__ == "__main__":
    main()
