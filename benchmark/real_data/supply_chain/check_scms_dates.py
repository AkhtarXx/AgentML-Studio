from pathlib import Path
import sys
import datetime as dt

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from benchmark.real_data.runner import load_rows

rows, total, _ = load_rows(
    str(Path(__file__).resolve().parent / "data" / "SCMS_Delivery_History_Dataset.csv")
)


def parse(v):
    if not v:
        return None
    s = str(v).strip()
    for fmt in ("%d-%b-%y", "%Y-%m-%d", "%m/%d/%y"):
        try:
            return dt.datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    return None


inv = 0
parsed_pairs = 0
bad_po = 0
ex = []
for r in rows:
    po = parse(r.get("PO Sent to Vendor Date"))
    dl = parse(r.get("Delivered to Client Date"))
    po_raw = str(r.get("PO Sent to Vendor Date") or "").strip()
    if po is None and po_raw and po_raw not in ("Date Not Captured", "N/A - From RDC"):
        bad_po += 1
    if po and dl:
        parsed_pairs += 1
        if dl < po:
            inv += 1
            if len(ex) < 3:
                ex.append((po_raw, r.get("Delivered to Client Date")))
print("rows:", total, "| po+dl parsed pairs:", parsed_pairs, "| delivered<po_sent inversions:", inv)
print("unparseable non-'Date Not Captured' PO dates:", bad_po)
print("examples:", ex)
sch = [parse(r.get("Scheduled Delivery Date")) for r in rows]
print("scheduled parsed:", sum(1 for x in sch if x), "of", total)
