"""URL reachability probe for supply-chain real-data validation (HEAD/Range, no full download)."""
import sys
import urllib.request

CANDIDATES = [
    # C-MAPSS train_FD001.txt (100 units, run-to-failure, 26 cols, space-separated, no header)
    ("cmapss_nasa_gov_zip", "https://data.nasa.gov/docs/legacy/CMAPSSData.zip"),
    ("cmapss_zenodo_zip", "https://zenodo.org/records/15346912/files/CMAPSSData.zip"),
    ("cmapss_gh_ericlrf", "https://raw.githubusercontent.com/ericlrf/rul/main/CMAPSSData/train_FD001.txt"),
    # DataCo Smart Supply Chain (180k rows)
    ("dataco_patel", "https://raw.githubusercontent.com/ashishpatel26/DataCo-SMART-SUPPLY-CHAIN-FOR-BIG-DATA-ANALYSIS/main/DataCoSupplyChainDataset.csv"),
    # Olist orders (Brazilian e-commerce marketplace, ~99k orders) — official olist org repo
    ("olist_orders_official", "https://raw.githubusercontent.com/olist/work-at-olist-data/master/datasets/olist_orders_dataset.csv"),
    ("olist_items_official", "https://raw.githubusercontent.com/olist/work-at-olist-data/master/datasets/olist_order_items_dataset.csv"),
]


def probe(name: str, url: str) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (harness-real-data-validation)"})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            clen = resp.headers.get("Content-Length")
            head = resp.read(400)
            print(f"{name}: OK status={resp.status} len={clen} head={head[:80]!r}")
    except Exception as e:  # noqa: BLE001
        print(f"{name}: FAIL {type(e).__name__}: {e}")


if __name__ == "__main__":
    which = sys.argv[1:] or [n for n, _ in CANDIDATES]
    for name, url in CANDIDATES:
        if name in which:
            probe(name, url)
