"""Probe GitHub mirrors for the USAID SCMS delivery-history shipment CSV."""
import urllib.request

CANDIDATES = [
    ("scms_jrcinco", "https://raw.githubusercontent.com/jrcinco/supply-chain-shipment-price-data/master/SCMS_Delivery_History_Dataset.csv"),
    ("scms_yasir", "https://raw.githubusercontent.com/YasirAwan4831/week-3-python-powerbi-supply-chain-analytics/main/SCMS_Delivery_History_Dataset.csv"),
    ("scms_mustikha", "https://raw.githubusercontent.com/NMustikha/SCTP-Capstone-1-Shipment-Dashboard/main/SCMS_Delivery_History_Dataset.csv"),
    ("scms_shashank", "https://raw.githubusercontent.com/shashank-sundi/HEALTH-COMMODITY-SHIPMENT-PRICE-PREDICTION/gh-pages/SCMS_Delivery_History_Dataset.csv"),
]

for name, url in CANDIDATES:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (harness-real-data-validation)"})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            clen = resp.headers.get("Content-Length")
            head = resp.read(200)
            print(f"{name}: OK len={clen} head={head[:120]!r}")
    except Exception as e:  # noqa: BLE001
        print(f"{name}: FAIL {type(e).__name__}: {e}")
