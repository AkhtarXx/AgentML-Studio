import json
for name in ("crt1000k", "crt2000k", "crt5000k"):
    with open(f"/content/{name}_run.json") as fh:
        rj = json.load(fh)
    print(f"== {name} top-level keys: {sorted(rj.keys())[:20]}")
    for key in ("scores", "test", "final", "sealed", "evaluation", "metrics", "report"):
        if key in rj:
            v = rj[key]
            print(f"   {key}: {json.dumps(v)[:400]}")
