"""Share of JSONSchemaBench schemas the engine compiles, and why the rest are refused."""
import collections
import re
import sys
import time

import vernier
from bench.common import bench_files, load_vocab, save

vocab = load_vocab()
rows = []
part, parts = (int(x) for x in sys.argv[1].split("/")) if len(sys.argv) > 1 else (0, 1)
for f, d in bench_files():
    for name, text in list(zip(d.unique_id, d.json_schema))[part::parts]:
        t = time.perf_counter()
        why = None
        try:
            vernier.compile(text, vocab, limit=50_000)
        except (vernier.Unsupported, vernier.TooLarge) as e:
            why = str(e)
        except Exception as e:
            why = f"CRASH {type(e).__name__}: {e}"
        rows.append({"set": f, "id": name, "why": why, "ms": 1000 * (time.perf_counter() - t)})
save(f"coverage_{part}.json", rows)
why = collections.Counter(re.sub(r":.*", "", r["why"]) if not r["why"].startswith("CRASH") else r["why"][:90]
                          for r in rows if r["why"])
print(len(rows), "schemas,", sum(r["why"] is None for r in rows), "supported")
for k, n in why.most_common(30):
    print(n, k)
