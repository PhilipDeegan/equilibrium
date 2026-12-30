import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from profile import C_LAT

ref = np.pi**2 * C_LAT / 720
pat = sys.argv[1]
runs = []
for f in sorted(Path(".").glob(pat)):
    runs.append(
        {
            int(m.group(1)): float(m.group(2))
            for m in re.finditer(
                r"gap +(\d+): zero-point sum per unit area ([\d.]+)", f.read_text()
            )
        }
    )
ds = sorted(set.intersection(*[set(r) for r in runs]))
print(f"{pat}: {len(runs)} twists")
for d in ds:
    if d - 1 in ds and d + 1 in ds:
        each = [(r[d + 1] - 2 * r[d] + r[d - 1]) * d**5 / 12 / ref for r in runs]
        avg = (
            np.mean([r[d + 1] for r in runs])
            - 2 * np.mean([r[d] for r in runs])
            + np.mean([r[d - 1] for r in runs])
        )
        print(
            f"  gap {d:3d}: twist-averaged {avg * d**5 / 12 / ref:+.4f}   single twists {np.round(each, 3)}  (sd of mean {np.std(each) / np.sqrt(len(each)):.4f})"
        )
