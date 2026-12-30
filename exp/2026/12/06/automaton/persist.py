import argparse
import itertools

import numpy as np

from flips import HEX, Lattice, State


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--side", type=int, default=2)
    ap.add_argument("--warm", type=int, default=20000)
    ap.add_argument("--window", type=int, default=20000)
    args = ap.parse_args()
    lat = Lattice(args.n, 0)
    d = HEX[6]
    c0 = np.full(3, args.n - args.n % 2)
    block = [
        c0 + 2 * np.array(o)
        for o in itertools.product(range(args.side), repeat=args.side and 3)
    ]
    forced = [
        (int(lat.eidx(p)), int(lat.oidx(p + d)))
        for p in block
        if lat.ref[lat.eidx(p)] != lat.oidx(p + d)
    ]
    for order in ("fifo", "lifo"):
        st = State(lat, order, "gradient")
        mono = []
        for e, o in forced:
            mono += st.force(e, o)
        st.walk(mono, cap=args.warm)
        seen = {}
        period = None
        region = set()
        snap0 = None
        q_state = []
        for step in range(args.window):
            key = (st.pe.tobytes(), tuple(sorted(st.ptr.items())))
            if key in seen:
                period = step - seen[key]
                break
            seen[key] = step
            prev = st.pe.copy()
            left = [("e", int(i)) for i in np.flatnonzero(st.pe < 0)] + [
                ("o", int(i)) for i in np.flatnonzero(st.po < 0)
            ]
            if not left:
                break
            st.walk(left[:1], cap=st.slides + 1)
            region |= set(np.flatnonzero(st.pe != prev).tolist())
        left = int((st.pe < 0).sum())
        pts = lat.ev[sorted(region)] if region else np.zeros((0, 3))
        span = (np.ptp(pts, axis=0) / 2 + 1).tolist() if len(pts) else []
        print(
            f"[{order}] forced {len(forced)}, defects left {left}: state recurs with period {period} single slides; "
            f"cells changing during the cycle {len(region)}, bounding box {span} cells",
            flush=True,
        )


if __name__ == "__main__":
    main()
