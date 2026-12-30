import sys
import time

import numpy as np

HEX_E = [(a, b, c) for a in (0, -1) for b in (0, -1) for c in (0, -1)]
HEX_O = [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)]


def r(a, o):
    return np.roll(a, shift=(-o[0], -o[1], -o[2]), axis=(0, 1, 2))


def order2(n):
    if n % 2 == 0:
        return None
    k, x = 1, 2 % n
    while x != 1:
        x = (x * 2) % n
        k += 1
    return k


def factor(n):
    f, p = [], 2
    while p * p <= n:
        while n % p == 0:
            f.append(p)
            n //= p
        p += 1
    if n > 1:
        f.append(n)
    return f


cap = int(sys.argv[1]) if len(sys.argv) > 1 else 200000
print(
    f"linear reversible Kelvin rule: s_next = XOR of the 8 hex neighbours XOR s_prev, both sublattices; seed = one even cell; period = ticks to return (cap {cap})"
)
for n in range(2, 33):
    t0 = time.time()
    a = [np.zeros((n,) * 3, bool), np.zeros((n,) * 3, bool)]
    a[0][0, 0, 0] = True
    p = [np.zeros((n,) * 3, bool), np.zeros((n,) * 3, bool)]
    s0 = [a[0].copy(), a[1].copy()]
    T = None
    for t in range(1, cap + 1):
        h0 = np.zeros((n,) * 3, bool)
        for o in HEX_E:
            h0 ^= r(a[1], o)
        h1 = np.zeros((n,) * 3, bool)
        for o in HEX_O:
            h1 ^= r(a[0], o)
        a, p = [h0 ^ p[0], h1 ^ p[1]], a
        if (
            not p[0].any()
            and not p[1].any()
            and (a[0] == s0[0]).all()
            and (a[1] == s0[1]).all()
        ):
            T = t
            break
        if (
            (a[0] == s0[0]).all()
            and (a[1] == s0[1]).all()
            and (p[0] == 0).all()
            and (p[1] == 0).all()
        ):
            T = t
            break
    o2 = order2(n)
    print(
        f"  n {n:2d} = {'x'.join(map(str, factor(n))):10s} | period {T if T else f'> {cap}':>8} | factors of period {'x'.join(map(str, factor(T))) if T else '-':20s} | ord_n(2) {o2 if o2 else '-'} | {time.time() - t0:.1f}s",
        flush=True,
    )
