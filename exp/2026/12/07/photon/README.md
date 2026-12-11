# Integer photon on the Kelvin pairing: amplitude and direction (12-07)

Continues 12-06 (`../../06/automaton/README.md`, bloch.py / single_period.py). Files copied from there:
flips.py, leapfrog.py, bloch.py, plaquette.py. `photon.py`, `photon.log`.

Setup: E on hex bonds, B on the 24 plaquettes per even cell, oriented curl C; rounded integer leapfrog
B -= round(C E / q), E += round(C^T B / q), q = 8 (reversible shears, exact integers). One photon-branch Bloch mode
launched at integer amplitude amp; tracked by its complex in-mode amplitude a(t) each step (speed from the phase
slope, keep = |a| at end / start).

## 1. Amplitude sweep ([100], 50 periods)

| amp | lambda 8: omega/k | keep | lambda 16: omega/k | keep |
|---|---|---|---|---|
| exact | 1.2169 | | 1.2228 | |
| 2^20 | 1.2176 | 1.002 | 1.2230 | 1.000 |
| 2^12 | 1.2176 | 1.002 | 1.2230 | 1.000 |
| 2^8 | 1.2176 | 1.009 | 1.2230 | 0.991 |
| 64 | 1.2176 | 0.967 | 1.2230 | 0.943 |
| 16 | 1.2176 | 0.649 | 1.2230 | 0.592 |
| 8 | 1.2183 | 0.473 | 1.2228 | 0.386 |
| 4, 2 | frozen (no change) | | frozen | |

- Speed does not depend on amplitude: the mode's frequency is the same from 2^20 down to 8.
- The mode survives (>= 94 % over 50 periods) down to amp ~64 and fades below; the rounding puts energy into the
  other modes (total quadratic energy 1.0 at 2^20, x6-23 at 256, x1400-5700 at 16): a wave carried on top of
  rounding activity.
- At amp <= q/2 every increment rounds to zero and the field freezes: a coarse photon needs amplitude (averaging
  count) >> q, the number of steps per unit time.
- "Changes per period" is just steps x values here (~1400-3300 per cell per period), not a switch count.

## 2. Directions (amp 2^20, modes 2 pi/n (a,b,c))

| lambda (cells) | direction | omega/k exact | run |
|---|---|---|---|
| 16 | [100] | 1.2228 | 1.2230 |
| 11.3 | [110] | 1.2169 | 1.2173 |
| 9.2 | [111] | 1.2137 | 1.2142 |
| 8 | [100] | 1.2169 | 1.2176 |
| 8.5 | [110] | 1.2108 | 1.2114 |
| 6.9 | [111] | 1.2051 | 1.2061 |
| 4 | [100] | 1.1935 | 1.1962 |

- Runs match the Bloch speeds to <= 0.3 % (leapfrog dt error).
- At lambda ~8, [110] and [111] are ~0.5 % slower than [100]; at 16 the spread is ~1e-3: anisotropy and
  dispersion both fall as (cell/lambda)^2, the coarse correction expected (12-06 ladder, coarse_wave).
- Same speed for every polarization launched (degenerate pair), and keep ~1.000 in every direction.
