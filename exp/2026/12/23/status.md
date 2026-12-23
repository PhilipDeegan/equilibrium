# 2026-12-23

## Setup (this machine, GCC 14.2)
- mod, mod_lattice: `mkn build -dKOqp mod,mod_lattice -x mpi -g 0 -W 9 -t 4 -a "-Wno-error=strict-aliasing -Wno-interference-size"`
  (nanobind's trampoline.cpp and mkn.avx's lazy.hpp warn under -Werror). `mkn clean build ... -q` spun 15 min, no output.
- `/mkn/r/mkn/avx/master` (mkn cache) was 14 behind (no `Options::ALIGN`): fast-forwarded.
- damn `latest` from 636e217 "async clusters (#155)": `damn::mpi::copy` takes `std::vector<amr::ResourcePair>`, eq's
  kelvin/level.hpp passes names -> clusters.cpp fails. `tpp/damn` pinned detached at b7a013c. eq must follow (thread B).
- adaptive_lattice.hpp: `__int128` -> `i128` (`__extension__ typedef`), -pedantic error under GCC.

## Banked pair creation (set_pair bq; bank.py, runs/scan_r4_Mq*.log)
Graded onset in place of the invariant clip's threshold. Each site banks, exactly in integers,
Mq x 4 (wF F^2 + wG G^2) = Mq (wF (P^2 - 8 B^2)^2 + 32 wG (P.B)^2) per step; every Q4 = bq x 4 ceil^4 banked takes
e0 / Mq (one pair quantum) out of the site's link energy (p scaled by s, s^2 = 1 - k e0 / Mq / (m2 / 2)); the release
goes through the existing creation / rest / current path. In banked creation every release makes >= 1 pair quantum
(as Mq 1 already did). bq 0 bit-exact vs sitevec.py (cpppair.py). Mean draw independent of Mq, granularity 1 / Mq.
Setup: r 4, 4:7, bq 1, ceil fixed = free y:y meeting peak at ampf 10, amplitude scanned (Qd ~ ampf as pol.py).
Interaction lost (far-energy deficit beyond the singles', fraction of free out), Mq 256:
| ampf | y:y | y:z | pairs y:y | pairs y:z |
|---|---|---|---|---|
| 10 | 5.22e-2 | 6.34e-2 | 2.11e7 | 3.39e7 |
| 5 | 4.93e-3 | 7.05e-3 | 1.33e6 | 2.12e6 |
| 2.5 | 7.13e-4 | 1.08e-3 | 1.03e5 | 1.43e5 |
| 1.25 | 1.08e-4 | 1.65e-4 | 5124 | 5632 |
| .625 | 0 | 8.1e-6 | 0 | 72 |
Local slopes d ln / d ln A, Mq 256: pairs 3.99, 3.69, 4.33 (y:y), 4.00, 3.90, 4.66 (y:z) = A^4;
far deficit 5.40, 4.79, 4.73 (y:y), 5.17, 4.70, 4.72 (y:z) ~ A^4.7.
Mq 1: floor at one quantum per site per meeting (y:y nothing at ampf 2.5); Mq 16 moves it x2 in A (16^(1/4)), Mq 256
x4; Mq 16 vs 256 agree at ampf 2.5 (5.7e9 vs 5.3e9): converged above the floor. Singles lose ~0 (peak .13 of the meeting).
Reading: creation follows A^4 (the EH weak-field form) with no threshold beyond the 1 / Mq quantum. The far deficit is
steeper (~A^4.7): part of the drawn energy comes back as light on recombination, and that share depends on amplitude
(pair density). Crossed / parallel > 1 at weak field (pairs 1.4-1.6, deficit 1.4-1.5): the 4:7 input again.
Open: unplaced site-solve energy ("lost") 2-4e-3 of the books at ampf 5-10 for Mq > 1 (1.4e-4 at Mq 1), not from the
m = 0 case (>= 1 rule did not change it); books drift 1.5e-4 at ampf .625 with no creation (low-amplitude rounding,
pre-existing). Next: separate drawn vs re-emitted energy (rest + kinetic vs far deficit); r 8; source of lost at Mq > 1.
