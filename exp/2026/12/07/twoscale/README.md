# Two-scale operators and drift test (ratio 3)

Fine lattice = coarse x 3 (nests exactly: coarse even 2I -> fine 6I, odd 2I+1 -> 6I+3). Each coarse site owns the
3x3x3 block of SAME-parity fine sites; every fine bond joins an even block to an odd block, and those blocks are
coarse hex neighbours, so the fine bonds partition into the coarse bonds, 27 each.

- `ops.py` restriction R: coarse bond = sum of its 27 fine bond fluxes; S = sum over children. Gauss commutes
  exactly (G_c^T R = S G_f^T, 1e-14): restriction never creates or loses charge.
- `restrict_check.py`: R of a fine photon mode lands on the coarse photon branch (flat leak <= 2e-4) down to
  lambda 2.3 coarse cells; scale -> 9 (= 3^2 face area) with a (cell/lambda)^2 offset. Fails only at lambda 2.
- `ops.prolongation` (global sparse KKT): correct (round trip 8e-11, charge 2e-10) but LU took 23 min at 24^3:
  unusable. `bops.py` does the same per Bloch k on one twisted coarse cell (216 fine unknowns; exact for periodic
  boxes, any state = sum over k): fine E minimising |C E|^2 + |G^T E|^2 with R E = E_c and no fine charge.
  (AMR will need a local version later.)
- `prolong_k_check.py`: round trip 1e-15, charge 1e-15 for every case. Coarse photon -> fine photon at the same k:
  1 - 1e-7 (lambda 16), 1 - 7e-6 (8), 1 - 5e-4 (4), 0.991 (2.5); leak ~ lambda^-6, all into fine aliases.
  Coarse gapped band (omega^2 23.8 at lambda 16 down to 15.7 at 2.5: NOT flat, disperses at short lambda) -> fine:
  0 photon, ~0.3 % fine gapped band, 99.7 % short-wavelength aliases at fine omega^2 ~55 coarse units (vs 23):
  no smooth fine counterpart, and R of any smooth fine field never lands on it. First sign it is a coarse-cell
  artefact; the time-domain test (does it survive, dephase?) is the next step.

## Drift (control: photon) — `drift.py`, `drift.log`

Coarse 16^3 vs fine 48^3, same physical dt and step count, fine IC = prolongation of the coarse E and dE/dt (B from
dE/dt in range(C)). |R E_f - E_c| / |E_c| over 20 periods:

| lambda (coarse cells) | dw/w (fine - coarse) | after 1 period | after 20 | phase-drift prediction 2 sin(dw t/2) |
|---|---|---|---|---|
| 16 | 1.43e-3 | 9.0e-3 | 0.178 | matches to <1 % |
| 8 | 5.74e-3 | 3.6e-2 | 0.694 | <1.5 % |
| 5.33 | 1.30e-2 | 8.0e-2 | 1.43 | ~1 % |

The whole divergence is a phase lag: the coarse photon is the fine photon running slightly slow, same shape, no
leakage into other branches. dw/w scales exactly (cell/lambda)^2 (x4.0 for lambda / 2, x2.27 for / 1.5). Coarse L0
is wrong by a correction that shrinks on refinement as required; at fixed tolerance the coarse model is good for
~ (lambda/cell)^2 periods.

## Gapped band in time — `gapped.py`, `gapped.log`

Coarse 12^3 / fine 36^3. Packet = Gaussian seed (width 1.5 coarse cells) projected on the 4 gapped branches (coarse
omega 3.5-4.9), B = 0; fine IC = its prolongation (round trip 3e-15).
- Mismatch |R E_f - E_c| / |E_c| is O(1) within 0.2 of a coarse period (4.7 at t 0.25) and stays 1-2: the fine image
  does not follow the coarse packet at all (photon control: 0.009 after a full period at lambda 16).
- Localisation (energy within 3 coarse cells): coarse 0.96 -> 0.74-0.96 over 15 periods (stays put: nearly flat
  band); fine 0.94 -> 0.69 (t 2) -> 0.36 (t 4) -> 0.14-0.3, spreads (partial periodic-box revivals).
Verdict: the coarse gapped packet persists only on the coarse lattice. The same state described one level finer
disperses and dephases at once (its content is fine-cell-scale waves at ~2.4x omega^2). A coarse-cell artefact, not
a particle candidate at this level (cf. faces-as-anchors: structure that does not converge under refinement).

CAVEAT (12-09): bops.prolong_k picks the smoothest charge-free fine field; its accuracy was checked only on photon
modes. The gapped-band verdict (fine image dephases at once) partly rests on that choice; another prolongation could
place the gapped content into different fine modes.
