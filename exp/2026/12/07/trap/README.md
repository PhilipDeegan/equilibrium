# Self-trapping (regional nonlinearity) — `trap.py`

Rule: H = E^2/2 + B^2/2 - (kappa/4) sum rhobar^2, rhobar = site E^2 smoothed by a Gaussian (sigma R/2);
dB/dt = -C (E (1 - kappa Phi)), dE/dt = C^T B, Phi = K * rhobar. Acts only on E (switching); B stays its
accumulated circulation (no monopoles); Gauss exact; energy conserved (drift ~1e-3, Verlet). s = kappa Phi_peak(0) =
fractional slowdown of c^2 at the packet centre. Standing packets (B = 0), lambda 8, periodic box.

Energy fraction within 2 sigma of the centre (every 5 time units):
- Wide packet sigma 6 (n 64; `trap_R8.log`, `trap_R16.log`): s 0 -> 0.5 at R = lambda and 2 lambda: splits into
  +-x halves and leaves; only the periodic return sharpens (0.43 -> 0.77). No trapping.
- One-wavelength packets sigma 3, 4 (n 48; `trap_compact_*.log`), s up to 0.8 (c down to 45 % at the centre):
  escape delayed by ~1 time step of 5 at most, then gone. No trapping at either R.

Why (standard wave fact, now seen here): a slow region in a medium that carries every frequency (gapless, massless)
has no truly bound modes: any frequency the lump holds can also travel outside, so it leaks. Index contrast gives only
quasi-bound resonances; their lifetime grows exponentially with (n k a) and with angular momentum (whispering-gallery
modes: rotation adds a centrifugal barrier). Wheeler geons are likewise only quasi-stable; boson stars need a massive
(gapped) field. So a persistent localised pattern needs (a) rotation (high angular momentum, exponentially long-lived)
and/or (b) a context whose spectrum has a gap at the pattern's frequency (the background holds it), and/or topology.

## Rotating ring modes — `ring.py`, `ring.log`, `ring_sat.log`

Rotating E_z ring, angular momentum l (lambda 8 along the ring, radius l*8/2pi), thickness w 2.5, sponge 8, box 56.
- Unsaturated self-focusing (s 0.8): every run collapsed (c^2 factor driven negative, overflow): self-focusing
  collapse; the rule must saturate (Philip: base layer has finite stretch).
- Saturable rule: c^2 factor 1 - m K*(k rhobar/(1+k rhobar)), bounded in [1-m, 1]; energy conserving, Gauss exact.
  Retained on the ring at t = 10 (all gone by t 30 in every case):

| l | no well | m 0.8 | m 0.95 |
|---|---|---|---|
| 2 | 0.07 | 0.29 | 0.36 |
| 4 | 0.33 | 0.50 | 0.55 |
| 8 | 0.63 | 0.78 | 0.82 |
| 12 | 0.73 | 0.87 | 0.90 |

Rotation and the self-made well both delay escape, monotonically, but nothing persists. Likely reasons: (1) the guessed
IC sits above the light line (ring omega 1.07-1.17 vs c k_ring 0.96): it is not a whispering-gallery mode of its own
well, most of it radiates at once; (2) the ring (w 2.5) is thinner than lambda and the well is smoothed over R 8, so
the guide is shallow; (3) the well is made by the energy that is leaving (self-consistency loses). Next: find the
self-consistent mode instead of guessing it (SCF, cf. memory project_scf_steady_state_method_idea): iterate
mode <- lowest/high-l eigenmode of C^T diag(factor(mode)) C, then evolve it. A fixed point that stays put under
evolution and refinement = candidate; none = this rule class cannot hold light.

## SCF by ringdown — `scf.py`, `scf_l12.log`, `scf10_l*.log`, `scf_prof_*.log`

Iterate: freeze the well of the current state, evolve the linear wave in it for 60 with a sponge (leaky parts leave),
rescale, rebuild. Then free nonlinear evolution (saturable rule, m 0.95). Converges in ~5-10 iterations.
- Lifetimes (free, fitted from energy kept at t 150), box 56-80: l 8 ~127, l 12 ~130, l 16 ~163, l 20 ~210. Weak,
  roughly linear growth with l, not the exponential of whispering-gallery modes.
- Box dependence: l 12 in 80^3 lives ~228 vs ~130 in 56^3, and the profile shows why: the converged state fills the
  box (energy at 28-40 cells from centre 0.20 in the 80 box vs 0.02 in the 56 box; rms cylinder radius 20 vs 13 for
  a ring of 15; rms |z| 10.6 vs 6.7). The long-lived SCF state is a box-filling cloud draining into the sponge, not a
  localised rotating ring.
Verdict: this rule class (regional saturable self-focusing on E, B downstream) does not hold a localised light
pattern, rotating or not, at these parameters; consistent with the gapless argument. Remaining route: a context
whose spectrum has a gap at the pattern's frequency (background holds it).
