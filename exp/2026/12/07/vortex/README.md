# Self-feeding dipole (Philip 12-07): PHARE relaxed spheromak `/home/p/git/phare/master/ic_b.npz`

Philip: a dipole as a vortex must feed itself perpetually (allowed with zero friction); the PHARE plasma spheromak
converges on such a self-feeding dipole; this is where "neutron = spheromak that decays to a proton / dipole" came from.

`phare_dipole.py`, `phare_dipole.log`, `../fig/phare_dipole.png` (203^3, spacing 0.05, box +-5.05):
- Field lines: closed poloidal loops around a compact core (|B| peak 0.51 at the centre): a dipole, as stated.
- Toroidal energy 0.1 %: the relaxed state is purely poloidal, the spheromak's toroidal part is gone (fits
  "spheromak -> dipole": the decay sheds the toroidal component).
- Data caveats: |div B| / |curl B| ~ 3 for every axis ordering (flagged before, 06-13 report: 3.7); blocky
  patch-boundary artefacts in B_phi and lambda; so derivative diagnostics (force-free angle, lambda = J.B/B^2) are
  not trustworthy from this file. Far field falls much faster than r^-3 inside the +-5 box (bounded domain).
- For J, force-free state and the decay itself: need the PHARE run's raw (Yee-staggered) diagnostics over time.

SCOPE (Philip 12-07): the PHARE run is a hybrid run at 100 ppc (fluid electrons; not low, but not noiseless): to be redone, approximate only;
the outcome may change with a fully kinetic electron-scale model. Treat "spheromak -> dipole" as a signpost, and the
0.14 % energy split / moment ratio as targets for a future kinetic run, not checks against this file.

## Shells (`shells.py`, `shells.log`, `../fig/phare_shells.png`; Philip: clear shells in log scale)

Spherically averaged log10 |B| minus a smooth cubic trend: six coherent shells at r = 1.33, 2.23, 2.88, 3.53, 4.08,
4.62 (box +-5.05), amplitude ~ +-0.15 in log10 (~ +-40 %), spacing shrinking outward 0.90, 0.65, 0.65, 0.55, 0.55
(ratios 1.68 -> 1.13: not Bohr n^2, which would widen). Smooth and spherical, so not particle noise. Readings to tell
apart (need the time series): (a) wave fronts shed during relaxation, moving outward (spacing shrinking outward =
shedding period lengthening as the decay slows, or slower propagation outward); (b) a standing pattern; (c) numerical
(AMR level / patch boundaries, boundary damping). (a) would be the pinch/offload pulses Philip described for emission.
The central column (`column.log`): midplane Bz flux, half within r 0.75, all within r 1.85 (ring O-point); the
column flux falls to ~0 by |z| ~ 1, and no return flux crosses the midplane inside the box (affected by the file's
div B problem).
