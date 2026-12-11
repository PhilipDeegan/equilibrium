# Charge as photon emitter (12-07)

`antenna.py`, `antenna.log`; flips.py, leapfrog.py copied from 12-06. Gauge field as in photon/ (real leapfrog,
dt 0.25), box 32^3 even cells, periodic, no absorber.

Source: the pairing's handoff as a current. An even cell's pair moves between two odd neighbours (o -> o', 1 cell
along z): unpairing / re-pairing creates and removes a monomer pair (+, -) = a dipole. First version: whole hops as
kicks every T/2 (square wave); second: the coarse average of many hops, p(t) = sin(2 pi t / T), i.e. E -= dt J.
Measured: E^2 on bonds 7-12 cells from the source, equatorial vs polar bonds, spectrum at one equatorial bond.

Square-wave hops: broadband (harmonics reach the gapped sqrt(24) band); shell energy 67 / 9.4 / 6.1 / 6.0 at
T 6 / 8 / 12 / 16, the floor being the static dipole field left by each hop (the longitudinal part never moves).

Smooth dipole:

| T | shell E^2 | minus quasi-static (T 64) | equator / pole | peak frequency vs drive |
|---|---|---|---|---|
| 6 | 2.41e-1 | 2.41e-1 | 1.38 | 0.1667 / 0.1667 |
| 8 | 6.48e-2 | 6.46e-2 | 1.44 | 0.117 / 0.125 |
| 12 | 3.87e-2 | 3.85e-2 | 2.65 | 0.092 / 0.083 |
| 16 | 3.95e-3 | 3.76e-3 | 0.96 | 0.067 / 0.063 |
| 24 | 1.94e-3 | 1.75e-3 | 0.68 | 0.042 / 0.042 |

- A cycling monomer pair emits at its own cycle frequency (peak = drive within the spectral resolution).
- Emitted energy vs period: T^-3.6 (Larmor at fixed dipole size: T^-4), with a bump at T 12 (lambda ~ 15 cells ~
  half the box: the periodic box keeps the radiation and builds standing waves).
- The angular pattern is not clean (equator/pole 0.7-2.7, dipole radiation wants pole ~ 0): no absorber, and the shell
  (7-12 cells) is near zone for lambda 7-29 cells. PRELIMINARY: needs a sponge boundary and a larger box for flux and
  sin^2 theta.
- Reading: charge (an unpaired cell made and removed by the pairing's own handoff) is where photons are emitted, at
  the handoff's cycle frequency; a static pairing and a static charge emit nothing (static run: 0).

Figures (`viz.py` -> `../fig/`): `dispersion.png` (modes and photon speed vs wavelength by direction),
`photon_mode.png` (one period of the lambda 16 mode shifting along x), `antenna.png` (time-averaged E^2 around the
T 8 dipole, x-z plane; emission vs T). The antenna map shows a strong stripe along the dipole axis (z), where dipole
radiation should vanish: periodic images stacked along z, the static near field (strongest on axis) or lattice
channelling. Resolved by the 96^3 sponge run below: periodic-box artefact.

## Bigger: 96^3 with a sponge (`big_antenna.py`, `big_antenna.log`, `../fig/antenna_big.png`)

96^3 even cells (7.1 M bonds, 21.2 M plaquettes; vectorised builder, spectrum checked equal to the old one at n 6),
damping sponge 16 cells deep (quadratic ramp to 0.5), free radius 32; smooth dipole as before, 14 periods per T.

- Angular pattern: shell 12-28 cells follows sin^2 theta (equator 1, axis 0.07-0.2 of it) for T 6, 8, 16. The axis
  stripe in the 32^3 run was the periodic box: gone with a sponge.
- Shell E^2 at the equator vs T: 2.85e-8, 9.40e-9, 2.30e-9, 9.36e-10, 2.95e-10 for T 6, 8, 12, 16, 24; T 6 -> 8
  ratio 3.0 (Larmor 3.16), T 6 -> 12 slope T^-3.6; flatter at long T where the shell (12-28) is near zone (lambda
  20-29 cells).
- Power absorbed by the sponge: T^-2.25, not T^-4. Unresolved: energy accounting in the sponge (E^2 + B^2 is the
  leapfrog invariant, so the accounting itself is consistent); suspects: near / intermediate field reaching the
  sponge (free radius ~1-4 lambda), sponge reflection varying with lambda. Needs a radius scan (free radius 32 vs 64)
  and a flux measured on a far sphere instead of absorption.

### Corrected sponge (bug: plaquette damping was indexed site-major, the builder is type-major, so B was damped at
scattered points inside the free region; `falloff2.py`: equatorial falloff slope -3.0 with the bug, -1.86 fixed, -1.88
with no sponge before the box fills)

Rerun at 96^3:
- Power absorbed by the sponge vs T: 2.04e-2, 6.14e-3, 1.26e-3, 3.97e-4, 7.39e-5 for T 6, 8, 12, 16, 24: T^-4.03
  (Larmor at fixed dipole size: T^-4).
- Falloff: equatorial E^2 ~ r^-1.9 to r^-2.0 between 5 and 27 cells for every T (`falloff.py`, `falloff2.py`):
  inverse square, not imposed.
- Angular pattern: peaked at the equator and falling toward the axis, but not clean sin^2 theta: the axis keeps ~0.3
  of the equator (sin^2 wants ~0.1 at |cos| 0.95) and there is a shoulder near |cos| 0.55 (the hex-bond cone, 54.7
  deg). Open: E^2 per bond is not the radiated intensity (it includes longitudinal / static parts and the 8 hex
  components); the source is one hex-bond pair (lattice-shaped). Next: a transverse-flux (E x B) measure and a
  source averaged over orientations. (The cleaner sin^2 in the first 96^3 run came with the buggy damping.)

### Squareness (`azimuth.py`, `azimuth.log`, `azimuth_sym.log`)

Equatorial plane (x-y) of a z dipole, where the continuum pattern is round; E^2 on the ring 10-18 cells near [110]
over near [100], 64^3 with sponge:

| source | lambda 7.3 | lambda 14.7 | lambda 22 |
|---|---|---|---|
| one hex path (e -> o -> e' via (1,1,1)) | 0.890 | 0.933 | 0.913 (near zone) |
| four symmetric paths averaged | 0.914 | 0.974 | |

- With a symmetric source the squareness falls ~3.3x when lambda doubles (~ (cell/lambda)^1.7): a coarse-lattice
  effect, ~9 % at 7 cells per wavelength, ~3 % at 15.
- The single-path source adds a few % that does not shrink: the source's own lattice shape (one bent hex path).
- It is larger than the 0.5 % speed anisotropy at lambda 8: the lattice shows more in how a point source couples
  to the photon modes than in how they travel.
