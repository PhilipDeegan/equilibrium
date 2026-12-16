# Receiver (idealised) — `ring.py`, `ring.log`

IDEALISED: a point charge q with inertia m (both inputs) on one pair hop along z (4 symmetric paths), coupled to the
lattice only through the current q v hop; energy conserved by construction. Not a real receiver: a real one is a
structure (atom) not modelled yet; m, q and the hop path stand in for it. Results are conditional on that stand-in.

Free ringing on 48^3 with sponge, kicked v = 0.1:
- It oscillates with no spring imposed: the restoring force is the pair's own displacement field (the static E it
  leaves on the lattice pulls it back). omega 0.515 at m 1, 0.261 at m 4 (ratio 1.97, ~ m^-1/2): the self-field
  acts as a spring of stiffness ~ q^2 * 0.27.
- Radiative decay, nothing imposed: envelope -25 % over 160 time at m 1 (lambda 15), -2 % at m 4 (lambda 30),
  consistent with Larmor (heavier = slower = radiates ~ omega^4 less).
- m 16: period longer than the window / static offset drifts; not resolved.

## Absorption: resonance (`absorb.py`, `absorb.log`)

Same IDEALISED charge (stand-in: mass m and charge q chosen; under test: the coupling through current only and the
lattice). Plane wave lambda 16 (omega 0.480), amplitude 0.01, periodic 32^3, t 300. Pair oscillation amplitude vs
detuning of its own frequency (0.515 m^-1/2) from the wave's:

| m | 0.5 | 0.8 | 1.0 | 1.1 | 1.2 | 1.4 | 2.0 | 4.0 |
|---|---|---|---|---|---|---|---|---|
| detuning | +0.52 | +0.20 | +0.07 | +0.02 | -0.02 | -0.09 | -0.24 | -0.46 |
| amplitude | 0.082 | 0.146 | 0.385 | 0.917 | 1.085 | 0.207 | 0.072 | 0.020 |

Sharp resonance at its own frequency (~50x off-resonance response, width a few %): the charge takes up the wave
selectively at the frequency it emits at. At peak it holds ~4 % of the box's wave energy. Re-emission (scattered
field) and the medium slab next.

## Medium: refractive index (`medium.py`, `medium.log`, `medium2.log`)

SCOPE (Philip 12-07): a real medium requires atoms, which are a while away. This is a stand-in array of point
oscillators, not a medium; it shows only what the lattice + current coupling does with such oscillators. Snell /
slab bending deferred until atoms exist.

IDEALISED medium: a periodic array of the stand-in charges (one every s cells) filling a 32^3 box; launched wave
lambda 16, vacuum omega 0.4802; n_eff = omega_vac / omega at fixed wavelength.

| charges | own omega0 | n_eff (main branch) | second branch |
|---|---|---|---|
| none | | 1.000 | |
| every 8, m 0.25 | 1.03 (above wave) | 1.002 | |
| every 4, m 0.25 | 1.03 | 1.018 | |
| every 2, m 0.25 | 1.03 | 1.143 | omega 1.107 |
| every 4, m 0.7 | 0.62 | 1.033 | omega 0.632 |
| every 4, m 0.5 | 0.73 | 1.024 | omega 0.735 |
| every 4, m 1.6 | 0.41 (just below) | 0.969 | omega 0.397 |
| every 8, m 4 | 0.26 (below) | 0.999 | |
| every 4, m 4 | 0.26 | 0.994 | |

- Light slows (n > 1) when the charges' own frequency is above the light's, speeds up (n < 1, phase) when below:
  the Lorentz-oscillator / plasma sign rule, not put in.
- n - 1 scales with density: x8 density -> x8-9 (0.002 -> 0.018 -> 0.143).
- Grows toward resonance, and near it the wave splits in two branches (light-charge hybrid, avoided crossing).
Conditional on the stand-in charge (mass, charge chosen). Refraction at an interface (bending) not yet run.
