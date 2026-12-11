# Beam: circular photon and finite beam (`beam.py`, `beam.log`, `../fig/beam.png`)

Integer-free float leapfrog on the Kelvin gauge lattice (big_antenna.build), periodic.

1. Circular: the two degenerate Bloch modes a quarter period apart, lambda 16. The field at a fixed cell turns
   exactly once per period (rate = omega to 4 digits), |E_perp| constant to 4e-3: a rotating photon is native.
2. Finite beam: Gaussian superposition of Bloch modes, lambda 16, box 64^3, waist 0.54 and 1.03 lambda. Width
   follows continuum Gaussian-beam diffraction w(z) = w0 sqrt(1 + (z/z_R)^2) to 1-2 % out to ~z_R, and spreads
   up to 5 % less beyond it. Suspect: the rms width is clipped by the periodic box (width 33 in a 64 box) once the
   beam is wide. No self-confinement: a beam ~lambda/2 wide diffracts exactly as continuum optics says. A confined
   "cylinder" photon needs something this linear gauge field lacks (nonlinearity / medium / the core-vs-endpoint
   spread reading).
