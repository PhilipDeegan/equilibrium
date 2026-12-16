# Zeta zeros vs random-matrix eigenvalues

`python3 -u zeta_gue.py` (about 1 min; the first 2000 zeros cached in `zeros_2000.npy`) -> `objects.png`, `statistics.png`.

## The two objects (`objects.png`)

**Zeta.** For s > 1 it is a series you already know:

    zeta(s) = 1 + 1/2^s + 1/3^s + ...          zeta(2) = pi^2/6   (left panel)

Euler: the same thing is a product over the primes, so zeta encodes the primes:

    zeta(s) = 1/(1 - 2^-s) * 1/(1 - 3^-s) * 1/(1 - 5^-s) * ...

For s = 1/2 + it (the "critical line") the series diverges, but the alternating series does not, and it is zeta up
to a known factor:

    eta(s) = 1 - 1/2^s + 1/3^s - ... = (1 - 2^(1-s)) zeta(s)      converges for Re s > 0

On that line one can write zeta(1/2 + it) = Z(t) e^(-i theta(t)), with Z(t) real (middle panel). Every sign change
of Z is a zero. The Riemann hypothesis: all the non-trivial zeros are on this line. The first is at t = 14.1347...;
the zeros are irrationals with no known closed form.

**Eigenvalues.** A Hermitian matrix (H = H^dagger) has real eigenvalues. Fill one with random numbers (GUE: complex
entries; GOE: real entries, i.e. time-reversal symmetric) and its eigenvalues fill a semicircle (right panel). Wigner
and Dyson used these for the energy levels of heavy nuclei: too many levels to compute, so model the Hamiltonian as
"a random Hermitian matrix with the right symmetry" and compare statistics.

## Comparing them: unfolding

The two densities differ. The zeros get denser slowly (asymptote): the number below t is

    N(t) ~ (t/2 pi) log(t/2 pi e) + 7/8         (exactly: theta(t)/pi + 1 + small wobble)

The eigenvalues follow the semicircle. Map each sequence through its own smooth count, so both have mean spacing 1.
Only what is left, the local fluctuations, is compared. The lowest 10% of the zeros and the outer half of each
matrix's spectrum are dropped.

## The same statistics (`statistics.png`)

| 1800 zeros (t 396-2515) vs 20 matrices 400x400 | var of spacing | P(spacing < 0.1) |
|---|---|---|
| zeta zeros | 0.150 | 0.0006 |
| GUE eigenvalues | 0.175 (surmise 0.178) | 0.0015 |
| GOE eigenvalues | 0.274 (surmise 0.273) | 0.0068 |
| Poisson (uncorrelated) | 1.02 (exact 1) | 0.090 (exact 0.095) |

- **Left: spacings.** Uncorrelated points (Poisson) are most often almost on top of each other (e^-s, peak at 0).
  Zeros and eigenvalues almost never are. Both peak near 1: they keep their distance.
- **Middle: how hard they repel.** The probability of a gap smaller than s goes as s^2 for GOE and s^3 for GUE
  (spacing density ~ s^beta, beta = 1, 2). The zeros follow the GUE slope, not the GOE one. Reason in the matrices:
  the joint density of the eigenvalues carries a factor |lambda_i - lambda_j|^beta for every pair; with complex
  entries (beta = 2) two levels have one more parameter to tune to collide, so collisions are rarer.
- **Right: pair correlation.** The density of *any* two levels at distance u (not just neighbours). Montgomery
  (1972) derived 1 - (sin pi u / pi u)^2 for the zeros from number theory; Dyson recognised it as the GUE formula.
  Both sets follow it; Poisson is flat at 1.

The zeros are a little *more* rigid than GUE here (var 0.150 vs 0.175). That is a known finite-height effect: at
t ~ 400-2500 the zeros behave like a smaller GUE matrix (Bogomolny, Keating et al.); Odlyzko's zeros near the 10^20th
match GUE much more closely. More zeros would show the drift, slowly (log t).

## Why it might not be a coincidence

- Hilbert-Polya: if the zeros are the eigenvalues of some Hermitian operator, they are real, which is the Riemann
  hypothesis. The statistics say the operator would be a chaotic system without time-reversal symmetry (GUE, not
  GOE). None has been found; Berry-Keating's H = xp is the classical candidate.
- Explicit formula (Riemann-von Mangoldt): the count of primes below x is a smooth term minus a sum of waves, one per
  zero, shaped sqrt(x) cos(t log x) / t (x^rho / rho with rho = 1/2 + it). The primes are where all the waves interfere. Gutzwiller's trace formula for a
  chaotic quantum system has the same shape, energy levels on one side and closed classical orbits on the other;
  the primes stand in for the orbits, with lengths log p.
- Level repulsion is not what independent things do. It is what coupled things do: two levels that would cross
  mix and push apart (avoided crossing). The statistics are a fingerprint of coupling, not of any specific mechanism.
