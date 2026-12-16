# Prime cycles and the spectrum of the Kelvin lattice (Ihara zeta)

`python3 -u ihara.py` (17 s) -> `ihara.png`, `run.log`. Graphs: Kelvin (BCC) periodic 12^3 cells = 3456 sites,
14 neighbours each (6 same-sublattice, 8 across); simple cubic 15^3 (6 neighbours); the Kelvin graph with 1% / 10%
of its edges rewired (degree-preserving swaps), and fully rewired (a random 14-regular graph).

## Primes on a graph

A **prime cycle** is a closed walk that never steps straight back, is not a shorter one repeated, counted up to
where it starts. Ihara's zeta is Euler's product over them: zeta(u) = prod_p 1/(1 - u^length(p)). Ihara-Bass: for a
d-regular graph (q = d - 1)

    1/zeta(u) = (1 - u^2)^(m - V) det(I - u A + q u^2 I)

so the poles are fixed by the adjacency eigenvalues lambda: 1 - lambda u + q u^2 = 0. Hilbert-Polya holds by
construction (the operator is A). **Graph RH**: every pole has |u| = 1/sqrt(q), which is the same as every
non-trivial |lambda| <= 2 sqrt(q) (Ramanujan graph). Checked: closed non-backtracking walks counted by brute force on
a 3^3 Kelvin graph equal the spectrum formula to 1e-14.

**Graph prime number theorem**: pi_L ~ q^L / L. The error term is a sum over the non-trivial poles, exactly like
Riemann's explicit formula; RH (Ramanujan) means the error is ~ q^(L/2), the square-root error of the integers.

## Results

| graph | max non-trivial \|lambda\| (RH bound 2 sqrt q) | outside the bound | spacing var | degenerate spacings |
|---|---|---|---|---|
| cubic | 5.87 (4.47) | 7.6% | - | 88% |
| Kelvin | 13.46 (7.21) | 7.2% | - | 86% |
| Kelvin 1% rewired | 13.31 | 7.2% | 0.54 | 0.9% |
| Kelvin 10% rewired | 11.62 | 5.3% | 0.29 | 0 |
| random 14-regular | **7.19** | **0** | 0.27 | 0 |
| Kelvin, random flux on the edges | - | - | **0.18** | 0 |

Reference spacing variance: GOE 0.27-0.29, GUE 0.18, Poisson 1.

Prime cycles / (q^L / L):

| L | 3 | 4 | 6 | 8 | 12 | 16 |
|---|---|---|---|---|---|---|
| Kelvin | 113 | 61 | 31 | 21 | 12.3 | 8.2 |
| Kelvin 10% rewired | 62 | 28 | 9.9 | 5.2 | 2.1 | 1.3 |
| random 14-regular | 0.96 | 1.02 | 1.00 | 1.00 | 1.00 | 1.00 |

## Reading

1. **The lattice fails the graph RH, and in the way lattices must.** A periodic lattice is a crystal: its spectrum
   runs right up to d (long waves, lambda -> d as the box grows), so it has poles off the circle (`ihara.png`, top
   left: the Kelvin and cubic poles run along the real axis). The prime cycles are far too many at short length
   (113x at L = 3: the Kelvin cell is full of triangles, every body site closes one with two adjacent corners) and
   converge to q^L / L only slowly. In number-theory terms: lattice primes come in huge regular families, with a
   large error term.
2. **The random 14-regular graph satisfies the graph RH** (max 7.19 < 7.21; Friedman: random regular graphs are almost
   Ramanujan) and its prime cycles follow q^L / L from L = 3. Its spectrum is the Kesten-McKay law, the graph
   analogue of the semicircle.
3. **Level statistics.** The perfect lattice is integrable: 86% of its spacings are exact degeneracies (symmetry),
   no repulsion. 1% rewiring already lifts the degeneracies; by 10% the spacings are GOE, and the fully random graph
   is GOE: real symmetric, time-reversal symmetric, like nuclei. **Random phases on the edges** (a magnetic flux
   through every loop, which breaks time reversal) give **GUE** (var 0.18), the zeta zeros' class, from the same
   lattice. A weak flux (5% of full) splits the degeneracies but has not yet reached GUE.
4. So the two ingredients of the zeta-like statistics are separable on the Kelvin graph: **irregularity** (structure,
   defects) gives repulsion; **a twist** (a phase around loops, i.e. circulation) changes the class from GOE to GUE.
   The prime-cycle side (RH) needs the irregularity, which kills the crystal's short-cycle excess and long-wave
   spectrum.

Side note: the Kelvin graph has an eigenvalue -2 with multiplicity 43, 111, 211, 507 at n = 4, 6, 8, 12 (~3 n^2): a
2D surface of wavevectors, a fraction ~3.5/n of the spectrum, not a flat band.

Caveats: the graph's "primes" are cycles of the substrate graph itself, not of any dynamics on it. A DST version
would count the closed circuits of a structure's own rule (prime orbits of a winding) and ask whether their
spectrum and statistics come out like this.
