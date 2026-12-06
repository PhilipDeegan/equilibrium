# Rotor-router on the Kelvin lattice: an order-independent local rule (follows ../../05/automaton)

12-05: no symmetric conservative cell move is order independent; the unsigned shared face takes its direction from
firing order. Abelian networks (Bond & Levine 2016): a local state machine is order independent if a cell's
response depends only on how many inputs it got, not their order. Simplest: rotor-router (Propp). Each cell keeps a
pointer to one of its 14 faces (its previous context); an arriving token advances the pointer and leaves through
that face. Direction lives in history. Aggregation: tokens start at one cell; a token reaching an empty cell
occupies it (token count = occupied count, conserved).

`python3 -u rotor.py --n N [--check-order]` (doubled BCC coordinates: hex (+-1,+-1,+-1), square (+-2,0,0); 4 units^3
per cell; r_ball = (3*4n/4pi)^(1/3)). Three fixed cyclic pointer orders (none is O_h symmetric).

Order independence (n 3000, all three orders): sequential, FIFO, LIFO give identical clusters and pointer states.

Shape, `scaling.log` (width = r_out - r_in, doubled units):

| n | rotor 'listed' width | 'interleaved' | 'opposites' | hop ball width | hop ball r_out/r_in |
|---|---|---|---|---|---|
| 3 000 | 3.68 | 3.28 | 1.65 | 3.86 | 1.27 |
| 30 000 | 3.11 | 4.04 | 1.36 | 10.3 | 1.35 |
| 300 000 | 3.02 | 4.31 | 1.06 | 23.2 | 1.38 |

Reading:
- Rotor aggregate: width stays ~1-4 units while r grows 14 -> 66: relative width -> 0, a Euclidean ball. The hop
  ball keeps the lattice polyhedron (r_out/r_in -> ~1.38). A deterministic, clockless, order-independent local rule
  on the Kelvin lattice gives isotropy and pi, with no randomness and no symmetric rule.
- The pointer order sets only the boundary roughness; 'opposites' (opposite faces consecutive: successive departures
  balance) is smoothest.
- Not binary: the pointer has 14 states per cell. Open: encode it in the face pattern (one marked face per cell;
  shared faces make that a dimer-like constraint).

Next filters: odometer (firings per cell) vs the continuum Green's function (Gauss / 1/r^2 as an output); a binary
encoding of the pointer; two sources (opposite kinds) and what lies between them.

## Odometer vs the continuum point source (`odometer.py`, `odometer.log`; n 300 000, 'opposites', ~30 s)

u(x) = times cell x fired. Token counting is exact: received - emitted = occupied - n delta_0. Each neighbour
sends u/14 up to rounding, so sum_nb u/14 - u = occ - n delta_0 within 13 (measured max 4.4). Continuum: step second
moment 16/14 per axis, 4 units^3 per cell, free boundary u = u' = 0 at R gives
u(r) = (7/4) [ n/(pi r) + r^2/6 - R^2/2 ] with no free parameter (n = pi R^3 / 3 is the same condition).

| r | 0.5-2 | 2-3 | 3-4 | 4-6 | 8-12 | 16-24 | 32-40 | 48-56 | 56-62 |
|---|---|---|---|---|---|---|---|---|---|
| u / pred | 0.972 | 1.019 | 1.0009 | 1.0003 | 1.0000 | 0.9999 | 0.9995 | 0.9968 | 0.985 |
| (u - r^2 part) / (7n/4 pi r) | 0.973 | 1.011 | 1.0007 | 1.0001 | 1.0000 | 0.9999 | 0.9999 | 0.9998 | 0.9998 |

Reading:
- The Coulomb (1/r) coefficient comes out to 1e-4 from r 4 to the edge: a point source's potential, with its
  continuum normalisation, is an output of a deterministic order-independent count rule. Nothing 1/r was put in.
- r < 3 (first shells): the lattice departs by 1-3 %, and u(0) = 387 965 is finite where n/(pi r) diverges: the
  core is set by the cell, no infinity.
- u/pred falls at the rim (0.985) from the boundary roughness only; the 1/r part holds there (0.9998).

## Binary faces: monomer-dimer slides (`dimer.py`, `dimer_n8.log`)

Pairs (dimers) = marked faces, at most one per cell; background columnar (every even cell paired along (1,1,1)).
Remove one pair -> two monomers (opposite sublattices). Move = slide: monomer at A, neighbour B paired to C:
re-pair A-B, C becomes the monomer. Choice of B from the binary pattern only: 'fixed' (first slidable face in a
fixed order) or 'after-arrival' (start after the face it arrived through; this one remembers a face per monomer).
Monomers alternate turns.

| graph | rule | outcome |
|---|---|---|
| hex, full | fixed | the pair translates along (-1,-1,-1), one cell per 2 slides, and leaves no trail (state repeats exactly after one circuit of the torus, period 16 at n 8) |
| hex | after-arrival | annihilates after 21 slides |
| full | after-arrival | annihilates after 4 slides |

The 'fixed' glider is order dependent: if the other monomer moves first, its first face is its partner and the pair
re-annihilates at once; under strict alternation the two stay one hop apart and never get a second turn while
adjacent. The glider is a product of the turn order (the modelling clock): it fails filter 1 as two independent
monomer moves. Read as one cluster event (both slides together, a 4-cell tick), the turn order inside the pair
disappears: a neutral pair translating at a fixed speed with no trail. Its direction is set by the background
orientation and the face order (imposed here).

## Pair moves as one cluster event (`pair_moves.py`, `pair_moves.log`)

In a perfect columnar background a lone hole pair must lie along the column (1,1,1): removing any other two cells
breaks two background pairs (4 holes). The glider's net event is 4 cells: the hole pair and a touching column pair
swap (the re-formed pair is column aligned, so no trail). Every such swap (holes jump to any touching column pair):

| graph | jumps | directions | lengths (cells) |
|---|---|---|---|
| hex, full | 14 | 14 | 6 x 1 (axes), 6 x 1.414 (only face diagonals whose components share a sign), 2 x 1.732 (only +-column) |

Reading:
- Direction of a mover can be one of 14 jump vectors: the pair has no intrinsic direction, its options are set by
  the background. They have only the 3-fold symmetry about the column (e.g. (2,-2,0) and (2,-2,2) are missing):
  the columnar background is an anisotropic vacuum and imprints itself on motion. Hex-only and full graphs agree.
- A straight mover off these 14 directions would be a periodic jump sequence whose mean is the direction
  (line-drawing style, rational directions only, needs the sequence held in the pattern). An isotropic set of
  movers needs a background without one preferred column (mixed orientations / domains), which is context.

Union over the four column orientations ((1,1,1), (1,1,-1), (1,-1,1), (-1,1,1); 14 jumps each): 26 jumps = the
full simple-cubic 26-neighbourhood, O_h symmetric, on both graphs. A background mixing all four orientations gives
movers every lattice direction; finer isotropy still has to come from averaging (as the rotor showed). Not yet
built: a mixed background itself (domain walls of a perfect matching, how holes cross them).

## Domain walls (`walls.py`, `walls.log` n 8, `walls_n16.log` n 16)

Periodic box, two domains along one axis, each with its own column orientation (A (1,1,1), B (1,1,-1),
C (1,-1,1), D (-1,1,1)), so two walls. Pairs fixed beyond a free zone of width w around the conflicts; the free zone
re-paired by maximum bipartite matching (hex faces). Holes = cells left unpaired.

| domains (differ in) | wall normal | n 16: conflicts | holes at w 0 / 1 / 2 |
|---|---|---|---|
| A/B (z) | x | 0 | 0 / 0 / 0 (sharp wall, free) |
| A/B (z) | z | 512 | 512 / 512 / 512 |
| A/D (x) | x | 512 | 512 / 512 / 512 |
| A/C (y) | x, z | 0 (n 8) | 0 |

(n 8 rows with w >= 1 showing 0 holes are an artefact: the free zone covered the whole box.)

Reading: a wall costs holes exactly when the two orientations differ in the wall's normal component, and then one
hole per wall cell (256 per 16 x 16 wall), which no local re-pairing removes. This is Gauss's law of bipartite dimers:
pairs crossing a plane (even below -> odd above counts +) are a conserved flux; A carries +1 per cell along z, B -1,
so a z-normal A/B wall is a flux jump, held by one unpaired cell per wall cell (charge). The two walls of the box carry
opposite kinds: one has double claims (even cells left over), the other unclaimed odd cells: a capacitor, net zero on
the torus. Walls parallel to the flux difference carry nothing.

Also: a hole pair (missing pair) moving by swaps re-forms each original pair it leaves, so it crosses any wall and any
perfect-matching background with no trail; walls only change which jumps are locally available.

## E1: reach of forced junctions (`reach.py`, `reach_columnar.log`, `reach_generic.log`)

Force a block (side^3 cells) of junctions, all one direction d, into a perfect pair background (hex faces); re-pair
the rest with the fewest pairs changed (min-weight perfect matching, cost 1 keep / 2 change). Reach = largest
distance (cells) of a changed cell from the block.

Columnar background: a single forced junction changes exactly n pairs (n 8, 12, 16): a string around the whole torus.
Reason: an alternating loop's displacement is sum(h_i - column), zero only if every h_i is the column, so the
columnar state has no contractible rearrangement at all. It is frozen: any switch is compensated system wide.

Disordered background (min-weight perfect matching with seeded random weights; junctions already present dropped),
n 16, 3 seeds x 2 directions:

| block side | forced N | pairs changed / N | reach (cells) |
|---|---|---|---|
| 1 | 1 | 2-4 | 0.9-1.7 |
| 2 | 6-8 | 2.3-3.0 | 1.4-2.0 |
| 3 | 22-25 | 2.4-2.9 | 1.7-2.6 |
| 4 | 53-59 | 2.6-2.8 | 2.5-3.6 |
| 5 | 106-112 | 2.6-2.8 | 5.6-5.7 (block + halo nearly spans the 16-cell box: finite size) |

n 12 and 20, single junction: 2-4 pairs, reach <= 1.4: independent of the box.

Reading:
- One junction in a loose background disturbs one layer (2-4 pairs): "a few" cells, finite, box independent.
- A coherent block's halo grows with its side (reach ~ 0.7 side + 0.5 for sides 1-4, i.e. ~ N^(1/3)), and the
  total re-paired stays ~2.7 per forced junction: a halo whose thickness scales with the block. As Gauss predicts:
  a block of one direction carries a flux the surroundings must close.
- Reach depends on the background: frozen (ordered) -> system wide; loose (disordered) -> local. Context sets reach.
- n 24 (seeds 0, 1 before the run was stopped; ~1 h per seed in the background solver): reach for sides 1-5 =
  0.9-1.4, 1.4-2.2, 2.0-2.6, 2.6-3.0, 3.6 cells. The n 16 side-5 value (5.6) was the box; halo ~ 0.5 side + 0.6,
  i.e. ~N^(1/3), with the +0.6 offset a 1/side correction.

## Spark gap (`spark.py`, `spark.log`)

Open in z, periodic in x, y (6 x 6 cells, nz 20). Two disordered electrodes (seeded min-weight background) with an
ordered columnar gap of g layers between them. Charge: remove k = 4 cells on one side of the gap and 4 on the other
(opposite sublattices), so 8 holes. Re-pair at least cost: keep a pair 1, change it 2, leave a cell unpaired P
(holding charge). A crossing = pairs changed inside the gap.

| gap g (cells) | 1 | 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|---|
| odd holes low / even high: crosses for P >= | 3 | 3.5 | 4 | 5 | 6 | 8 |
| even holes low / odd high | never (P up to 16) | never | never | never | never | never |

Reading:
- Diode. A columnar gap passes charge in one sense only, at any P: an even-type string steps by h - c (no component
  along +c), an odd-type by c - h (none along -c). The order of the insulator fixes the polarity it can break down in.
- All or nothing: at threshold all 4 strings cross together (identical charges), none partially.
- Each string changes exactly one pair per gap layer (gap pairs = k g): the shortest crossing. Paths through the
  frozen gap are directed (monotone in every coordinate along the column), a cone of directions, not a search.
- Threshold ~ g/2 + ~2.3: linear in gap width plus an electrode offset. The linearity is built into the linear
  costs (P, keep 1, change 2 are model choices), so it is not a result; the diode and the directed path are geometric.
- "Already knows" is not tested here: the solver is global by construction (as the 1984 breakdown model is). Next: a
  local growth rule for the two string ends (leader from one electrode, connecting streamer from the other) and
  whether it finds the same crossing as the global optimum.

## Maze: local flooding = Kirchhoff (`maze.py`, `maze.log`)

Kelvin cells (14 faces) in an 8^3-cell box with a fraction of cells blocked (seeded: the maze), source S and exit T
at opposite corners. Rotor tokens injected at S, absorbed at T. Compared with the exact unit current (graph Laplacian
solve, unit conductance per face).

| blocked | open cells | dead-end faces (I = 0) | cells reached by token 1 / by 10 | max per-face net flow/N - I (N 4000) | sum I^2 rotor / Kirchhoff (= R_eff) |
|---|---|---|---|---|---|
| 0.3 | 735 | 0 | 95 % / 100 % | 3.1e-4 (1/N = 2.5e-4) | 1.71531 / 1.71528 |
| 0.5 | 537 | 6 | 89 % / 100 % | 2.9e-4 | 2.20086 / 2.20084 |
| 0.55 | 452 | 25 | 74 % / 100 % | 2.7e-4 | 2.08424 / 2.08423 |

Reading:
- The first token visits 74-95 % of the maze before it finds the exit; by 10 tokens every cell: it pushes every path.
- Dead ends are entered (every zero-current face crossed) and give their tokens back: net flow 0 or 1 token of 4000.
- Net flow per face = the Kirchhoff current to ~1 token (error ~1/N), and the dissipation sum I^2 equals R_eff:
  the minimum-dissipation flow (Thomson), reached by a rule that only turns each cell's pointer. Global optimum,
  no global knowledge.
- 4pi: the odometer above is the 1/(4 pi r) Green's function with a lattice factor (7/4 with these units) to 1e-4;
  pi appears (approximately, from the lattice) without being put in. mu0 not seen yet: candidate is the pointer
  memory resisting a change of flow (inductance), e.g. move the exit after N tokens and count tokens to re-settle.

## Magnetism candidates

- Rotor pointer as a phase (vortex / AB): ruled out analytically. The pointer is the odometer mod the cell's degree and
  the odometer is a single-valued count, so the pointer phase never winds around a loop, even with a battery-driven
  ring current (the jump sits on the source/sink cut).
- Rotor pointer memory as inductance (`inductance.py`, `inductance.log`): 2000 tokens to exit T1, then exit moved to
  T2; cumulative net flow vs the T2 Kirchhoff current, against fresh (all pointers 0) and scrambled pointers.

| tokens k after switch | 20 | 80 | 320 | 1280 | 2560 |
|---|---|---|---|---|---|
| k x relative error, switched | 22.5 | 22.5 | 23.3 | 23.3 | 23.3 |
| fresh | 9.6 | 14.6 | 16.7 | 16.9 | 16.7 |
| scrambled | 19.2 | 22.3 | 22.5 | 23.4 | 22.4 |

  Error ~ 1/k from the first batch for all three; the history acts like any scrambled pointer state (a bounded offset
  of about a token per face) and has no time constant. No lag, no inductance: the rotor is purely resistive (Kirchhoff
  DC). Ruled out as mu0.
- Left: (1) pair-flip loops, flip sense = circulation (the magnetic term of dimer / lattice gauge models); (2) a charge
  carried around a loop flips it (Ampere). Both need a local pair-flip rule, the same rule the polarization halo needs.

## Local pair-flip model, first rules (`flips.py`, `flips.log`, `flips_gradient.log`)

n 8 (512 + 512 cells, 12 288 four-cell loops), disordered reference pairing (the background the substrate prefers).
Forcing a junction breaks two pairs: two defects (opposite sublattices). Defects move by slides; they cancel on
meeting. Then 4-cell loops flip if that brings the pattern closer to the reference. Event queue processed FIFO and
LIFO. Global optimum = E1 min-cost re-pairing for the same forcing.

| forced junctions | rule | slides | pairs changed (fifo / lifo) | defects left | global optimum |
|---|---|---|---|---|---|
| 1 | rotor (no gradient) | 260 / 302 | 149 / 288 | 0 | 3 |
| 7 | rotor | ~3100 | 304 / 313 | 0 | 19 |
| 24 | rotor | 5600-9000 | 313 / 334 | 0 | 59 |
| 1 | gradient (prefer slides restoring reference pairs, rotor breaks ties) | 15-18 | 4 / 3 | 0 | 3 |
| 7 | gradient | cap 1e5 | 14 / 12 | 5 | 19 |
| 24 | gradient | cap 1e5 | 39 / 37 | 13 | 59 |

Reading:
- No gradient: the two defects cannot sense each other, so they flood the box (as rotor tokens do) until they meet,
  and every slide rewrites a pair: the trail covers a third of the box (149-334 of 512 vs 3). Loop relaxation barely
  helps (greedy, local minima). Invalidated as a model of a field: a disturbance needs a gradient to stay local.
- With the reference as gradient, one junction resolves at the optimum (3-4 pairs, 15-18 slides). Many junctions:
  defects trap each other (oscillate between moves, 5 and 13 left) -> pure descent is not enough.
- Every variant is order dependent (fifo != lifo).
- Next candidates: gradient with rotor exploration when the gradient is flat or reversing; defects of one kind
  repelling (crowding). The magnetism tests (charge around a loop) wait on a rule that settles.

## Persistence: the trapped defects are exact local cycles (`persist.py`, `persist.log`)

Philip: a particle is a periodic system, so some patterns have to persist. Re-read of the gradient-rule "failure":
after 20 000 slides, drive the first remaining defect one slide at a time and look for an exact recurrence of the
whole state (pairing + pointers).

| order | defects left | period (single slides) | cells changing in the cycle | bounding box (cells) |
|---|---|---|---|---|
| fifo | 3 | 16 | 8 | 4 x 3 x 3 |
| lifo | 4 | 16 | 2 | 2 x 1 x 2 |

The stuck defects are exactly periodic and local: period 16 = 2 x the 8 hex faces (the pointer's cycle, back and
forth), confined to 2-8 cells, the rest of the box untouched. Caveats: only one defect driven (scheduling choice), the
cycles differ between orders, the gradient rule is imposed. Next: is the period set by context (a crowded
neighbourhood vs sparse: clock rate), does a cycle survive a neighbour, can one translate.

## Mover catalog, missing-pair class (`movers.py`, `movers.log`)

Movers = a missing pair making one jump per event (one cluster tick); a periodic jump sequence of length P gives
frequency 1/P and mean velocity. Every jump switches 2 faces (one pair off, one on), whatever its direction.

| background | period P | sequences | distinct speeds (cells/event) | switches per cycle K |
|---|---|---|---|---|
| columnar | 1 / 2 / 3 | 14 / 196 / 2744 | 3 / 9 / 18, from 1/P to 1.732 | 2 / 4 / 6 |
| mixed (26 jumps) | 1 / 2 / 3 | 26 / 676 / 17 576 | 3 / 9 / 18, same range | 2 / 4 / 6 |

Verdict (scope corrected, Philip: light is macro, ~5e37 cells per wavelength; these movers are 4 cells in
1e3-8e3-cell boxes): this tests the rule's smallest excitation, not light. As an elementary excitation: Within one background the speed depends on the sequence and direction (dispersion
and anisotropy: 1, 1.414, 1.732 even at P 1), and the switch rate is 2 per event whatever the period, so energy does
not grow with frequency: K = E/nu = 2P, no universal h. One speed, E = h nu and achromatic bending are coarse properties of huge collective
patterns (as isotropy and 1/r only emerged after ~1e5 tokens); they belong in the coarse model fed by rule-level
statistics (L ladder), not in few-cell movers. Likewise the 2-8-cell persistent cycles show the rule allows local
persistence, they are not particles.

## Direction corrections vs averaging size (`angles.py`, `angles.log`)

Philip: the more coarse, the sharper the angles, so direction will factor. Extent of the rotor ball and of the hop ball
along [100], [110], [111], [210], [321], over r_ball; spread = max - min.

| n | r_ball (units) | rotor spread (relative) | rotor spread x r_ball (units) | hop-ball spread (relative) |
|---|---|---|---|---|
| 3 000 | 14.2 | 0.031 | 0.43 | 0.355 |
| 30 000 | 30.6 | 0.038 | 1.16 | 0.366 |
| 300 000 | 65.9 | 0.014 | 0.95 | 0.370 |

Reading: an averaging rule (rotor) carries a direction error of about one unit at every size, so relative ~1/L: it
fades with refinement and is largest at the coarsest level. A counting rule (hop distance) keeps its polyhedron at
every size (spread ~0.36, no convergence), the pi_eff-type failure. A level-0 coarse operator should be of the
averaging kind, with a direction correction ~ (1 cell)/L.

## Ladder L = 1, 3, 9: the same rule on coarser Kelvin lattices (`ladder.py`, `ladder.log`)

L = 1 is the discrete rule, normalised to 1 (scale irrelevant: only cells per feature matter). L = 3, 9: the rotor on
the 3x and 9x coarser lattice (odd ratios nest the Kelvin sublattices), tokens / L^3 (1e6, 37 037, 1372), all balls
98.5 fine units. Potential vs its continuum prediction by distance in each run's own cells, and each coarse run vs the
fine run averaged over its blocks (nearest coarse cell).

| r in own cells | 1-2 | 2-3 | 3-4 | 4-6 | 6-8 | 8-12 | 12-16 | 16-24 |
|---|---|---|---|---|---|---|---|---|
| L 1, vs continuum | 2.8e-2 | 3.3e-2 | 5.9e-3 | 3.9e-3 | 2.4e-3 | 1.1e-3 | 6.1e-4 | 3.4e-4 |
| L 3, vs continuum | 2.9e-2 | 3.5e-2 | 6.6e-3 | 4.7e-3 | 3.1e-3 | 1.9e-3 | 2.3e-3 | 8.1e-3 (rim) |
| L 3, vs fine averaged | 2.7e-2 | 3.4e-2 | 5.9e-3 | 4.3e-3 | 2.8e-3 | 1.8e-3 | | |
| L 9, vs continuum | 3.9e-2 | 4.7e-2 | 1.3e-2 | 2.2e-2 | 6.8e-2 (rim) | 1.9e-1 (rim) | | |
| L 9, vs fine averaged | 3.5e-2 | 4.8e-2 | 1.4e-2 | 2.3e-2 | 7.0e-2 | 1.9e-1 | | |

Isotropy spread: 0.81, 1.70, 3.10 fine units = 0.81, 0.57, 0.34 own cells.

Reading:
- Scale consistent: the coarse rule is the same rule with corrections that are one function of distance counted in
  the run's own cells (3 % in the first 3 cells, < 1 % from 4 cells, ~1e-3 by 10), the same at L 1, 3 and 9. The
  coarse runs differ from the averaged fine run exactly by their own lattice correction (fine is near exact).
- Rim: the boundary costs ~1 own cell, so a feature only ~10 coarse cells across (L 9 here) is rim dominated.
- Sizing rule from this: a feature needs >= ~4 coarse cells for < 1 %, ~10 for 1e-3: L0.L <= R_feature / 4 (or /10).
  Philip: proton tests may need L0.L ~ 3000 or even 3e15; the rule says that is fine as long as the smallest structure
  that matters spans >= 4-10 coarse cells, whatever L is.

## Reversible second-order rules, totalistic over 14 neighbours (`fredkin.py`, `fredkin.log`)

s(t+1) = f(number of on neighbours at t) XOR s(t-1), f(0) = 0 (vacuum stays empty): 16 384 rules, reversible for any f.
Box 8^3 x 2 sublattices periodic, 8 random seeds of 5-7 cells (half with s(t-1) = 0, half s(t-1) = s(t)), compact =
<= 48 live cells; filter 256 ticks, then exact recurrence up to translation.

- Compact after 256 ticks: 1632-2560 rules per seed; all recur in place, 0 shifted.
- Every compact rule has f(1) = f(2) = f(3) = 0: any rule that fires at 1-3 neighbours grows past the cap (an
  expanding shell), the rest only flicker in place (periods 1-38, e.g. P 4 / K 30, P 2 / K 14).
- Reading: in this symmetric class, activity either stays put or spreads as a shell; no compact package travels. The
  shell rules (f(1) = 1) are the wave candidates the compactness cap threw away.

## Shell rules (`shells.py`, `shells.log`)

One seed cell, box 40^3 x 2, 14 ticks. All four rules (parity, f at 1, f at 1-2, f at 1-14) share one front: exactly
one hop per tick, front along [100] / [110] / [111] = t / 0.707 t / 0.866 t, i.e. the hop-distance polyhedron (the
counting light cone, relative spread 0.29, no convergence). Rules differ only inside: parity and f-at-1 identical to
t 14 (sparse, 1155 cells), f at 1-2 and 1-14 fill (4400-6700). Parity is linear mod 2: two waves superpose by XOR
(overlap cancels). Open: whether the bulk (not the front) is isotropic once averaged.

## Bulk isotropy behind the shell front (`bulk.py`, `bulk.log`)

Switch-weighted mean radius / t inside 12-degree cones about [100], [110], [111], [210], [321] (and all their
symmetry copies), box 64^3 x 2, t up to 30.

| rule | relative spread t 8 / 16 / 24 / 30 |
|---|---|
| parity (= f at 1 so far) | 0.15 / 0.12 / 0.42 / 0.13 |
| f at 1, 2 | 0.18 / 0.18 / 0.30 / 0.21 |
| f at 1-14 | 0.19 / 0.23 / 0.23 / 0.24 |

The bulk does not round off: [100] stays largest, [110] smallest, the hop-polyhedron order, 12-24 % with no decline
(parity fluctuates, XOR rules are fractal). The totalistic reversible class fails isotropy outright. Known route:
lattice-Boltzmann D3Q15 uses exactly rest + 6 square + 8 hex directions and is isotropic only with unequal weights
(2/9, 1/9, 1/72), so the next class has to treat hex and square neighbours differently.

## Hex/square-weighted reversible rules (`weighted.py`, `weighted.log`)

f(hex count, square count) random tables (63 entries, f(0,0) = 0), 1500 samples, same bulk measure at t 16 (box 40),
best 8 rerun in box 72 to t 34.

- Spread at t 16: best 0.134, 10 % 0.21, median 0.39.
- Best 8 at t 8 / 16 / 24 / 34: 0.09-0.24 / 0.13-0.17 / 0.19-0.30 / 0.21-0.32. None declines; all drift up to ~0.2.

Reading: from a point source, reversible local rules carry the lattice's hop structure outward and no weighting found
rounds it off. A point source excites lattice-scale wavelengths, which are anisotropic in any lattice scheme
(lattice Boltzmann too: isotropy holds for wavelengths >> cell, error ~ (k a)^2). Since light is macro, the fair test
is a long-wavelength packet: speed vs direction for wavelengths of 8, 16, 32 cells, expecting the anisotropy to fall
as (cell / wavelength)^2 if the rule is usable.

## Closed runs, whole-stage initial state (`closed.py`, `closed.log`)

Philip: poking a cell makes no sense (the approach disturbs the background; it presupposes something besides cells).
Closed runs: random initial state at density rho0 over the whole box (both time layers), 24^3 x 2, 600 ticks
burn-in, 256 recorded; per cell: switch rate, shortest period <= 64; activity of surroundings = ball radius 2.

- Every rule and rho0 jumps to ~0.50 switches per cell per tick within 100 ticks and stays there: the reversible
  rules scramble to a featureless maximal-activity state. Exceptions only for sparse starts (f at 5,6, rho0 0.05:
  0.10, 90 % frozen; it is a nearly dead stage).
- Short local cycles (where present) have periods 2 or 4 ticks set by the second-order rule, the same in low- and
  high-activity surroundings: no dependence on context.

Reading: this class has no structured context: no domains, no gradients that persist, no clock-rate variation. A
second-order reversible rule without a conserved count mixes everything. What survives averaging (earlier list) is
conserved counts; a background with persistent structure needs a rule that conserves something (pairs / charge, as in
the dimer and wall runs), so density differences cannot relax away. Next class: reversible and count-conserving
(partitioned / block rules moving marked pairs).

## Very coarse: Kelvin wave vs continuum (`coarse_wave.py`, `coarse_wave.log`)

Philip: be very coarse and see how far we diverge from continuum expectations. Linear wave on the 14-neighbour Kelvin
stencil, exact dispersion, phase speed / c by direction vs cells per wavelength N (time step -> 0; 0.5 similar).

| N | equal weights: anisotropy | mean slow-down | hex 1/6, square 1/12: anisotropy | mean slow-down |
|---|---|---|---|---|
| 2 | 6.1e-2 | 2.0e-1 | 1.9e-2 | 1.9e-1 |
| 3 | 2.9e-2 | 9.2e-2 | 3.5e-3 | 8.7e-2 |
| 4 | 1.7e-2 | 5.3e-2 | 1.1e-3 | 5.0e-2 |
| 8 | 4.3e-3 | 1.3e-2 | 6.6e-5 | 1.3e-2 |
| 16 | 1.1e-3 | 3.4e-3 | 4.1e-6 | 3.2e-3 |
| 64 | 6.7e-5 | 2.1e-4 | 1.6e-8 | 2.0e-4 |

- Isotropy: weights hex : square = 2 : 1 cancel the fourth-order term (moment condition), anisotropy falls as N^-4
  instead of N^-2; 1e-3 at only 4 cells per wavelength.
- Dispersion: the slow-down is ~ (pi/N)^2 / 6 whatever the weights: 5 % at N 4, 1 % at N 9, 2e-4 at N 64; short
  waves are slower, i.e. a coarse lattice makes light chromatic at ~ (cell / lambda)^2.
- So for coarse light: >= 8-10 cells per wavelength for 1 % speed, the 2:1 weights for direction. A divergence that
  does not shrink like this on refinement would be physics, not lattice.

## Periodic slab, bending (`slice.py`, `slice.log`) — preliminary, out of order (travelling photon first)

Substrate axiom (Philip: the substrate is axiomatic): speed = size x rate, imposed as c(x) = 1 - 0.04 sin(2 pi x/512)
across a 512 x 2 x 512 Kelvin slab, periodic along travel, 2:1 weights. Gaussian packet at the steepest point;
energy-centroid drift vs the exact ray at the distance actually travelled.

| beam width | lambda 4 | 6 | 8 | 16 | 32 |
|---|---|---|---|---|---|
| 24 cells: drift / ray | 1.09 | 1.03 | 1.00 | 0.94 | 0.80 |
| 64 cells: drift / ray | 1.05 | 0.99 | 0.97 | 0.95 | 0.92 |
| group speed | 0.87 | 0.94 | 0.96 | 0.98 | 0.97-0.99 |

Bending follows geometric optics within ~5 % only inside a window: short waves err by lattice dispersion
(~ (cell/lambda)^2, group speed 0.87 at lambda 4), long waves by wave optics (lambda/beam) and by the beam averaging the
gradient across its width. Achromatic bending needs scale separation cell << lambda << beam << gradient scale; the
discrepancy at either end is what a coarse model must carry as a correction.

## Evolutionary rule search (`evolve.py`, `evolve_s0.log`)

Philip: instantiate many rulesets and see if any converge (WarGames self-play). Reversible second order,
f(own state, hex count, square count) (126-bit table, f(0,0,0) = 0), closed runs from a whole-box random start at 4 %,
20^3 x 2, 150 ticks burn-in; reject activity < 1e-3 or > 0.2; score = blobs that keep their size for 48 ticks
(0.1 each) + blobs moving >= 4 cells in a consistent direction (1 each); top fifth breed (mutation, crossover).
160 rules x 30 generations, 330 s.

- Movers: 0 in 4800 evaluations. Selection moved the population from scrambling (median activity 0.50) to quiet
  (0.07-0.10) rules within 2 generations, then crawled: best 8 persistent blobs out of 11, all in place.
- Reading: in this family, quiet rules keep structures in place and active ones scramble; nothing travels from
  random starts. The score has no gradient toward motion (a blob either moves 4 cells or scores nothing extra).

## Pairing vacuum with plaquette flips (`plaquette.py`, `plaquette.log`)

Vacuum = perfect pairing on the hex graph (random-weight matching), 12^3 even + 12^3 odd cells, 41 472 four-cell
plaquettes greedily split into 74 classes with no shared cells; one sweep = each class in turn flips every flippable
plaquette (each class update is an involution, so the dynamics is reversible; pair count, charge (no monomers) and
the total pair flux are conserved). Closed runs, 2 vacuum seeds, 512 sweeps; field = pair vector per even cell,
transverse component E_y at k along x.

- Activity: ~1660 flips per sweep (4 % of plaquettes), steady; 1520 of 1728 pairs move off the start; no global
  recurrence in 512 sweeps.
- No wave: E_y(k) decorrelates within ~4 sweeps (autocorrelation 0.19, 0.07, 0.02 at lag 1, 2, 4 for small k; ~0 for
  large k); spectra near white (centroid 0.21-0.26 vs white 0.25), mild low-frequency excess only at small k
  (diffusive-like), no peak, so no omega(k), no speed. Same for both seeds.
- Reading: flip-whenever-flippable is a classical Coulomb-phase dynamics, and classical dimer dynamics is known to be
  diffusive; the dimer photon exists in the quantum (resonating) model, where each plaquette carries a conjugate
  phase. The missing ingredient is that second variable: a per-plaquette phase count (position on a 4-step cycle, the
  checkerboard's i), with flips gated by it, so a flip stores and passes on a phase instead of happening at once.

## Plaquette flips with a phase count (`phase.py`, `phase.log`)

Each plaquette gets a phase 0-3. Step A: in each class, a flippable plaquette flips when its phase equals the gate
(involution, phase untouched). Step B: phase += F(pairing) mod 4 (shear, invertible). Both steps invertible, so the
rule is reversible. F = own orientation s (+1 / -1 / 0 not flippable), sum of s over the ~142 plaquettes sharing a
cell, or both; gate 1 or 2. n 10, 512 sweeps.

- Memory: the phase slows the field (autocorrelation at lag 1 0.57-0.73 vs 0.19 without; at lag 4 up to 0.33 with
  neighbour coupling).
- No wave in any variant: the strongest frequency is always among the lowest bins (holding 1-4 % of power), f/k
  scatters 0.004-0.09 with no constant; decay at lag 4 barely depends on k (0.32 -> 0.16), so not diffusive either.
- Reading: the phase adds memory but the coupling is wrong. Summing s over every plaquette that shares a cell, mod 4,
  is nearly random. A wave needs the lattice-gauge structure: phase advanced by the oriented curl of the pairing
  around the plaquette (signs set by orientation, coupling only through shared bonds), and flips whose direction
  follows the phase's sign. The directional flip in the simple form is not invertible (two states map to one), so it
  needs the paired leapfrog form (Maxwell / Bialynicki-Birula style).

## Lattice-gauge leapfrog on the pairing (`leapfrog.py`, `bloch.py`, `leapfrog.log`, `bloch.log`)

E on the 8 hex bonds per even cell, B on the 24 four-cell plaquettes per even cell, oriented curl C (plaquette x
bond). Leapfrog B -= dt C E, E += dt C^T B (reversible shears; div E conserved).

Bloch spectrum of C^H C (`bloch.py`), omega per bond-mode, k in 1/cell:

| k | [100] | [110] | [111] |
|---|---|---|---|
| 0.05 | 0, 0, 0.061, 0.061, 4.90 x4 | same | same |
| 0.4 | 0, 0, 0.489 x2, 4.88-4.90 | 0.488, 0.489 | 0.488 x2 |
| 1.6 | 1.908 x2, 4.51-4.90 | 1.857, 1.891 | 1.864 x2 |

- Exactly two gapless modes, degenerate (two polarizations), omega/k = 1.2247 = sqrt(3/2) in all three directions to
  1e-3 up to k 0.4 (lambda ~ 16 cells); splitting / anisotropy only near k ~ 1.6 (lambda ~ 4 cells). The 24-plaquette
  Kelvin curl supports a photon: one speed, isotropic, two polarizations, no tuning.
- Two zero modes per cell (static: Gauss / gradient), four gapped modes at omega = sqrt(24) = 4.90, flat in k: a
  massive, non-propagating band.
- Counts: max eigenvalue 24 needs dt < 0.408; the integer step dt = 1 is unstable (real run blows up) and mod 4 /
  mod 2^20 integer runs scramble. A reversible count version still exists: shears with a rounded function stay
  bijective on integers (E += round(C^T B / q^2) with B' = q B), giving dt = 1/q with exact counts; values per bond
  are then integers >> 1, not binary.
- Time-stepping from the dimer vacuum (real, dt 0.25): spectra dominated by the gapped band; the photon branch is not
  cleanly visible without projecting on modes (open).

## Single-period box, integer photon (`single_period.py`, `single_period.log`)

Cube of side lambda (periodic), one photon-branch Bloch mode along x, E and B integers at amplitude 2^20, rounded
reversible leapfrog dt = 1/8 (exact integer shears), 200 periods.

| lambda | omega/k | steps / period | error after 1 period | energy after 200 | in-mode overlap after 200 (max 0.5) |
|---|---|---|---|---|---|
| 4 | 1.194 | 26.8 | 2.8e-2 | 1.00024 | 0.506 |
| 6 | 1.211 | 39.6 | 3.1e-2 | 1.012 | 0.496 |
| 8 | 1.217 | 52.6 | 2.4e-2 | 1.0037 | 0.486 |
| 12 | 1.221 | 78.6 | 1.6e-2 | 1.0004 | 0.493 |
| 16 | 1.223 | 104.7 | 9.1e-3 | 1.00009 | 0.497 |

- Travels losslessly: energy held to 1e-4-1e-2 (leapfrog's oscillating modified energy), the field stays in its
  mode for 200 periods (overlap at the real-field maximum 0.5). Speed omega/k -> sqrt(3/2) as lambda grows, lattice
  dispersion 2.5 % at 4 cells, 0.15 % at 16.
- (Philip: bit-for-bit needs L = 1, not realistic; criterion = persistence with corrections that shrink on refinement, met here.) No bit-exact return each period: steps per period are not integers (omega dt incommensurate), so the integer
  state never recurs in 200 periods; exact per-period return needs omega dt rational, i.e. tick and period locked.
- K not meaningful here: at amplitude 2^20 nearly every value changes every step (changes per period grow as
  volume x steps), so these are not binary switches. A K test needs small values (binary or few levels), where the
  rounding is the dynamics, not a small error.
