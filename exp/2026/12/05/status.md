# 2026-12-05

## Binary faces, Gauss, time (discussion) and a Kelvin automaton start (automaton/, README has tables)
- Discrete Gauss only makes sense with binary faces; charge = integer count. Kelvin hop-shell boundary faces
  S(R) = 48R^2 + 48R + 14 exactly (1/r^2 is its continuum limit, R=0 gives the cell's 14 faces).
- Hard saturation at E_max acts Born-Infeld-like; ATLAS light-by-light => E_max >~ 1e10 E_S unless the collision
  coefficient is suppressed ~alpha/45pi.
- Time = face switching, no global clock; rule = state machine on previous context.
- Automaton: 0 of 548 868 symmetric count-conserving single-orbit cell moves are order independent. The shared face's
  direction is set by firing order. Next: multi-orbit via constraint search, or put direction in pattern/history/face.
