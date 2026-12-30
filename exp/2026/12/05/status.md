# 2026-12-05

## Binary faces, Gauss, time (discussion) and a Kelvin automaton start (automaton/, README has tables)
- Discrete Gauss only makes sense with binary faces; charge = integer count. Kelvin hop-shell boundary faces
  S(R) = 48R^2 + 48R + 14 exactly (1/r^2 is its continuum limit, R=0 gives the cell's 14 faces).
- Hard saturation at E_max acts Born-Infeld-like; ATLAS light-by-light => E_max >~ 1e10 E_S unless the collision
  coefficient is suppressed ~alpha/45pi.
- Time = face switching, no global clock; rule = state machine on previous context.
- Automaton: 0 of 548 868 symmetric count-conserving single-orbit cell moves are order independent. The shared face's
  direction is set by firing order. Next: multi-orbit via constraint search, or put direction in pattern/history/face.

# Handover summary (moved from agent.md, 2026-12-16)

## A-4. 2026-12-05 (notes: `exp/2026/12/05/status.md`, `exp/2026/12/05/automaton/README.md`)

- Discussion (memories: project_charge_is_count, project_time_is_face_switching, feedback_entropy_is_context):
  discrete Gauss only makes sense with binary faces; charge = integer count; Kelvin hop-shell boundary faces
  S(R) = 48R^2 + 48R + 14 exactly (1/r^2 is its limit). Hard saturation behaves Born-Infeld-like: ATLAS
  light-by-light needs E_max >~ 1e10 E_S unless the face-collision coefficient is ~alpha/45pi. Time = face
  switching, no global clock; rule = state machine on previous context; reproduce, don't impose.
- `automaton/kelvin_rules.py`: survivor filters (O_h symmetric + count conserving by construction, then one-shot
  order independence, quick then exhaustive). 0 of 548 868 single-orbit cell moves survive: an unsigned shared face
  gets its direction from firing order.
- Next: direction in the pattern (exclusion), in history, or in the face; face (not cell) as update unit; weaker
  (joinable) confluence; multi-orbit rules by constraint search. Philip: compute survivors only, prune first.
