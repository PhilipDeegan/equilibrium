# 2026-12-07

- photon/ (photon.py): integer photon on the Kelvin pairing. Speed independent of amplitude (2^20 down to 8); mode
  survives to amp ~64 (>= 94 % over 50 periods), fades below as rounding feeds other modes; freezes at amp <= q/2.
  Directions: runs match Bloch to 0.3 %; anisotropy ~0.5 % at lambda 8, ~1e-3 at 16, same (cell/lambda)^2 as the
  dispersion.
- charge/ (antenna.py): cycling monomer pair (pair handoff as current) emits at its cycle frequency; energy ~T^-3.6
  (Larmor T^-4); angular pattern unclear (periodic box, near zone) -> needs sponge + bigger box. Preliminary.
- fig/ (charge/viz.py): dispersion, photon mode, antenna map; antenna shows an on-axis stripe contradicting sin^2 theta -> unresolved.
- charge/big_antenna.py (96^3, sponge): dipole pattern sin^2 theta confirmed (stripe was the periodic box); far-shell
  field ~Larmor at short T (T6->8 3.0 vs 3.16); sponge-absorbed power T^-2.25, unresolved (radius scan next).
- Sponge bug fixed (plaquette damping indexed wrongly). 96^3: power T^-4.03 (Larmor), falloff r^-1.9..-2.0 (inverse
  square emerges); angular pattern equator-peaked but axis ~0.3 of equator + shoulder at the hex cone: open.
- Squareness (azimuth.py): symmetric source 9 % at lambda 7, 3 % at 15 (coarse, ~(cell/lambda)^2); one-path source adds a few % that stays (source shape).
- beam/: circular photon native (turns once per period, |E| const 4e-3); finite beam diffracts as Gaussian-beam theory (1-2 % to z_R; <=5 % low later, likely box clipping); no self-confinement in the linear field.
- receiver/ring.py (IDEALISED point charge with mass): self-field restores it (omega ~ m^-1/2, no spring), rings and decays by radiation (Larmor-like).
- receiver/absorb.py: idealised charge absorbs resonantly at its own (emission) frequency, ~50x, width few %.
- receiver/medium.py (stand-in only; real medium needs atoms, deferred): idealised charge array gives a refractive index: n>1 below charges' resonance, <1 above, n-1 ~ density, two hybrid branches near resonance.
- twoscale/ (Philip: prolong/restrict before the sqrt(24) band): ratio-3 restriction = sum of 27 fine bond fluxes,
  Gauss exact; per-k prolongation (smoothest, charge-free, round trip exact). Photon drift coarse vs fine = pure phase
  lag, dw/w ~ (cell/lambda)^2 (1.4e-3 at lambda 16), prediction matched to ~1 %. Gapped band (disperses, not flat)
  has no smooth fine counterpart (prolongs to fine aliases at ~2.4x omega^2): likely coarse-cell artefact; time test next.
- twoscale/gapped.py: gapped packet stays localised on coarse only; fine image mismatches O(1) within 0.2 period and spreads (0.94 -> ~0.2 within 3 cells): coarse-cell artefact, not a particle candidate.
- compact/: compact (cycle) field: photon survives for flux << pi, strong photon thermalises (no structure). Seeded monopole pair: persistent localised defects (one-cell core), attract and annihilate into radiation at sep <= 4; sep 10 pinned 150. Open: core convergence, pinning, translation.
- compact two-scale: monopole core/motion do NOT converge (core -> one fine cell, refined pair pinned while coarse annihilates): cell-anchored artefact; only 2 pi flux + far field real. Nonlinearity at cell scale cannot give finite structure.
- trap/: regional self-focusing (acts on E only) up to 55 % slowdown: no trapping (wide or one-lambda packets, R lambda/2lambda). Gapless field -> no bound modes; need rotation (whispering gallery, exp lifetime in l) or a gapped context. Next: rotating high-l ring modes.
- trap/ring.py: unsaturated rule collapses (fixed: saturable, finite stretch). Saturable: rotation (l) and well depth both delay escape monotonically (t=10 retention 0.07 -> 0.90) but nothing persists; guessed IC above light line. Next: SCF self-consistent mode.
- trap/scf.py: SCF converges but the long-lived state fills the box (lifetime set by box size, profile spreads to the sponge): no localised rotating mode. Rule class rejected at these parameters; gapped context next (Philip's call on what supplies the gap).
- vortex/: PHARE relaxed spheromak ic_b.npz = compact purely poloidal dipole (toroidal 0.1 %); file has div B ~3x curl (patch artefacts), derivative diagnostics unusable; need raw PHARE time series for the spheromak -> dipole decay.
- vortex/shells.py: six coherent spherical shells in log|B| at r 1.33..4.62, +-40 %, spacing shrinking outward (0.90 -> 0.55); need time series: outgoing shed fronts vs standing vs numerical.
