# Spin inventory: what "spin" is invoked to account for, as reproducibles

Philip 12-08: no vectors / spinors (tools only). Each entry = what is observed (counts, ratios, behaviours), not the
spinor explanation, plus what a DST pattern rule would have to produce. Values from memory: check before quoting.

## A. Two-valuedness and splitting counts
| id | observation | numbers | DST must produce |
|---|---|---|---|
| S1 | Stern-Gerlach (1922): silver atom beam in a field gradient splits into exactly 2 spots, nothing between | 2 | a binary internal state that couples to a field gradient, all-or-nothing |
| S2 | Alkali doublets: Na D lines 589.0 / 589.6 nm | split ~6e-4 relative | each orbital level (l > 0) splits in 2, size ~ alpha^2 x binding |
| S3 | Anomalous Zeeman patterns; Lande g factors | e.g. g_J = 2/3, 4/3 for Na D | line counts/spacings in a field follow the combined count rule |
| S4 | Helium: two separate spectral families (para / ortho He), intercombination lines very weak | 1 vs 3 sublevels | pair configurations split 1 + 3; switching between them strongly suppressed |
| S5 | Positronium forms para : ortho = 1 : 3; para -> 2 photons 125 ps, ortho -> 3 photons 142 ns | 1:3, ~1100 lifetime ratio | as S4, plus photon-number parity rule and lifetime ratio ~1/alpha |
| S6 | Hydrogen 21 cm line (electron-proton relation flip) | 1420.405 MHz | a small split from the relation of the two binary states, ~alpha^2 (m_e/m_p) x binding |
| S7 | Ortho / para H2 molecule 3 : 1 at room T; heat-capacity anomaly (Dennison 1927) | 3:1 | nuclear (proton-pair) configurations count 3 + 1 and convert very slowly |

## B. Magnetic moment
| id | observation | numbers | DST must produce |
|---|---|---|---|
| S8 | Electron g = 2.00231930436...; (g-2)/2 ~ alpha/2pi + ... | 2 + 0.00232 | moment / rotation ratio twice the orbital one, plus a small context correction |
| S9 | Muon g - 2 measured, theory in flux | ~1e-9 level | same rule, mass-scaled |
| S10 | Proton +2.79, neutron -1.91 nuclear magnetons; antineutron +1.91 | ratio ~ -0.68 | moment from internal circulation; a neutral pattern still has one; sign = rotation sense |
| S11 | Einstein-de Haas / Barnett: magnetisation <-> body rotation, g ~ 2 for ferromagnets | g ~ 2 | magnetism of iron is the binary-state kind (S8), not orbital |
| S12 | Ferromagnetism, paramagnetic Curie law ~ S(S+1) | | alignment of many binary states by neighbour relations |

## C. Counting / exclusion / statistics
| id | observation | numbers | DST must produce |
|---|---|---|---|
| S13 | Shell capacities 2, 8, 18, 32 (2 n^2), periodic table | factor 2 | each spatial pattern holds at most 2 (one per binary state) |
| S14 | Degeneracy pressure: white dwarfs (Chandrasekhar ~1.4 M_sun), neutron stars, metal heat capacity ~T | | exclusion acts as pressure (cf. dense Na: core shells as hard volume) |
| S15 | He-4 superfluid at 2.17 K, He-3 only at ~2.5 mK (pairing needed) | ~1000x | composites with an even count of binary-state parts behave collectively, odd ones must pair first |
| S16 | Superconductor flux quantum h/2e | the 2 | carriers are pairs |

## D. Rotation behaviour
| id | observation | numbers | DST must produce |
|---|---|---|---|
| S17 | 720 deg return: neutron interferometry (Rauch 1975, Werner 1975), sign flip at 360 deg | 4 pi | a state cycle that closes after two turns |
| S18 | Larmor precession: NMR / ESR / MRI (proton 42.58 MHz/T) | gamma per particle | the binary state precesses at a rate set by field and its moment |
| S19 | Spin echo (Hahn 1950): dephased precession refocuses | | precession is deterministic per particle (dephasing = context spread, reversible) |
| S20 | Thomas factor 1/2 in spin-orbit splitting | 1/2 | kinematic factor from the orbit's rotation of frames (count-level origin needed) |

## E. Angular-momentum bookkeeping
| id | observation | numbers | DST must produce |
|---|---|---|---|
| S21 | Photon carries +-1 (no 0); circularly polarised light exerts torque (Beth 1936) | +-1 | photon handedness = one unit of rotation (cf. beam/split.py helicity) |
| S22 | Selection rules: dl = +-1, dS = 0 (strongly favoured) | | each emission removes exactly one unit of rotation, binary states rarely flip in emission |
| S23 | Landau-Yang: a spin-1 state cannot go to 2 photons; C-parity photon counts | | photon-number parity tied to pair configuration (S5) |
| S24 | Parity violation: Co-60 beta electrons opposite to nuclear spin (Wu 1957); neutrinos left-handed (Goldhaber 1958) | | the weak process prefers one handedness: the substrate or the decay has a chirality |

## F. Correlation
| id | observation | numbers | DST must produce |
|---|---|---|---|
| S25 | Para-positronium photons polarised perpendicular and correlated (Wu-Shaknov 1950); Bell violations (Aspect 1982; loophole-free 2015) | CHSH up to 2 sqrt 2 | pair relation carried by both photons; correlations beyond local fixed values |

## G. Materials / transport
| id | observation | numbers | DST must produce |
|---|---|---|---|
| S26 | Giant magnetoresistance (Fert, Grunberg 1988), spin Hall effect | | conduction depends on the binary state relative to the medium's alignment |

## Structure of the inventory
- Counting core: S1, S4, S5, S7, S13, S15 (2, 1+3, 2n^2): everything else builds on "binary internal state + pair
  relation that splits 1 + 3".
- Rotation core: S17, S18, S21, S22 (cycle closing in two turns, precession, units of rotation passed to light).
- Moment core: S8, S10, S11 (moment/rotation ratio 2, neutral patterns with moments, sign = sense).
- Context-sensitive (corrections, not mandated): S8 g-2, S9, S6, S20.
- Handedness / correlations: S24, S25 (hardest, last).
