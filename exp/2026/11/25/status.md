# 2026-11-24/25 Kelvin infra merges (moved from agent.md, 2026-12-16)

### Merged 2026-11-24 (damn #67-#72, eq #4-#5)

- damn #67 Kelvin lattice tag `Hierarchy<dim, Lattice>` (`damn/amr/lattice.hpp`, `kelvin::Site`),
  ratio 3 tests, `check_level` (finer patches of whole coarser cells), vtkhdf ratio spacing + CellData.
- damn #69 `core::ExecutionModel`: `mpi_ranks` (0 = no MPI), `usable_threads` (per rank),
  `max_scheduled` (1.2, raise for oversubscription), atomic `threads_used` (starts 1 = main thread),
  `use_threads(n)` -> `ThreadLease` (what's free, maybe 0), `mpi()/threaded()/mpi_only()`;
  `damn::mpi::set_ranks/check`.
- damn #70 `[[maybe_unused]]` (eq's `-W 9 -Werror` builds compile damn's sources).
- damn #71 / plamn #78 / eq #4: CI mkn download via env `CURL_GET` / `PATH_GET` (as phlop).
- damn #72 model-free Kelvin layer: `damn/amr/kelvin/sites.hpp` (keys h-units: cell c -> corner key
  2c, body 2c+1; faces any dim, 3D's 14 in eq's order; `neighbour`; `KeyBox` periodic/bounded),
  `damn/amr/kelvin/site_data.hpp` (`SiteArray<T,dim>`, `SiteField`, `for_each_site_resource`,
  `site_names`), `damn/core/exec/leased_pool.hpp` (`LeasedPool::run(n, fn)`).
- eq #4 continuous clusters over damn (ghost exchange across clusters and MPI), python bindings,
  `-O 3` shared CI extension (no `-march=native` for artifacts).
- eq #5 `inc/eq/core/data/lattice/kelvin/level.hpp`: `kelvin::Level<PatchData>` model-agnostic level 0
  (`make_level`, `allocate`, `exchange`, `for_each_patch`); `continuous/damn_clusters.hpp` is the DST
  model on it (`clusters::Setup{patch_cells, d1, u0, lam0}`, `build/build_periodic/build_box`,
  `step_all`, `for_each_owned`). Tests on `mkn::kul::Tester`.
- mkn #189: prebuilt test uses `-X mkn.with.bin=1` (settings property; `-P` now project-only).

### Merged 2026-11-24 (also)

- **damn #73**: Kelvin between levels as staggered Cartesian grids. At odd ratio r each
  sublattice nests in itself: corner c -> fine r c; body c -> fine r c + (r-1)/2.
  `coincident_fine/coincident_coarse/bracket`, plain `LinearRefine` / `InjectCoarsen` on SiteArray;
  damn's refine time interpolation element-wise for arrays (`detail::interpolate`). Philip: "damn
  doesn't handle the data, it just has to map properly" — models own the arithmetic.

### Merged 2026-11-25

- **damn #77** `kelvin::refined_keys(keys, r)`: a domain's sites on the finer level.
- **eq #6** `kelvin::Levels<PatchData>` (replaces `kelvin::Level`): `levels[ln]` (keys, local,
  data, neighbours), `maps[ln]` (ln to ln+1), `make_levels(keys, exec, Shape{patch_cells, d1,
  max_levels})`, `tagged_boxes` (damn clustering, mpi or serial), `set_finer_level` (decompose_level
  "finest", map reach 6), `allocate/exchange/for_each_patch(l, ln, ...)`, `refine(l, ln, op, region,
  pairs, alpha)`, `coarsen(l, ln, op, pairs)`. DST clusters: `Clusters::levels`, level 0 only.
  Tests: `tst/eq/damn/kelvin_levels_test.hpp` (diffusion + source model, TimeRefinement hooks:
  prepare_step copies u -> u_old, advance refines LevelGhosts at alpha = (t - coarse_t)/coarse_dt,
  synchronize injects then exchanges coarse), `test_kelvin_levels.cpp`, new profile
  `test_kelvin_levels_mpi` (serial refs computed before MPI_Init: damn::mpi::check refuses
  mpi_ranks 0 once MPI is initialised); added to format.yml's tidy compile db.

### Merged 2026-11-25 (later)

- **damn #80** (closes #79) `ParticleData` -> `CellItemData` (`amr/cell_item_data.hpp`,
  `amr/cell_items.hpp`, `namespace cell_items`), `RegridGhosts::items` / `item(name)`. Philip: damn
  must not care about data forms; the contract is "items located by a cell", opaque to damn. Its
  optional bulk hooks (`pack_items`, `unpack_items`, `append_items_from`, `items_appended`) let a
  resource move in its own format: how eq's subtrees will travel.
- **damn #81** `CostModel::item`, `CostMap::counts`, `weigh_by(model, counts)`, `counts_of`
  (were particle/particles/particles_of).
- **damn #82** hdf5 test files named per rank count (`_n<size>`): phlop runs a test on 1 and 2
  ranks at once; shared names raced (test_h5_file failed in CI).
- plamn must follow #80 and #81 (resources.hpp includes/names, `RegridGhosts{.items}`, `counts_of`,
  `.item`, `.counts`); not done, not tracked in an issue.
