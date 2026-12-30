#ifndef _EQUILIBRIUM_CORE_DATA_LATTICE_CONTINUOUS_ADAPTIVE_LATTICE_HPP_
#define _EQUILIBRIUM_CORE_DATA_LATTICE_CONTINUOUS_ADAPTIVE_LATTICE_HPP_

// Continuous model: cells and faces are anchors sampling a continuum field,
// not the sites of flux transfer. Refinement is better sampling of the same
// field and results must converge under it.
//
// Reference: equilibrium::dst::discrete. Each member names its discrete
// analogue; any deviation from it carries its justification here.
//
// Shared with discrete, unchanged (storage / geometry / config, no dynamics):
//   AdaptiveCellCluster  per-cell and per-face-anchor sample storage
//   build_bcc_sphere/box level-0 anchor positions and neighbour table
//   BoundaryCondition    BC description; how it acts is defined per model
//   TimeStepper          dt rule
//
// Discrete functions with no continuous stub (undecided, discrete-only for now):
//   step_cross, step_cross_all   gated per-face drain+mirror kernel
//   step_boundary_hyper_resistivity*  fix-up keyed on a binary coarse/fine
//                                     boundary-leaf classification
//   defragment, save/load        storage housekeeping; add when needed
//   static diagnostic toggles    they switch discrete junction corrections

#include "eq/core/data/lattice/adaptive_lattice.hpp"

#include "eq/core/data/lattice/cluster.hpp"
#include "eq/core/data/lattice/time_stepper.hpp"
#include "BS_thread_pool.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#include <initializer_list>

namespace equilibrium::dst::continuous {

// a 128-bit integer for the pair step's exact site sums (__extension__: no -pedantic warning)
__extension__ typedef __int128 i128;

using discrete::AdaptiveCellCluster;
using discrete::CellSlab;
using discrete::TimeStepper;

struct not_implemented : std::logic_error {
  explicit not_implemented(std::string const& what, std::string const& ref)
      : std::logic_error("continuous::" + what + " not implemented (discrete reference: discrete::" +
                         ref + ")") {}
};

// Anchor operators of equilibrium/substrate/continuous.py, level 0 (uniform
// L = h, the hex-neighbour distance). Hop vectors in units of h: hex faces
// |d| = 1, square faces |d| = 2/sqrt3.
namespace anchor {

constexpr std::size_t NF = CellSlab::NF;
using discrete::bcc::mirror_face;
using FaceW = std::array<double, NF>;

// Face weights W_k of the anchor sampling phi_k = W_k A.d_k (per leg: step's
// u sector is DEC with Hodge star *1 ~ W^2). The continuous model approximates
// the discrete lattice's long-wave limit, so its coarse-cell error is pure
// discretisation error; its Kelvin cells are there to avoid a preferred axis.
//   iso       sqrt2 : 1 -> star 2:1, the only hex:square ratio whose 2nd-order
//             error is direction independent in both the u and the transverse
//             sector (exp/2026/09/28/hodge_star, tst/substrate/test_hodge_star.py)
//   discrete  discrete::bcc::face_weight, sqrt3 : 1 -> star 3:1 (Kelvin
//             geometry, since 2026-09-28): step() == discrete step (plumbing)
//   legacy    3 : 1 -> star 9:1, both models before 2026-09-28 (old runs)
enum class Weights { iso, discrete, legacy };
inline FaceW face_weights(Weights w) {
  FaceW r{};
  for (std::size_t k = 0; k < NF; ++k)
    r[k] = w == Weights::discrete ? discrete::bcc::face_weight[k]
           : w == Weights::legacy ? (k < 8 ? 3.0 : 1.0)
                                  : (k < 8 ? std::sqrt(2.0) : 1.0);
  return r;
}

inline std::array<std::array<double, 3>, NF> const& hops() {
  static auto const d = [] {
    std::array<std::array<double, 3>, NF> r{};
    for (std::size_t k = 0; k < NF; ++k) {
      auto const s = k < 8 ? 1.0 : 2.0 / std::sqrt(3.0);
      for (std::size_t e = 0; e < 3; ++e) r[k][e] = s * discrete::bcc::face_dirs[k][e];
    }
    return r;
  }();
  return d;
}

// C0SQ = 1/2 sum_k W_k^2 d_kx^2 (= c^2): 4 (iso), 16/3 (discrete), 40/3 (legacy).
inline double c0sq(FaceW const& w) {
  double s = 0.0;
  for (std::size_t k = 0; k < NF; ++k) s += w[k] * w[k] * hops()[k][0] * hops()[k][0];
  return 0.5 * s;
}

// Delaunay triangles of the BCC lattice as templates based at a cell:
// i -k-> n -m-> l with d_s = d_k + d_m, s the +x/+y/+z square hop, so each
// triangle is counted once (12 per cell, all hex-hex-square).
struct Tri {
  std::uint8_t s, k, m;
};
inline std::array<Tri, 12> const& tris() {
  static auto const t = [] {
    std::array<Tri, 12> r{};
    std::size_t n = 0;
    auto const& d = hops();
    for (std::uint8_t s : {9, 11, 13})
      for (std::uint8_t k = 0; k < 8; ++k)
        for (std::uint8_t m = 0; m < 8; ++m) {
          bool eq = true;
          for (std::size_t e = 0; e < 3; ++e) eq = eq && std::abs(d[k][e] + d[m][e] - d[s][e]) < 1e-12;
          if (eq) r.at(n++) = {s, k, m};
        }
    if (n != 12) throw std::logic_error("continuous::anchor::tris: expected 12 triangle templates");
    return r;
  }();
  return t;
}

// Moore-Penrose inverse of a symmetric PSD 3x3 (cyclic Jacobi), eigenvalues
// below 1e-30 * max treated as zero (numpy pinv's rcond=1e-15 on singular values).
inline std::array<std::array<double, 3>, 3> pinv_sym3(std::array<std::array<double, 3>, 3> a) {
  std::array<std::array<double, 3>, 3> v{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};
  for (int sweep = 0; sweep < 50; ++sweep) {
    double off = std::abs(a[0][1]) + std::abs(a[0][2]) + std::abs(a[1][2]);
    if (off < 1e-300) break;
    for (int p = 0; p < 2; ++p)
      for (int q = p + 1; q < 3; ++q) {
        if (a[p][q] == 0.0) continue;
        double const th = 0.5 * (a[q][q] - a[p][p]) / a[p][q];
        double const t  = std::copysign(1.0, th) / (std::abs(th) + std::sqrt(th * th + 1.0));
        double const c = 1.0 / std::sqrt(t * t + 1.0), s = t * c;
        for (int r = 0; r < 3; ++r) {
          double const arp = a[r][p], arq = a[r][q];
          a[r][p] = c * arp - s * arq;
          a[r][q] = s * arp + c * arq;
        }
        for (int r = 0; r < 3; ++r) {
          double const apr = a[p][r], aqr = a[q][r];
          a[p][r] = c * apr - s * aqr;
          a[q][r] = s * apr + c * aqr;
        }
        for (int r = 0; r < 3; ++r) {
          double const vrp = v[r][p], vrq = v[r][q];
          v[r][p] = c * vrp - s * vrq;
          v[r][q] = s * vrp + c * vrq;
        }
      }
  }
  double lmax = std::max({a[0][0], a[1][1], a[2][2]});
  std::array<std::array<double, 3>, 3> out{};
  for (int m = 0; m < 3; ++m) {
    if (!(a[m][m] > 1e-30 * lmax)) continue;
    double const inv = 1.0 / a[m][m];
    for (int r = 0; r < 3; ++r)
      for (int c = 0; c < 3; ++c) out[r][c] += v[r][m] * inv * v[c][m];
  }
  return out;
}

// Per-leaf state of the continuous model, indexed by leaf position j. The
// reconstruction operators depend only on which faces are present, so they are
// stored once per face-presence pattern (every interior cell shares one).
struct ClusterAnchors {
  double h = 0.0;
  FaceW w{};                      // face weights (set by build)
  double c0sq = 0.0;              // c^2 = C0SQ(w)
  std::vector<std::int32_t> nbj;  // L*NF, leaf index of face-k neighbour, -1 = none
  std::vector<std::uint16_t> op;  // L, operator index of leaf j
  std::vector<double> P;          // n_op*3*NF, pinv(D) over present faces (A from phi/W)
  std::vector<double> Pw;         // n_op*3*NF, pinv(diag(W) D): Euclidean adjoint of sampling
  std::vector<double> e;          // NF*L face-major, EXPERIMENTAL E at the anchors
  std::vector<double> tri;        // L*12, *2 x circulation per triangle template (DEC curl)
  std::vector<double> cart;       // L*12*3, per-triangle edge contributions (cartan_transport)
  std::vector<double> cref, cph0, cmid, cd;  // NF*L scratch (step_cartan)
  std::vector<double> gcap;                   // L, G'(S_j) of the cell capacity (set_cell_capacity)
  std::vector<double> sig;                    // L scratch, sigma of each leaf (step, no medium)
  // W_k sigma_f / (h n_f) at the face anchors, NF*L face-major; empty = no
  // medium (sigma_f from lam, n_f = 1).
  std::vector<double> coef;
  std::vector<double> fsig;  // sigma_f at the face anchors, NF*L face-major (set with coef)
  std::vector<double> hold;  // L, per-leaf hold kappa of the Cartan vorticity (set_cartan_hold); empty = off
  std::vector<double> omb;   // L*12 scratch: raw triangle loop sums (NaN = no triangle), with hold
  std::vector<double> A, B;  // L*3 scratch

  // Two-component BCC walk (equilibrium/substrate/walk.py): 8 reals per leaf, L and R halves of two pairs each,
  // leaf-major (L[4 j + r]); L1 / R1 the second buffer. AL / AR: the 8 hops' real 4x4 (row-major), kL / kR the face
  // of each hop (L gathers from x + h, R from x - h). Cleared by build.
  struct Walk {
    bool set = false;
    std::array<double, 8 * 16> AL{}, AR{};
    std::array<std::int32_t, 8> kL{}, kR{};
    double n = 1.0, m = 0.0, g = 0.0, mu = 0.0;
    std::array<double, 4> bgL{}, bgR{};  // background at t = 0; at t: every pair turned by -mu t
    std::int64_t t = 0;
    bool parity = false;  // odd t: L and R exchange AL / AR (parity image tick)
    double beta = 0.0, om0 = 0.0, rho0 = 1.0;  // local clock sigma = 1 + beta (rho0 - rho1) / rho0 (0 = off)
    std::vector<double> L, R, L1, R1, f;  // f: per-leaf sponge factor (empty = none)
  } walk;

  struct Pair {
    bool set = false;
    double ceil = 0.0, Qd = 1.0, e0 = 0.0, rr = 0.0;
    std::int64_t S = 100, Qi = 1, Mq = 1, iD = 0, iC = 0;
    bool kc = false;
    std::int64_t wF = 0, wG = 0;
    // banked creation (bq > 0): each site banks Mq x 4 (wF F^2 + wG G^2) a step; every Q4 = bq x 4
    // ceil^4 banked takes one pair quantum's energy e0 / Mq out of the site's p (graded onset in
    // place of the invariant clip; the mean is independent of Mq, its granularity 1 / Mq)
    std::int64_t bq = 0;
    i128 Q4 = 0;
    std::vector<i128> bank;
    // the take (bq > 0): a site's spent quanta become a debt in energy x Mq (one quantum: e0 = 4
    // iC), paid in whole p steps (2 toward zero) on its 14 link ends, largest first, when the debt
    // covers a step; a link asked by both ends takes two steps, each end paying its own. Sign-free,
    // exact: replaces the scale sc / Rs
    std::vector<i128> debt;
    std::vector<std::int8_t> reqF,
        reqB;                      // 7 L: step asked by the link's owner / by its forward neighbour
    std::vector<std::int64_t> nq;  // L, quanta drawn this step
    // bq > 0: a site's pairs are the quanta its bank releases (nq), made at release; their rest
    // energy is owed (ro, energy) and paid from the drawn energy as the debt's steps arrive
    std::vector<double> ro;
    double Qeff = 1.0, band = 0.0;
    double rest = 0.0, lost = 0.0;
    double drawn = 0.0;
    double banked = 0.0;  // quanta the bank spent (sum k): owed energy banked e0 / Mq  // link
                          // energy released by clip or bank (sum of E)
    // screen: sites whose p and C are scaled by damp (0: zeroed) after every step (pair_screen)
    std::vector<std::int32_t> screen;
    std::vector<double> damp;
    // per-link inertia eps / Edn (pair_eps; empty: 1): p += curlT C / (2 W eps), energy eps W p^2
    // -> index sqrt(eps)
    std::vector<std::int64_t> eps;
    // sink (pair_sink): pairs removed at their site as soon as made, their energy counted in sunk
    // (absorption control)
    bool sink = false;
    double sunk = 0.0;
    // force from B on the current (pair_lorentz, 0: off): between two half kicks V turns about B /
    // qB (B from the 36 triangles the site is a vertex of, at n), implicit midpoint (Boris) in
    // exact integers: dV = 2 (2 qB v x B + (v x B) x B) / (4 qB^2 + B^2), v and dV in the kicks'
    // fine unit (V + RV / 2 Qi Mq), dV carried in RV like the kicks (no doubles; the floor is the
    // kicks')
    std::int64_t qB = 0;
    std::int64_t Edn = 1;
    std::int64_t created = 0, t = 0;
    std::vector<std::int64_t> p, C, V, ns, Rp, Rc, RV;
    std::vector<std::int64_t> po, Co;  // p at n (bank, centred P) and C at n - 1/2 (turn), per step
    std::vector<double> ms, Re, Rs, sc, pc, rel, F0, F1, g, tmp;
    std::vector<std::int64_t> pcs, ks, Rsi;
  } pair;

  bool medium() const { return !coef.empty(); }
  double const* p(std::size_t j) const { return &P[op[j] * 3 * NF]; }
  double const* pw(std::size_t j) const { return &Pw[op[j] * 3 * NF]; }

  void build(AdaptiveCellCluster& cl, FaceW const& weights) {
    auto const L = cl.leaf_indices.size();
    h = L ? cl[cl.leaf_indices[0]].L : 0.0;
    w    = weights;
    c0sq = anchor::c0sq(w);
    nbj.assign(L * NF, -1);
    op.assign(L, 0);
    P.clear();
    Pw.clear();
    e.assign(NF * L, 0.0);
    coef.clear();
    fsig.clear();
    hold.clear();
    tri.clear();
    A.assign(L * 3, 0.0);
    B.assign(L * 3, 0.0);
    walk = Walk{};
    pair = Pair{};
    std::unordered_map<std::uint16_t, std::uint16_t> ops;
    auto const& d = hops();
    for (std::size_t j = 0; j < L; ++j) {
      auto const cell = cl[cl.leaf_indices[j]];
      std::uint16_t mask = 0;
      for (std::size_t k = 0; k < NF; ++k) {
        auto const g = cell.nb[k];
        if (g < 0) continue;
        nbj[j * NF + k] = cl.g_to_j[g];
        mask |= std::uint16_t(1u << k);
      }
      auto const [it, fresh] = ops.try_emplace(mask, static_cast<std::uint16_t>(ops.size()));
      op[j] = it->second;
      if (!fresh) continue;
      std::array<std::array<double, 3>, 3> M{}, Mw{};
      for (std::size_t k = 0; k < NF; ++k) {
        if (!(mask & (1u << k))) continue;
        auto const w2 = w[k] * w[k];
        for (int r = 0; r < 3; ++r)
          for (int c = 0; c < 3; ++c) {
            M[r][c] += d[k][r] * d[k][c];
            Mw[r][c] += w2 * d[k][r] * d[k][c];
          }
      }
      auto const Mi = pinv_sym3(M), Mwi = pinv_sym3(Mw);
      auto const o = P.size();
      P.resize(o + 3 * NF, 0.0);
      Pw.resize(o + 3 * NF, 0.0);
      for (std::size_t k = 0; k < NF; ++k) {
        if (!(mask & (1u << k))) continue;
        for (int r = 0; r < 3; ++r) {
          double pp = 0.0, pwr = 0.0;
          for (int c = 0; c < 3; ++c) {
            pp += Mi[r][c] * d[k][c];
            pwr += Mwi[r][c] * d[k][c];
          }
          P[o + r * NF + k]  = pp;
          Pw[o + r * NF + k] = pwr * w[k];
        }
      }
    }
  }
};
}  // namespace anchor

struct AdaptiveLattice {
  std::vector<AdaptiveCellCluster> clusters;

  AdaptiveLattice() { clusters.emplace_back(); }
  AdaptiveLattice(AdaptiveLattice const&) = delete;
  AdaptiveLattice& operator=(AdaptiveLattice const&) = delete;
  AdaptiveLattice(AdaptiveLattice&&) = default;
  AdaptiveLattice& operator=(AdaptiveLattice&&) = default;

  // discrete: set_n_threads. Same pool.
  void set_n_threads(std::size_t n) {
    n_threads_ = n;
    if (n <= 1)
      pool_.reset();
    else
      pool_ = std::make_unique<BS::thread_pool<>>(n);
  }
  std::size_t n_threads() const { return n_threads_; }

  anchor::ClusterAnchors& anchors(AdaptiveCellCluster& cl) {
    auto const i = static_cast<std::size_t>(&cl - clusters.data());
    if (i >= anchors_.size() || anchors_[i].nbj.size() != cl.leaf_indices.size() * anchor::NF)
      throw std::logic_error("continuous: rebuild the cluster before stepping");
    auto& an = anchors_[i];
    for (auto const g : cl.leaf_indices)
      if (cl[g].L != an.h) throw std::logic_error("continuous: coarse cells need uniform L (set a medium with set_face_medium)");
    return an;
  }

  // discrete: rebuild_leaf_indices. Same leaf list, g_to_j, temp buffers and
  // boundary-leaf partition. Deviation: no rebuild_amr_corrections /
  // face_multiplicity / ancestor_group_multiplicity / sibling_groups /
  // resolve_stale_external_proxies -- those are discrete junction flux
  // bookkeeping; refinement here must come from continuum prolong/restrict.
  // Until those exist a refined cluster is rejected.
  void rebuild_leaf_indices(AdaptiveCellCluster& cluster) {
    cluster.leaf_indices.clear();
    cluster.n_non_leaf_cells = 0;
    for (std::size_t s = 0; s < cluster.n_slabs(); ++s) {
      auto& slab = cluster.slab(s);
      for (std::size_t i = 0; i < CellSlab::CAPACITY; ++i) {
        if (slab.parent[i] == -2) continue;
        if (slab.n_children[i] == 0)
          cluster.leaf_indices.push_back(AdaptiveCellCluster::global(s, i));
        else
          ++cluster.n_non_leaf_cells;
      }
    }
    if (cluster.n_non_leaf_cells)
      throw not_implemented("rebuild_leaf_indices on a refined cluster",
                            "rebuild_leaf_indices");
    auto const L = cluster.leaf_indices.size();
    cluster.g_max = L ? *std::max_element(cluster.leaf_indices.begin(), cluster.leaf_indices.end())
                      : -1;
    cluster.g_to_j.assign(static_cast<std::size_t>(cluster.g_max + 1), -1);
    for (std::size_t j = 0; j < L; ++j)
      cluster.g_to_j[cluster.leaf_indices[j]] = static_cast<std::int32_t>(j);
    // discrete step scratch (the shared builders allocate it); unused here
    std::vector<double>().swap(cluster.temp_du);
    std::vector<double>().swap(cluster.temp_phi);
    std::vector<double>().swap(cluster.temp_phi_mirror);
    constexpr double NaN = std::numeric_limits<double>::quiet_NaN();
    cluster.criterion_min.resize(L, NaN);
    cluster.criterion_max.resize(L, NaN);
    cluster.boundary_leaf_positions.clear();
    for (std::size_t j = 0; j < L; ++j) {
      auto cell = cluster[cluster.leaf_indices[j]];
      for (std::size_t k = 0; k < CellSlab::NF; ++k) {
        if (cell.nb[k] < 0) {
          cluster.boundary_leaf_positions.push_back(j);
          break;
        }
      }
    }
    auto const i = static_cast<std::size_t>(&cluster - clusters.data());
    if (anchors_.size() <= i) anchors_.resize(clusters.size());
    anchors_[i].build(cluster, anchor::face_weights(weights_));
  }

  // Face weights (anchor::Weights). Rebuilds the anchors of every cluster
  // already built, which clears their E and face medium.
  void set_weights(anchor::Weights w) {
    weights_ = w;
    for (std::size_t i = 0; i < anchors_.size() && i < clusters.size(); ++i)
      if (!anchors_[i].nbj.empty()) anchors_[i].build(clusters[i], anchor::face_weights(w));
  }
  anchor::Weights weights() const { return weights_; }
  double C0SQ() const { return anchor::c0sq(anchor::face_weights(weights_)); }

  void rebuild_all() {
    for (auto& c : clusters) rebuild_leaf_indices(c);
  }

  // discrete: step. With Weights::discrete, level 0 and no medium this is
  // discrete::step's uniform path (pass 1, _step_pass2_uniform, pass 3); that
  // identity is a plumbing check, not a requirement (the continuous model is
  // continuous at every h; default Weights::iso). Justification: under
  // the anchor mapping phi_k = W_k A(mid_k).d_k it converges at 2nd order to
  // u_t = -sigma C0SQ div A, A_t = -sigma grad u (continuous.py, measured
  // 2026-09-24), i.e. it is already a consistent discretisation of that
  // continuum system -- the E = 0 sector. Face coefficient W sigma_f / (h n_f),
  // the same in both passes (phi is one antisymmetric DOF per face).
  // sigma_f, n_f are the medium at the face anchor (set_face_medium); the
  // coarse cells' own size h stays uniform -- the medium is not a property of
  // the sampling. Unset: sigma_f = midpoint interpolation of the anchor
  // samples 1/(1+lam), n_f = 1 (= discrete). Other deviations: no AMR
  // corrections (level 0 only) and no face BCs (ghost/fn/remote/outflow are
  // discrete ghost-face operations; the continuum boundary is undecided) --
  // throws. The volumetric sponge (step_sponge: vol_rate / vol_damp) is allowed.
  void step(AdaptiveCellCluster& cl, TimeStepper const& ts) {
    EQ_SCOPE("equilibrium::dst::continuous::AdaptiveLattice::step");
    step_u(cl, ts);
    step_phi(cl, ts);
  }

  // step's two halves: u from phi, then phi from the new u. Clusters whose faces reach each other's
  // sites exchange u between them (continuous/damn_clusters.hpp)
  void step_u(AdaptiveCellCluster& cl, TimeStepper const& ts) {
    _require_no_face_bc(cl, "step");
    auto& an = anchors(cl);
    if (an.medium())
      for (auto const g : cl.leaf_indices)
        if (cl[g].lam != 0.0) throw std::logic_error("continuous::step: lam must be 0 with a face medium");
    auto const L = cl.leaf_indices.size();
    // pass 2 reads only u, so phi is updated in place (discrete's pass 3 fused)
    double const* g = nullptr;
    if (cap_S_ > 0.0) _cap_g(cl, an, nullptr), g = an.gcap.data();
    if (!an.medium()) {
      an.sig.resize(L);
      _par(L, [&](std::size_t b, std::size_t e) {
        for (std::size_t j = b; j < e; ++j) an.sig[j] = cl[cl.leaf_indices[j]].sigma();
      });
    }
    _par(L, [&](std::size_t b, std::size_t e) {
      EQ_SCOPE("equilibrium::dst::continuous::AdaptiveLattice::_pass1", time, perf_light);
      _pass1(cl, an, ts, b, e, g);
    });
  }

  void step_phi(AdaptiveCellCluster& cl, TimeStepper const& ts) {
    auto& an = anchors(cl);
    _par(cl.leaf_indices.size(), [&](std::size_t b, std::size_t e) {
      EQ_SCOPE("equilibrium::dst::continuous::AdaptiveLattice::_pass2", time, perf_light);
      _pass2(cl, an, ts, b, e);
    });
  }

  // No discrete analogue. dsig, dn: NF*L face-major deviations of sigma and
  // n = L/h at the face anchors, from a continuum field sampled there. Both
  // sides of a face are one anchor: they must agree (to round-off of the
  // midpoint evaluation) and are then stored as one value. Cleared by rebuild.
  void set_face_medium(AdaptiveCellCluster& cl, double const* dsig, double const* dn) {
    auto& an = anchors(cl);
    auto const L = cl.leaf_indices.size(), NF = anchor::NF;
    auto const inv_h = 1.0 / an.h;
    std::vector<double> coef(NF * L, 0.0), fsig(NF * L, 1.0);
    for (std::size_t j = 0; j < L; ++j)
      for (std::size_t k = 0; k < NF; ++k) {
        auto const n = an.nbj[j * NF + k];
        if (n < 0 || static_cast<std::size_t>(n) < j) continue;
        auto const f = k * L + j, m = anchor::mirror_face[k] * L + static_cast<std::size_t>(n);
        for (auto const* v : {dsig, dn})
          if (std::abs(v[f] - v[m]) > 1e-12 * (1.0 + std::abs(v[f])))
            throw std::runtime_error("set_face_medium: face anchor values differ across the face");
        coef[f] = coef[m] = (1.0 + dsig[f]) / (1.0 + dn[f]) * an.w[k] * inv_h;
        fsig[f] = fsig[m] = 1.0 + dsig[f];
      }
    an.coef = std::move(coef);
    an.fsig = std::move(fsig);
  }
  void clear_face_medium(AdaptiveCellCluster& cl) {
    anchors(cl).coef.clear();
    anchors(cl).fsig.clear();
  }

  void step(AdaptiveCellCluster& cl, double dt) { step(cl, TimeStepper::make_fixed(dt)); }
  void step_all(TimeStepper const& ts) {
    for (auto& c : clusters) step(c, ts);
  }
  void step_all(double dt) { step_all(TimeStepper::make_fixed(dt)); }

  // discrete: step_damped / step_dir_damped / step_pml. Analogue: the same
  // absorbing layers applied to the continuum update.
  void step_damped(AdaptiveCellCluster&, double) {
    throw not_implemented("step_damped", "step_damped");
  }
  void step_dir_damped(AdaptiveCellCluster&, double) {
    throw not_implemented("step_dir_damped", "step_dir_damped");
  }
  void step_pml(AdaptiveCellCluster&, double) { throw not_implemented("step_pml", "step_pml"); }

  // No discrete analogue. EXPERIMENTAL E field at the anchors, port of
  // continuous.AE (numpy, the reference; must agree to round-off):
  //   u_t = -c^2 div A,  A_t = -grad u - E,  E_t = c^2 curl curl A - J
  // curl curl = curl_curl_dec (default, set_curl(Curl::dec)) or the LS
  // reference curl_curl_sym (C0SQ antisym(K^T K phi), set_curl(Curl::ls)). Order: u (old phi), E (old phi), phi
  // (new u, new E). lam must be 0 (sigma placement with E undecided). J: NF*L
  // face-major or nullptr, applied as J_scale * J.
  void step_ae(AdaptiveCellCluster& cl, double dt, double const* J = nullptr, double J_scale = 1.0) {
    EQ_SCOPE("equilibrium::dst::continuous::AdaptiveLattice::step_ae");
    _require_no_face_bc(cl, "step_ae");
    auto& an = anchors(cl);
    auto const L  = cl.leaf_indices.size();
    auto const NF = anchor::NF;
    auto const dl = dt / an.h;
    for (auto const g : cl.leaf_indices)
      if (cl[g].lam != 0.0) throw std::logic_error("continuous::step_ae: lam must be 0");
    if (an.medium()) throw std::logic_error("continuous::step_ae: face medium not supported yet");
    _par(L, [&](std::size_t b, std::size_t e) {
      for (std::size_t j = b; j < e; ++j) {
        auto cell = cl[cl.leaf_indices[j]];
        double acc = 0.0;
        for (std::size_t k = 0; k < NF; ++k)
          if (an.nbj[j * NF + k] >= 0) acc += an.w[k] * cell.phi[k];
        if (!cell.fixed_u) cell.u += -dl * acc;
      }
    });
    bool const dec = curl_ != Curl::ls, geo = curl_ == Curl::dec_geo;
    if (dec)
      _dec_tri(cl, an, nullptr, geo);
    else
      _curl_curl_Q(cl, an, nullptr);
    _par(L, [&](std::size_t b, std::size_t e) {
      for (std::size_t j = b; j < e; ++j)
        for (std::size_t k = 0; k < NF; ++k) {
          auto& ek = an.e[k * L + j];
          if (an.nbj[j * NF + k] < 0) {
            ek = 0.0;
            continue;
          }
          double de = dt * an.c0sq * (dec ? _dec_face(an, j, k, geo) : _curl_curl_face(an, j, k));
          if (J) de -= dt * J_scale * J[k * L + j];
          ek += de;
        }
    });
    _par(L, [&](std::size_t b, std::size_t e) {
      for (std::size_t j = b; j < e; ++j) {
        auto cell = cl[cl.leaf_indices[j]];
        auto const u_i = cell.u;
        for (std::size_t k = 0; k < NF; ++k) {
          auto const n = an.nbj[j * NF + k];
          if (n < 0 || (cell.fixed_phi & (1u << k))) continue;
          auto const u_n = cl[cl.leaf_indices[static_cast<std::size_t>(n)]].u;
          cell.phi[k] += -dl * an.w[k] * (u_n - u_i) - dt * an.e[k * L + j];
        }
      }
    });
  }

  // continuous.curl_curl_sym: out = C0SQ antisym(K^T K phi), NF*L face-major.
  // phi = nullptr reads the cluster's own phi.
  void curl_curl_sym(AdaptiveCellCluster& cl, double const* phi, double* out) {
    auto& an = anchors(cl);
    auto const L = cl.leaf_indices.size();
    _curl_curl_Q(cl, an, phi);
    _par(L, [&](std::size_t b, std::size_t e) {
      for (std::size_t j = b; j < e; ++j)
        for (std::size_t k = 0; k < anchor::NF; ++k)
          out[k * L + j] = an.nbj[j * anchor::NF + k] < 0 ? 0.0 : _curl_curl_face(an, j, k);
    });
  }

  // DEC curl curl on the BCC Delaunay / Kelvin complex, port of
  // continuous.curl_curl_dec: circulation of the edge integrals a = h phi / W
  // around each Delaunay triangle; out = (W/h)^2 antisym(d1^T *2 d1 a) / *1
  // with d1 in the h/W-scaled form, a_c = 2h/sqrt3, *1 = r a_c/8 (hex) :
  // a_c/8 (square), *2 = s/a_c. In a = phi/W the operator is plain DEC times
  // C0SQ, so c_T^2 = C0SQ 4s/(r+1): s = (r+1)/4 gives c_T = c for any r.
  // The output is exactly divergence-free in sum_k (*1_k / W_k) out_k.
  // dec: r = (W_hex/W_sq)^2 (the u sector's own star: 2 iso, 9 discrete), so
  // that is step()'s sum_k W_k (no transverse -> u leak). dec_geo: r = 3,
  // s = 1 (Kelvin geometry of the coarse cell), which matches sum_k W_k only
  // if W_hex/W_sq = sqrt3, so it leaks into u under both Weights. curl(grad)
  // = 0 exactly for both. NF*L face-major.
  enum class Curl { ls, dec, dec_geo };
  void set_curl(Curl c) { curl_ = c; }
  Curl curl() const { return curl_; }

  void curl_curl_dec(AdaptiveCellCluster& cl, double const* phi, double* out, Curl star = Curl::dec) {
    auto& an = anchors(cl);
    auto const L   = cl.leaf_indices.size();
    auto const geo = star == Curl::dec_geo;
    _dec_tri(cl, an, phi, geo);
    _par(L, [&](std::size_t b, std::size_t e) {
      for (std::size_t j = b; j < e; ++j)
        for (std::size_t k = 0; k < anchor::NF; ++k)
          out[k * L + j] = an.nbj[j * anchor::NF + k] < 0 ? 0.0 : _dec_face(an, j, k, geo);
    });
  }

  // continuous.cartan_transport: self-transport -i_v(da) on the Delaunay
  // triangles (exp/2026/10/13/cartan). a = phi / W; per triangle i -k-> n -m->
  // l with loop a1 = a_ik, a2 = a_nm, a3 = -a_is, omega = a1 + a2 + a3: edge k
  // += omega (a2 - a3), edge m at n += omega (a3 - a1), edge s -= omega (a1 -
  // a2); out = 3/4 / (h W_k) antisym(gathered). Antisymmetric per triangle in
  // v = W phi, so sum phi out = 0 exactly; zero on a face whose triangles all
  // have omega = 0. phi = nullptr reads the cluster's own phi. NF*L face-major.
  // set_cartan_sigma(true) with a face medium: each triangle's three
  // contributions scale by the mean sigma_f of its edges (circulation carried
  // slower in slower cells); still antisymmetric per triangle, so sum phi out
  // = 0 is kept.
  // set_cartan_hold(kappa per leaf): context-blended vorticity. Each triangle's
  // loop sum om becomes kh om + (1 - kh) <om>, kh = mean kappa of its three
  // cells, <om> = mean of the same triangle template's om over the cell and its
  // face neighbours (the pattern as read over a cell of reach). A scalar per
  // triangle, so sum dH/dphi . out = 0 is kept; kappa = 1 == off. Cleared by
  // rebuild (exp/2026/10/22/depression/contextual_hold.md).
  // set_cartan_vcap(v > 0): smooth carrier bound, each triangle's terms x
  // 1 / sqrt(1 + <a^2> / v^2) (<a^2> = mean of its three edge a^2); a scalar
  // per triangle as with sigma, so sum phi out = 0 is kept. 0 = off.
  // set_cell_capacity(S_c > 0, p): finite holding capacity. Store per cell
  // S_j = 1/4 sum_k phi_jk^2, energy sum_j G(S_j) with G' = 1 + (S/S_c)^p
  // (G(S) = S + S_c/(p+1) (S/S_c)^(p+1)), so dH/dphi_f = phi_f (G'_j + G'_n)/2.
  // step(): pass 1 drives u by that instead of phi. cartan_transport: the
  // triangle's velocity slot takes b = a (G'_j + G'_n)/2 (dH/da), omega stays
  // the loop sum of a, so sum dH/dphi . out = 0 per triangle. 0 = off (== plain).
  void set_cell_capacity(double S_c, int p = 1) {
    if (p < 1) throw std::invalid_argument("set_cell_capacity: p >= 1");
    cap_S_ = S_c, cap_p_ = p;
  }
  double cell_capacity() const { return cap_S_; }
  void set_cartan_vcap(double v) { cartan_vcap_ = v; }
  double cartan_vcap() const { return cartan_vcap_; }
  void set_cartan_sigma(bool on) { cartan_sigma_ = on; }
  bool cartan_sigma() const { return cartan_sigma_; }
  void set_cartan_hold(AdaptiveCellCluster& cl, double const* kappa) {
    auto& an = anchors(cl);
    if (!kappa) return an.hold.clear();
    an.hold.assign(kappa, kappa + cl.leaf_indices.size());
  }
  void clear_cartan_hold(AdaptiveCellCluster& cl) { anchors(cl).hold.clear(); }

  void cartan_transport(AdaptiveCellCluster& cl, double const* phi, double* out) {
    EQ_SCOPE("equilibrium::dst::continuous::AdaptiveLattice::cartan_transport");
    auto& an = anchors(cl);
    auto const L  = cl.leaf_indices.size();
    auto const NF = anchor::NF;
    an.cart.resize(L * 36);
    bool const hold = !an.hold.empty();
    bool const   sig = cartan_sigma_ && !an.fsig.empty();
    double const iv2 = cartan_vcap_ > 0.0 ? 1.0 / (3.0 * cartan_vcap_ * cartan_vcap_) : 0.0;
    bool const   cap = cap_S_ > 0.0;
    if (cap) _cap_g(cl, an, phi);
    auto const& g = an.gcap;
    auto phi_at = [&](std::size_t j, std::size_t k) {
      return phi ? phi[k * L + j] : cl[cl.leaf_indices[j]].phi[k];
    };
    auto const& w = an.w;
    std::array<double, anchor::NF> iw;
    for (std::size_t k = 0; k < NF; ++k) iw[k] = 1.0 / w[k];
    auto const& tr = anchor::tris();
    if (hold) {
      an.omb.resize(L * 12);
      _par(L, [&](std::size_t b, std::size_t e) {
        for (std::size_t j = b; j < e; ++j)
          for (std::size_t t = 0; t < 12; ++t) {
            auto const [s, k, m] = tr[t];
            auto const n = an.nbj[j * NF + k], l = an.nbj[j * NF + s];
            an.omb[j * 12 + t] = (n >= 0 && l >= 0 && an.nbj[static_cast<std::size_t>(n) * NF + m] == l)
                                     ? phi_at(j, k) * iw[k] + phi_at(static_cast<std::size_t>(n), m) * iw[m] -
                                           phi_at(j, s) * iw[s]
                                     : std::numeric_limits<double>::quiet_NaN();
          }
      });
    }
    _par(L, [&](std::size_t b, std::size_t e) {
      EQ_SCOPE("equilibrium::dst::continuous::AdaptiveLattice::cartan_tri", time, perf_light);
      for (std::size_t j = b; j < e; ++j) {
        EQ_MCA_BEGIN("cartan_tri");
        for (std::size_t t = 0; t < 12; ++t) {
          auto const [s, k, m] = tr[t];
          auto const n = an.nbj[j * NF + k], l = an.nbj[j * NF + s];
          double* c = &an.cart[j * 36 + t * 3];
          c[0] = c[1] = c[2] = 0.0;
          if (n >= 0 && l >= 0 && an.nbj[static_cast<std::size_t>(n) * NF + m] == l) {
            double const a1 = phi_at(j, k) * iw[k], a2 = phi_at(static_cast<std::size_t>(n), m) * iw[m],
                         a3 = -phi_at(j, s) * iw[s];
            double om = a1 + a2 + a3;
            if (hold) {
              double avg = an.omb[j * 12 + t];
              int    cnt = 1;
              for (std::size_t q = 0; q < NF; ++q) {
                auto const g = an.nbj[j * NF + q];
                if (g < 0) continue;
                auto const v = an.omb[static_cast<std::size_t>(g) * 12 + t];
                if (v == v) avg += v, ++cnt;
              }
              double const kh = (an.hold[j] + an.hold[static_cast<std::size_t>(n)] + an.hold[static_cast<std::size_t>(l)]) / 3.0;
              om = kh * om + (1.0 - kh) * avg / cnt;
            }
            if (sig)
              om *= (an.fsig[k * L + j] + an.fsig[m * L + static_cast<std::size_t>(n)] + an.fsig[s * L + j]) / 3.0;
            if (iv2 > 0.0) om /= std::sqrt(1.0 + (a1 * a1 + a2 * a2 + a3 * a3) * iv2);
            double b1 = a1, b2 = a2, b3 = a3;
            if (cap) {
              auto const nn = static_cast<std::size_t>(n), ll = static_cast<std::size_t>(l);
              b1 *= 0.5 * (g[j] + g[nn]), b2 *= 0.5 * (g[nn] + g[ll]), b3 *= 0.5 * (g[j] + g[ll]);
            }
            c[0] = om * (b2 - b3);
            c[1] = om * (b3 - b1);
            c[2] = -om * (b1 - b2);
          }
        }
        EQ_MCA_END("cartan_tri");
      }
    });
    std::array<double, anchor::NF> fcoef;
    for (std::size_t k = 0; k < NF; ++k) fcoef[k] = 0.75 / (an.h * w[k]);
    auto const& ct = _cart_tab();
    _par(L, [&](std::size_t b, std::size_t e) {
      EQ_SCOPE("equilibrium::dst::continuous::AdaptiveLattice::cartan_face", time, perf_light);
      for (std::size_t j = b; j < e; ++j) {
        EQ_MCA_BEGIN("cartan_face");
        for (std::size_t k = 0; k < NF; ++k) {
          auto const n = an.nbj[j * NF + k];
          out[k * L + j] = n < 0 ? 0.0
                                 : fcoef[k] * (_cart_sum(an, ct, k, j) -
                                               _cart_sum(an, ct, anchor::mirror_face[k], static_cast<std::size_t>(n)));
        }
        EQ_MCA_END("cartan_face");
      }
    });
  }

  // No discrete analogue. step() then the transport, implicit midpoint as in
  // exp/2026/10/13/cartan/vill.py: ref = phi before step(), ph0 after, d =
  // T((ref + ph0) / 2), n_iter times d = T((ref + ph0 + a d) / 2), phi = ph0 +
  // a d with a = kappa dt.
  void step_cartan(AdaptiveCellCluster& cl, double dt, double kappa, std::size_t n_iter) {
    EQ_SCOPE("equilibrium::dst::continuous::AdaptiveLattice::step_cartan");
    auto& an = anchors(cl);
    auto const L = cl.leaf_indices.size(), NF = anchor::NF;
    auto load = [&](std::vector<double>& v) {
      v.resize(NF * L);
      _par(L, [&](std::size_t b, std::size_t e) {
        for (std::size_t j = b; j < e; ++j)
          for (std::size_t k = 0; k < NF; ++k) v[k * L + j] = cl[cl.leaf_indices[j]].phi[k];
      });
    };
    load(an.cref);
    step(cl, dt);
    load(an.cph0);
    an.cmid.resize(NF * L), an.cd.assign(NF * L, 0.0);
    double const a = kappa * dt;
    for (std::size_t it = 0; it <= n_iter; ++it) {
      _par(L, [&](std::size_t b, std::size_t e) {
        EQ_MCA_BEGIN("cartan_mid");
        for (std::size_t k = 0; k < NF; ++k)
          for (std::size_t j = b; j < e; ++j) {
            auto const f = k * L + j;
            an.cmid[f] = 0.5 * (an.cref[f] + an.cph0[f] + a * an.cd[f]);
          }
        EQ_MCA_END("cartan_mid");
      });
      cartan_transport(cl, an.cmid.data(), an.cd.data());
    }
    _par(L, [&](std::size_t b, std::size_t e) {
      for (std::size_t j = b; j < e; ++j)
        for (std::size_t k = 0; k < NF; ++k) {
          auto const f = k * L + j;
          cl[cl.leaf_indices[j]].phi[k] = an.cph0[f] + a * an.cd[f];
        }
    });
  }

  // discrete: step_lam. Analogue: continuum lam evolution; the discrete clamp
  // to N_SAGA-1 is a substrate limit and is expected to carry over as a bound.
  void step_lam(AdaptiveCellCluster&, double, double) {
    throw not_implemented("step_lam", "step_lam");
  }

  // No discrete analogue. Two-component BCC walk with a local density turn, level 0 (equilibrium/substrate/walk.py
  // is the reference and must agree to round-off): per leaf
  //   L1 = n sum_h A_h L(x + h) + m J R,  R1 = m J L + n sum_h A_h^T R(x - h)  (AL / AR as given)
  //   every pair turns by -g (|L1|^2 + |R1|^2);  sponge: X = bg(t+1) + (X1 - bg(t+1)) f
  // Missing neighbours read bg(t). parity: odd t uses AR for L and AL for R (parity image tick).
  // Not a continuum anchor rule: it lives on the level-0 cells as they are.
  void set_walk(AdaptiveCellCluster& cl, double const* AL, double const* AR, std::int32_t const* kL,
                std::int32_t const* kR, double n, double m, double g, double const* bgL, double const* bgR,
                double mu) {
    auto& w = anchors(cl).walk;
    auto const L = cl.leaf_indices.size();
    std::copy(AL, AL + 8 * 16, w.AL.begin());
    std::copy(AR, AR + 8 * 16, w.AR.begin());
    for (std::size_t h = 0; h < 8; ++h) {
      if (kL[h] < 0 || kL[h] >= 8 || kR[h] < 0 || kR[h] >= 8)
        throw std::invalid_argument("set_walk: hop faces must be hex faces (0..7)");
      w.kL[h] = kL[h];
      w.kR[h] = kR[h];
    }
    std::copy(bgL, bgL + 4, w.bgL.begin());
    std::copy(bgR, bgR + 4, w.bgR.begin());
    w.n = n, w.m = m, w.g = g, w.mu = mu, w.t = 0, w.beta = 0.0;
    w.L.assign(4 * L, 0.0), w.R.assign(4 * L, 0.0), w.L1.assign(4 * L, 0.0), w.R1.assign(4 * L, 0.0);
    w.f.clear();
    w.set = true;
  }
  anchor::ClusterAnchors::Walk& walk(AdaptiveCellCluster& cl) {
    auto& w = anchors(cl).walk;
    if (!w.set) throw std::logic_error("continuous: set_walk before using the walk");
    return w;
  }
  void set_walk_sponge(AdaptiveCellCluster& cl, double const* f) {
    auto& w = walk(cl);
    w.f.assign(f, f + cl.leaf_indices.size());
  }

  void set_walk_parity(AdaptiveCellCluster& cl, bool parity) { walk(cl).parity = parity; }

  // unused outside TestWalkClock since 10-08 (walk = reified approximation); removal pending
  // local clock (cell.L / L0 as a function of depletion): sigma = 1 + beta (rho0 - rho1) / rho0 per cell after the hop;
  // the on-site rates scale by sigma: an extra mass-coin turn (sigma - 1) om0 (exact rest-frequency shift) and the
  // density turn g sigma rho1. Per-cell rotations keep each cell's norm; sigma is read from rho1, which they preserve.
  // The hop (speed) is not scaled.
  void set_walk_clock(AdaptiveCellCluster& cl, double beta, double om0, double rho0) {
    auto& w = walk(cl);
    if (!(rho0 > 0.0)) throw std::invalid_argument("set_walk_clock: rho0 > 0");
    w.beta = beta, w.om0 = om0, w.rho0 = rho0;
  }

  void step_walk(AdaptiveCellCluster& cl, std::size_t n_steps = 1) {
    auto& an = anchors(cl);
    auto& w  = walk(cl);
    auto const L = cl.leaf_indices.size(), NF = anchor::NF;
    for (std::size_t s = 0; s < n_steps; ++s) {
      bool const swap_ab = w.parity && (w.t % 2 != 0);
      double const* AL = swap_ab ? w.AR.data() : w.AL.data();
      double const* AR = swap_ab ? w.AL.data() : w.AR.data();
      std::array<double, 4> gL0, gR0, gL1, gR1;
      _turn_pairs(w.bgL.data(), w.mu * static_cast<double>(w.t), gL0.data());
      _turn_pairs(w.bgR.data(), w.mu * static_cast<double>(w.t), gR0.data());
      _turn_pairs(w.bgL.data(), w.mu * static_cast<double>(w.t + 1), gL1.data());
      _turn_pairs(w.bgR.data(), w.mu * static_cast<double>(w.t + 1), gR1.data());
      bool const sponge = !w.f.empty();
      _par(L, [&](std::size_t b, std::size_t e) {
        for (std::size_t j = b; j < e; ++j) {
          double Lh[4] = {0, 0, 0, 0}, Rh[4] = {0, 0, 0, 0};
          for (std::size_t h = 0; h < 8; ++h) {
            auto const nl = an.nbj[j * NF + static_cast<std::size_t>(w.kL[h])];
            auto const nr = an.nbj[j * NF + static_cast<std::size_t>(w.kR[h])];
            double const* sl = nl >= 0 ? &w.L[4 * static_cast<std::size_t>(nl)] : gL0.data();
            double const* sr = nr >= 0 ? &w.R[4 * static_cast<std::size_t>(nr)] : gR0.data();
            double const* al = &AL[16 * h];
            double const* ar = &AR[16 * h];
            for (int r = 0; r < 4; ++r) {
              Lh[r] += al[4 * r] * sl[0] + al[4 * r + 1] * sl[1] + al[4 * r + 2] * sl[2] + al[4 * r + 3] * sl[3];
              Rh[r] += ar[4 * r] * sr[0] + ar[4 * r + 1] * sr[1] + ar[4 * r + 2] * sr[2] + ar[4 * r + 3] * sr[3];
            }
          }
          double const* Lj = &w.L[4 * j];
          double const* Rj = &w.R[4 * j];
          double JL[4] = {-Lj[1], Lj[0], -Lj[3], Lj[2]}, JR[4] = {-Rj[1], Rj[0], -Rj[3], Rj[2]};
          double* L1 = &w.L1[4 * j];
          double* R1 = &w.R1[4 * j];
          double rho = 0.0;
          for (int r = 0; r < 4; ++r) {
            L1[r] = w.n * Lh[r] + w.m * JR[r];
            R1[r] = w.m * JL[r] + w.n * Rh[r];
            rho += L1[r] * L1[r] + R1[r] * R1[r];
          }
          double sig = 1.0;
          if (w.beta != 0.0) {
            sig = 1.0 + w.beta * (w.rho0 - rho) / w.rho0;
            double const ph = (sig - 1.0) * w.om0, c = std::cos(ph), sn = std::sin(ph);
            double const JL1[4] = {-L1[1], L1[0], -L1[3], L1[2]}, JR1[4] = {-R1[1], R1[0], -R1[3], R1[2]};
            for (int r = 0; r < 4; ++r) {
              L1[r] = c * L1[r] + sn * JR1[r];
              R1[r] = sn * JL1[r] + c * R1[r];
            }
          }
          double tmp[4];
          _turn_pairs(L1, w.g * sig * rho, tmp);
          std::copy(tmp, tmp + 4, L1);
          _turn_pairs(R1, w.g * sig * rho, tmp);
          std::copy(tmp, tmp + 4, R1);
          if (sponge) {
            auto const f = w.f[j];
            for (int r = 0; r < 4; ++r) {
              L1[r] = gL1[r] + (L1[r] - gL1[r]) * f;
              R1[r] = gR1[r] + (R1[r] - gR1[r]) * f;
            }
          }
        }
      });
      std::swap(w.L, w.L1);
      std::swap(w.R, w.R1);
      ++w.t;
    }
  }

  // discrete: step_sponge, same rule (bc.hpp: u toward target per leaf, one factor per face for
  // both copies), extended to E at the anchors when it has been allocated.
  void step_sponge(AdaptiveCellCluster& cl, double dt = 0.0) {
    if (!cl.bc || !cl.bc->has_sponge()) return;
    if (!cl.bc->vol_rate.empty() && !(dt > 0.0))
      throw std::invalid_argument("continuous::step_sponge: rate sponge needs dt > 0");
    auto& an      = anchors(cl);
    auto const& bc = *cl.bc;
    auto const L  = cl.leaf_indices.size();
    auto const NF = anchor::NF;
    bool const has_e = an.e.size() == NF * L;
    _par(L, [&](std::size_t b, std::size_t e) {
      for (std::size_t j = b; j < e; ++j) {
        auto cell = cl[cl.leaf_indices[j]];
        if (!cell.fixed_u) cell.u = bc.target + (cell.u - bc.target) * bc.sponge_leaf(j, dt);
        for (std::size_t k = 0; k < NF; ++k) {
          auto const f = bc.sponge_face(j, an.nbj[j * NF + k], dt);
          if (!(cell.fixed_phi & (1u << k))) cell.phi[k] *= f;
          if (has_e) an.e[k * L + j] *= f;
        }
      }
    });
  }
  void step_sponge_all(double dt = 0.0) {
    for (auto& c : clusters) step_sponge(c, dt);
  }

  // discrete: split + bcc::wire_split_children. Analogue: children are new
  // anchors sampling the parent's continuum reconstruction (prolong), not an
  // integer division of face flux among external faces.
  bool can_split(AdaptiveCellCluster& cluster, std::int32_t cell_g) {
    return cluster[cell_g].level < cluster.info.max_level;
  }
  std::int32_t split(AdaptiveCellCluster&, std::int32_t) { throw not_implemented("split", "split"); }

  // discrete: coarsen / accumulate_to_parent. Analogue: parent sample is the
  // continuum average of the children's reconstruction (restrict); must be
  // consistent with prolong (discrete's mean-restrict vs n_ext-divide-prolong
  // are not inverses).
  void coarsen(AdaptiveCellCluster&, std::int32_t) { throw not_implemented("coarsen", "coarsen"); }
  void prolong(AdaptiveCellCluster&, std::int32_t) {
    throw not_implemented("prolong", "_prolong_u_gradient_wide / _prolong_phi_generic");
  }
  void restrict_to_parent(AdaptiveCellCluster&, std::int32_t) {
    throw not_implemented("restrict_to_parent", "accumulate_to_parent");
  }

  // discrete: adapt (threshold split/coarsen on max|phi_k|). Analogue: a
  // refinement criterion on the reconstruction's resolution error.
  void adapt(AdaptiveCellCluster&) { throw not_implemented("adapt", "adapt"); }
  void adapt_all() {
    for (auto& c : clusters) adapt(c);
  }

  struct PairGeo {
    static constexpr int FWD[7] = {7, 6, 5, 4, 9, 11, 13};
    static constexpr int LV[7][3] = {{1, 1, 1}, {1, 1, -1}, {1, -1, 1}, {1, -1, -1},
                                     {2, 0, 0}, {0, 2, 0},  {0, 0, 2}};
    static constexpr std::int64_t W[7] = {3, 3, 3, 3, 1, 1, 1};
    static constexpr int NT[12][3] = {{0, -1, 1}, {0, 1, 1},   {0, -1, -1}, {0, 1, -1},
                                      {1, 0, -1}, {-1, 0, -1}, {1, 0, 1},   {-1, 0, 1},
                                      {-1, 1, 0}, {1, 1, 0},   {-1, -1, 0}, {1, -1, 0}};
    static constexpr int LEG_I[12][3] = {{3, 0, 4}, {2, 1, 4}, {1, 2, 4}, {0, 3, 4},
                                         {2, 0, 5}, {3, 1, 5}, {1, 3, 5}, {0, 2, 5},
                                         {1, 0, 6}, {3, 2, 6}, {2, 3, 6}, {0, 1, 6}};
    static constexpr int LEG_F[12][3] = {{-1, 4, -1}, {-1, 5, -1}, {-1, 6, -1},  {-1, 7, -1},
                                         {2, 2, -1},  {3, 3, -1},  {-1, 11, -1}, {-1, 11, -1},
                                         {1, 1, -1},  {3, 3, -1},  {-1, 13, -1}, {-1, 13, -1}};
    static constexpr int LEG_S[12][3] = {{1, 1, -1},  {1, 1, -1},  {1, 1, -1},  {1, 1, -1},
                                         {-1, 1, -1}, {-1, 1, -1}, {1, -1, -1}, {1, -1, -1},
                                         {-1, 1, -1}, {-1, 1, -1}, {1, -1, -1}, {1, -1, -1}};
    // the three sites whose triangle t has this site as a vertex (-1: itself): a site's B from all
    // 36 is centred on it
    static constexpr int VNB[12][3] = {{-1, 3, 8},  {-1, 2, 8},  {-1, 1, 8},  {-1, 0, 8},
                                       {-1, 5, 10}, {-1, 4, 10}, {-1, 1, 10}, {-1, 0, 10},
                                       {-1, 6, 12}, {-1, 4, 12}, {-1, 2, 12}, {-1, 0, 12}};
  };

  static std::int64_t _fdiv(std::int64_t a, std::int64_t b) {
    std::int64_t q = a / b;
    if ((a % b != 0) && ((a < 0) != (b < 0))) --q;
    return q;
  }
  static std::int64_t _carry(std::int64_t x, std::int64_t q, std::int64_t& R) {
    std::int64_t const t = x + R;
    std::int64_t const k = _fdiv(t + _fdiv(q, 2), q);
    R = t - k * q;
    return k;
  }
  static i128 _fdiv128(i128 a, i128 b) {
    i128 q = a / b;
    if ((a % b != 0) && ((a < 0) != (b < 0))) --q;
    return q;
  }
  static std::int64_t _isqrt(i128 n) {
    auto x = static_cast<std::int64_t>(std::sqrt(static_cast<long double>(n)));
    while (static_cast<i128>(x) * x > n) --x;
    while (static_cast<i128>(x + 1) * (x + 1) <= n) ++x;
    return x;
  }
  static std::int32_t _nb(anchor::ClusterAnchors const& an, std::size_t j, int f) {
    return f < 0 ? static_cast<std::int32_t>(j)
                 : an.nbj[j * anchor::NF + static_cast<std::size_t>(f)];
  }
  static int _mir(int f) {
    return f < 0 ? -1 : static_cast<int>(anchor::mirror_face[static_cast<std::size_t>(f)]);
  }

  void set_pair(AdaptiveCellCluster& cl, double ceil, std::int64_t Qd, std::int64_t S, double rf,
                std::int64_t Mq = 1, double band = 0.0, std::uint64_t seed = 0, std::int64_t iD = 0,
                bool kc = false, std::int64_t wF = 0, std::int64_t wG = 0, std::int64_t bq = 0) {
    auto& an = anchors(cl);
    auto const L = cl.leaf_indices.size();
    for (std::size_t j = 0; j < L; ++j)
      for (std::size_t k = 0; k < anchor::NF; ++k)
        if (an.nbj[j * anchor::NF + k] < 0)
          throw std::invalid_argument("set_pair: needs a periodic box (every face present)");
    auto& q = an.pair;
    q = anchor::ClusterAnchors::Pair{};
    if (Mq < 1) throw std::invalid_argument("set_pair: Mq >= 1");
    if (band < 0 || band >= 1) throw std::invalid_argument("set_pair: 0 <= band < 1");
    if (iD < 0 || (iD > 0 && (band > 0 || seed != 0)))
      throw std::invalid_argument("set_pair: integer clip (iD > 0) takes no band or seed");
    q.iD = iD, q.iC = std::llround(ceil);
    if (iD > 0) ceil = static_cast<double>(q.iC);
    q.Mq = Mq, q.band = band, q.Qeff = static_cast<double>(Qd) * static_cast<double>(Mq);
    q.ceil = ceil, q.Qd = static_cast<double>(Qd), q.Qi = Qd, q.S = S, q.e0 = 4.0 * ceil,
    q.rr = rf * 4.0 * ceil;
    q.p.assign(7 * L, 0), q.C.assign(12 * L, 0), q.V.assign(3 * L, 0), q.ns.assign(L, 0);
    q.Rp.assign(7 * L, 0), q.Rc.assign(12 * L, 0), q.RV.assign(3 * L, 0), q.Rs.assign(7 * L, 0.0);
    q.sc.assign(L, 1.0), q.pc.assign(7 * L, 0.0), q.rel.assign(7 * L, 0.0), q.F0.assign(3 * L, 0.0),
        q.F1.assign(3 * L, 0.0);
    q.g.assign(7 * L, 0.0), q.tmp.assign(3 * L, 0.0), q.pcs.assign(7 * L, 0);
    q.ks.assign(L, iD), q.Rsi.assign(7 * L, 0);
    q.kc = kc, q.Re.assign(L, 0.0);
    if (wF < 0 || wG < 0 || (wF + wG > 0 && (iD > 0 || band > 0)))
      throw std::invalid_argument("set_pair: wF, wG >= 0; invariant clip takes no iD or band");
    q.wF = wF, q.wG = wG, q.ms.assign(L, 0.0);
    if (bq < 0 || (bq > 0 && (wF + wG == 0 || ceil < 1 || ceil > 1e9)))
      throw std::invalid_argument(
          "set_pair: bq >= 0; banked creation needs wF + wG > 0 and 1 <= ceil <= 1e9");
    q.bq = bq, q.bank.assign(L, 0), q.nq.assign(L, 0);
    if (bq > 0)
      q.debt.assign(L, 0), q.reqF.assign(7 * L, 0), q.reqB.assign(7 * L, 0), q.ro.assign(L, 0.0);
    if (bq > 0) {
      i128 const c = q.iC;
      q.Q4 = 4 * 36 * 36 * static_cast<i128>(bq) * c * c * c * c;  // the bank's P, B are x 6
    }
    if (seed != 0)
      for (std::size_t a = 0; a < q.Rs.size(); ++a) {
        std::uint64_t z = seed * 0x9E3779B97F4A7C15ull + a * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        z = z ^ (z >> 31);
        q.Rs[a] = 2.0 * static_cast<double>(z >> 11) / 9007199254740992.0 - 1.0;
      }
    q.set = true;
  }
  anchor::ClusterAnchors::Pair& pair(AdaptiveCellCluster& cl) {
    auto& q = anchors(cl).pair;
    if (!q.set) throw std::logic_error("continuous: set_pair before using the pair");
    return q;
  }

  template <typename T>
  void _pair_F(anchor::ClusterAnchors const& an, T const* p, std::size_t j, double* out) const {
    using G = PairGeo;
    double f[3] = {0.0, 0.0, 0.0};
    for (int i = 0; i < 7; ++i) {
      auto const jb = _nb(an, j, _mir(G::FWD[i]));
      double const both = static_cast<double>(p[7 * j + i]) + static_cast<double>(p[7 * jb + i]);
      for (int c = 0; c < 3; ++c) f[c] = f[c] + static_cast<double>(G::W[i] * G::LV[i][c]) * both;
    }
    for (int c = 0; c < 3; ++c) out[c] = f[c];
  }
  // 3 x the site's B: NT C over the 36 triangles the site is a vertex of
  static void _pair_B3(anchor::ClusterAnchors const& an, std::int64_t const* C, std::size_t j,
                       i128* b) {
    using G = PairGeo;
    b[0] = b[1] = b[2] = 0;
    for (int t = 0; t < 12; ++t) {
      i128 ct = 0;
      for (int v = 0; v < 3; ++v)
        ct += C[12 * static_cast<std::size_t>(_nb(an, j, G::VNB[t][v])) +
                static_cast<std::size_t>(t)];
      for (int c = 0; c < 3; ++c) b[c] += G::NT[t][c] * ct;
    }
  }
  std::int64_t _pair_curlT(anchor::ClusterAnchors const& an, std::vector<std::int64_t> const& C,
                           std::size_t j, int i) const {
    using G = PairGeo;
    std::int64_t acc = 0;
    for (int t = 0; t < 12; ++t)
      for (int e = 0; e < 3; ++e)
        if (G::LEG_I[t][e] == i)
          acc += G::LEG_S[t][e] *
                 C[12 * static_cast<std::size_t>(_nb(an, j, _mir(G::LEG_F[t][e]))) + t];
    return acc;
  }
  static double _gq(double Qd, std::int64_t n) {
    return n > 0 ? Qd / static_cast<double>(std::max<std::int64_t>(n, 1)) : 0.0;
  }

  double pair_energy(AdaptiveCellCluster& cl) {
    auto& an = anchors(cl);
    auto& q = pair(cl);
    using G = PairGeo;
    auto const L = cl.leaf_indices.size();
    double e = 0.0;
    for (std::size_t j = 0; j < L; ++j) {
      for (int t = 0; t < 12; ++t)
        e += static_cast<double>(q.C[12 * j + t]) * static_cast<double>(q.C[12 * j + t]);
      for (int i = 0; i < 7; ++i) {
        double const pv = static_cast<double>(q.p[7 * j + i]);
        double const ei = q.eps.empty()
                              ? 1.0
                              : static_cast<double>(q.eps[7 * j + i]) / static_cast<double>(q.Edn);
        e += ei * static_cast<double>(G::W[i]) * pv * pv -
             pv * static_cast<double>(_pair_curlT(an, q.C, j, i)) / 2;
      }
      double F[3];
      _pair_F(an, q.p.data(), j, F);
      double const gq = _gq(q.Qeff, q.ns[j]);
      for (int c = 0; c < 3; ++c) {
        double const v = static_cast<double>(q.V[3 * j + c]) / static_cast<double>(q.S);
        e += gq * v * v + v * F[c];
      }
    }
    return e;
  }
  double pair_kinetic(AdaptiveCellCluster& cl) {
    auto& q = pair(cl);
    double e = 0.0;
    for (std::size_t j = 0; j < q.ns.size(); ++j) {
      double const gq = _gq(q.Qeff, q.ns[j]);
      for (int c = 0; c < 3; ++c) {
        double const v = static_cast<double>(q.V[3 * j + c]) / static_cast<double>(q.S);
        e += gq * v * v;
      }
    }
    return e;
  }

  void step_pair(AdaptiveCellCluster& cl, std::size_t n_steps = 1) {
    auto& an = anchors(cl);
    auto& q = pair(cl);
    using G = PairGeo;
    auto const L = cl.leaf_indices.size();
    std::vector<double> lost(L), rest(L), drew(L), sank(L);
    std::vector<std::int64_t> made(L);
    double const S = static_cast<double>(q.S);
    bool const keepC = q.qB > 0, keepp = q.wF + q.wG > 0;
    if (keepC) q.Co.resize(12 * L);
    if (keepp) q.po.resize(7 * L);
    for (std::size_t step = 0; step < n_steps; ++step) {
      _par(L, [&](std::size_t lo, std::size_t hi) {
        for (std::size_t j = lo; j < hi; ++j)
          for (int t = 0; t < 12; ++t) {
            std::int64_t cp = 0;
            for (int e = 0; e < 3; ++e)
              cp += G::LEG_S[t][e] *
                    q.p[7 * static_cast<std::size_t>(_nb(an, j, G::LEG_F[t][e])) + G::LEG_I[t][e]];
            if (keepC) q.Co[12 * j + t] = q.C[12 * j + t];
            q.C[12 * j + t] += _carry(-cp, 2, q.Rc[12 * j + t]);
          }
      });
      _par(L, [&](std::size_t lo, std::size_t hi) {
        for (std::size_t j = lo; j < hi; ++j) {
          std::int64_t Fi[3] = {0, 0, 0};
          for (int i = 0; i < 7; ++i) {
            auto const jb = static_cast<std::size_t>(_nb(an, j, _mir(G::FWD[i])));
            std::int64_t const both = q.p[7 * j + i] + q.p[7 * jb + i];
            for (int c = 0; c < 3; ++c) Fi[c] += G::W[i] * G::LV[i][c] * both;
          }
          if (q.qB <= 0)
            for (int c = 0; c < 3; ++c)
              q.V[3 * j + c] += _carry(q.S * q.ns[j] * Fi[c], q.Qi * q.Mq, q.RV[3 * j + c]);
          else {
            // Boris: half kick, turn about B, half kick (time-centred; a full kick then a turn
            // drifts)
            for (int c = 0; c < 3; ++c)
              q.V[3 * j + c] += _carry(q.S * q.ns[j] * Fi[c], 2 * q.Qi * q.Mq, q.RV[3 * j + c]);
            {
              // B at the kick's site and time, x 6 (exact): the 36 triangles the site is a vertex
              // of (x 3) at n - 1/2 and n + 1/2 (x 2); Q x 6 to match (the turn is degree 0 in Q,
              // B)
              i128 const U = 2 * static_cast<i128>(q.Qi) * q.Mq, Q = 6 * static_cast<i128>(q.qB);
              i128 b[3], bo[3];
              _pair_B3(an, q.C.data(), j, b);
              _pair_B3(an, q.Co.data(), j, bo);
              for (int c = 0; c < 3; ++c) b[c] += bo[c];
              i128 const B2 = b[0] * b[0] + b[1] * b[1] + b[2] * b[2];
              if (B2 > 0) {
                i128 v[3], vb[3], vbb[3];
                for (int c = 0; c < 3; ++c) v[c] = q.V[3 * j + c] * U + q.RV[3 * j + c];
                auto const cross = [](i128 const* x, i128 const* y, i128* o) {
                  o[0] = x[1] * y[2] - x[2] * y[1];
                  o[1] = x[2] * y[0] - x[0] * y[2];
                  o[2] = x[0] * y[1] - x[1] * y[0];
                };
                cross(v, b, vb);
                cross(vb, b, vbb);
                i128 const D = 4 * Q * Q + B2;
                for (int c = 0; c < 3; ++c) {
                  i128 const N = 2 * (2 * Q * vb[c] + vbb[c]);
                  i128 const t = _fdiv128(N + _fdiv128(D, 2), D) + q.RV[3 * j + c];
                  i128 const k = _fdiv128(t + U / 2, U);
                  q.RV[3 * j + c] = static_cast<std::int64_t>(t - k * U);
                  q.V[3 * j + c] += static_cast<std::int64_t>(k);
                }
              }
            }
            for (int c = 0; c < 3; ++c)
              q.V[3 * j + c] += _carry(q.S * q.ns[j] * Fi[c], 2 * q.Qi * q.Mq, q.RV[3 * j + c]);
          }
        }
      });
      _par(L, [&](std::size_t lo, std::size_t hi) {
        for (std::size_t j = lo; j < hi; ++j)
          for (int i = 0; i < 7; ++i) {
            std::int64_t const gi = _pair_curlT(an, q.C, j, i);
            q.g[7 * j + i] = static_cast<double>(gi);
            auto const jf = static_cast<std::size_t>(_nb(an, j, G::FWD[i]));
            std::int64_t pr = 0;
            for (int c = 0; c < 3; ++c) pr += G::LV[i][c] * (q.V[3 * j + c] + q.V[3 * jf + c]);
            std::int64_t const k =
                q.eps.empty()
                    ? _carry(q.S * gi - 2 * G::W[i] * pr, 4 * G::W[i] * q.S, q.Rp[7 * j + i])
                    : _carry((q.S * gi - 2 * G::W[i] * pr) * q.Edn,
                             4 * G::W[i] * q.S * q.eps[7 * j + i], q.Rp[7 * j + i]);
            if (keepp) q.po[7 * j + i] = q.p[7 * j + i];
            q.p[7 * j + i] += 2 * k;
          }
      });
      _par(L, [&](std::size_t lo, std::size_t hi) {
        for (std::size_t j = lo; j < hi; ++j) {
          double m2 = 0.0;
          for (int i = 0; i < 7; ++i) {
            double const pv = static_cast<double>(q.p[7 * j + i]);
            m2 = m2 + static_cast<double>(G::W[i]) * (pv * pv);
          }
          for (int i = 0; i < 7; ++i) {
            auto const jb = static_cast<std::size_t>(_nb(an, j, _mir(G::FWD[i])));
            double const pv = static_cast<double>(q.p[7 * jb + i]);
            m2 = m2 + static_cast<double>(G::W[i]) * (pv * pv);
          }
          if (q.wF + q.wG > 0) {
            // the site's P and B at one place and one time, both x 6 (exact): P from its 7 links'
            // both ends at n and n + 1 (x 2, centred on C's half step), B from the 36 triangles it
            // is a vertex of (x 3, centred on the site; its own 12 alone sit half a cell forward)
            i128 P[3] = {0, 0, 0}, B[3] = {0, 0, 0};
            for (int i = 0; i < 7; ++i) {
              auto const jb = static_cast<std::size_t>(_nb(an, j, _mir(G::FWD[i])));
              i128 const both =
                  q.p[7 * j + i] + q.p[7 * jb + i] + q.po[7 * j + i] + q.po[7 * jb + i];
              for (int c = 0; c < 3; ++c) P[c] += 3 * G::W[i] * G::LV[i][c] * both;
            }
            _pair_B3(an, q.C.data(), j, B);
            for (int c = 0; c < 3; ++c) B[c] *= 2;
            i128 const P2 = P[0] * P[0] + P[1] * P[1] + P[2] * P[2];
            i128 const B2 = B[0] * B[0] + B[1] * B[1] + B[2] * B[2];
            i128 const PB = P[0] * B[0] + P[1] * B[1] + P[2] * B[2];
            auto const ld = [](i128 v) { return static_cast<long double>(v) / 36; };
            long double const Fv = ld(P2 - 8 * B2) / 2, G2 = 8 * ld(PB) * ld(PB);
            long double const Qv = q.wF * Fv * Fv + q.wG * G2;
            long double const c4 = static_cast<long double>(q.ceil) * q.ceil * q.ceil * q.ceil;
            q.ms[j] = static_cast<double>(std::sqrt(std::sqrt(Qv)));
            if (q.bq > 0) {
              // exact: 4 (wF F^2 + wG G^2) = wF (P^2 - 8 B^2)^2 + 32 wG (P.B)^2 (here x 36^2, as
              // Q4)
              i128 const d = P2 - 8 * B2;
              q.bank[j] += q.Mq * (q.wF * d * d + 32 * q.wG * PB * PB);
              i128 const k = q.bank[j] / q.Q4;
              q.bank[j] -= k * q.Q4;
              q.nq[j] = static_cast<std::int64_t>(k);
              q.debt[j] += k * 4 * static_cast<i128>(q.iC);
              q.sc[j] = 1.0;
              // ask for steps on the 14 link ends, largest link energy first, while the debt covers
              // them
              std::size_t la[14];
              i128 le[14], lc[14];
              for (int e = 0; e < 14; ++e) {
                int const i = e % 7;
                std::size_t const jl =
                    e < 7 ? j : static_cast<std::size_t>(_nb(an, j, _mir(G::FWD[i])));
                std::size_t const a = 7 * jl + static_cast<std::size_t>(i);
                la[e] = a;
                i128 const pv = q.p[a];
                le[e] = G::W[i] * pv * pv;
                i128 const pc = pv > 0 ? pv - 2 : (pv < 0 ? pv + 2 : 0);
                auto const h = static_cast<i128>(std::llround(q.g[a]));
                lc[e] = pv == 0 ? 0 : G::W[i] * (pv * pv - pc * pc) - (pv - pc) * h / 2;
                (e < 7 ? q.reqF : q.reqB)[a] = 0;
              }
              int ord[14];
              for (int e = 0; e < 14; ++e) ord[e] = e;
              std::sort(ord, ord + 14, [&](int x, int y) { return le[x] > le[y]; });
              i128 left = q.debt[j];
              for (int o = 0; o < 14; ++o) {
                int const e = ord[o];
                i128 const c = q.Mq * lc[e];
                if (lc[e] <= 0 || c > left) continue;
                (e < 7 ? q.reqF : q.reqB)[la[e]] = 1;
                left -= c;
              }
              continue;
            }
            if (Qv <= c4) {
              q.sc[j] = 1.0;
              continue;
            }
            long double const a = q.wF * ld(P2) * ld(P2) / 4;
            long double const b = -2 * q.wF * ld(P2) * ld(B2) + 8 * q.wG * ld(PB) * ld(PB);
            long double const c0 = 16 * q.wF * ld(B2) * ld(B2) - c4;
            long double u = 0;
            if (a > 0) {
              long double const disc = b * b - 4 * a * c0;
              u = disc >= 0 ? (-b + std::sqrt(disc)) / (2 * a) : -b / (2 * a);
            } else if (b > 0) {
              u = -c0 / b;
            }
            q.sc[j] = static_cast<double>(std::sqrt(std::clamp<long double>(u, 0, 1)));
            continue;
          }
          if (q.iD > 0) {
            i128 mi = 0;
            for (int i = 0; i < 7; ++i) {
              auto const jb = static_cast<std::size_t>(_nb(an, j, _mir(G::FWD[i])));
              i128 const a = q.p[7 * j + i], b = q.p[7 * jb + i];
              mi += static_cast<i128>(G::W[i]) * (a * a + b * b);
            }
            i128 const cc = static_cast<i128>(32) * q.iC * q.iC;
            q.ks[j] = mi > cc ? _isqrt(cc * q.iD * q.iD / mi) : q.iD;
            continue;
          }
          double const Ms = std::sqrt(m2 / 32);
          if (q.band <= 0.0) {
            q.sc[j] = Ms > q.ceil ? q.ceil / std::max(Ms, 1.0) : 1.0;
          } else {
            double const x = Ms / q.ceil, lo = 1.0 - q.band / 2, hi = 1.0 + q.band / 2;
            double const d = x - lo;
            q.sc[j] = x >= hi ? 1.0 / x : (x > lo ? (x - d * d / (2 * q.band)) / x : 1.0);
          }
        }
      });
      _par(L, [&](std::size_t lo, std::size_t hi) {
        for (std::size_t j = lo; j < hi; ++j)
          for (int i = 0; i < 7; ++i) {
            auto const jf = static_cast<std::size_t>(_nb(an, j, G::FWD[i]));
            std::size_t const a = 7 * j + static_cast<std::size_t>(i);
            double const pv = static_cast<double>(q.p[a]);
            if (q.bq > 0) {
              std::int64_t const n = q.reqF[a] + q.reqB[a];
              std::int64_t const m = std::min<std::int64_t>(n, std::abs(q.p[a]) / 2);
              q.pcs[a] = q.p[a] > 0 ? q.p[a] - 2 * m : q.p[a] + 2 * m;
            } else if (q.iD > 0) {
              std::int64_t const k = std::min(q.ks[j], q.ks[jf]);
              q.pcs[a] = k < q.iD ? 2 * _carry(q.p[a] * k, 2 * q.iD, q.Rsi[a]) : q.p[a];
            } else if (double const s = std::min(q.sc[j], q.sc[jf]); s < 1.0) {
              double const xs = pv * s + q.Rs[a];
              double const pc = 2 * std::nearbyint(xs / 2);
              q.pcs[a] = static_cast<std::int64_t>(pc);
              q.Rs[a] = xs - pc;
            } else {
              q.pcs[a] = q.p[a];
            }
            double const w = static_cast<double>(G::W[i]), h = q.g[a],
                         pcv = static_cast<double>(q.pcs[a]);
            q.rel[a] = (w * (pv * pv) - pv * h / 2) - (w * (pcv * pcv) - pcv * h / 2);
          }
      });
      if (q.bq > 0)
        _par(L, [&](std::size_t lo, std::size_t hi) {
          for (std::size_t j = lo; j < hi; ++j)
            for (int e = 0; e < 14; ++e) {
              int const i = e % 7;
              std::size_t const jl =
                  e < 7 ? j : static_cast<std::size_t>(_nb(an, j, _mir(G::FWD[i])));
              std::size_t const a = 7 * jl + static_cast<std::size_t>(i);
              if (!(e < 7 ? q.reqF : q.reqB)[a]) continue;
              i128 const pv = q.p[a], pc = q.pcs[a];
              auto const h = static_cast<i128>(std::llround(q.g[a]));
              i128 const rel = G::W[i] * (pv * pv - pc * pc) - (pv - pc) * h / 2;
              i128 const half = _fdiv128(rel, 2);
              i128 const pay = q.reqF[a] + q.reqB[a] == 2 ? (e < 7 ? rel - half : half) : rel;
              q.debt[j] -= q.Mq * pay;
            }
        });
      _par(L, [&](std::size_t lo, std::size_t hi) {
        for (std::size_t j = lo; j < hi; ++j) {
          double F0[3], F1[3], dF[3];
          _pair_F(an, q.p.data(), j, F0);
          _pair_F(an, q.pcs.data(), j, F1);
          for (int c = 0; c < 3; ++c) dF[c] = F0[c] - F1[c];
          double E = 0.0;
          for (int i = 0; i < 7; ++i) E = E + q.rel[7 * j + i];
          E = E / 2;
          for (int i = 0; i < 7; ++i) {
            auto const jb = static_cast<std::size_t>(_nb(an, j, _mir(G::FWD[i])));
            E = E + q.rel[7 * jb + i] / 2;
          }
          made[j] = 0, rest[j] = 0.0, lost[j] = 0.0, drew[j] = E;
          double const dn = std::abs(dF[0]) + std::abs(dF[1]) + std::abs(dF[2]);
          bool const act = (E != 0.0) || (dn > 0.0) || (q.bq > 0 && q.nq[j] > 0);
          if (!act) continue;
          auto const n0 = q.ns[j];
          double V0[3];
          for (int c = 0; c < 3; ++c) V0[c] = static_cast<double>(q.V[3 * j + c]) / S;
          auto Qs = [&](double const* V, double const* F, std::int64_t n) {
            double const vv = V[0] * V[0] + V[1] * V[1] + V[2] * V[2];
            double const vf = V[0] * F[0] + V[1] * F[1] + V[2] * F[2];
            return _gq(q.Qeff, n) * vv + vf;
          };
          double const Q0 = Qs(V0, F0, n0);
          std::int64_t m = 0;
          if (q.bq > 0)
            m = q.nq[j];
          else if (E > 0)
            // at least one pair quantum per release with Mq 1
            m = q.Mq == 1
                    ? std::max<std::int64_t>(1, static_cast<std::int64_t>(std::floor(
                                                    E * static_cast<double>(q.Mq) / q.e0)))
                    : static_cast<std::int64_t>(std::floor(E * static_cast<double>(q.Mq) / q.e0));
          double const owe = (q.bq > 0 ? q.ro[j] : 0.0) +
                             q.rr * static_cast<double>(m) / static_cast<double>(q.Mq);
          double const paid = std::min(owe, std::max(E, 0.0));
          if (q.bq > 0) q.ro[j] = owe - paid;
          std::int64_t const n1 = n0 + m;
          double const Re0 = q.kc ? q.Re[j] : 0.0;
          double const target = Q0 + E - paid + Re0;
          double V1[3], u[3];
          for (int c = 0; c < 3; ++c)
            V1[c] = n0 > 0 ? V0[c] * static_cast<double>(n1) /
                                 static_cast<double>(std::max<std::int64_t>(n0, 1))
                           : 0.0;
          double const un = std::sqrt(dF[0] * dF[0] + dF[1] * dF[1] + dF[2] * dF[2]);
          double const vn = std::sqrt(V0[0] * V0[0] + V0[1] * V0[1] + V0[2] * V0[2]);
          for (int c = 0; c < 3; ++c) u[c] = un > 0 ? dF[c] / un : (vn > 0 ? V0[c] / vn : 0.0);
          double const A = _gq(q.Qeff, n1);
          double const B = 2 * A * (V1[0] * u[0] + V1[1] * u[1] + V1[2] * u[2]) +
                           (u[0] * F1[0] + u[1] * F1[1] + u[2] * F1[2]);
          double const C0 = Qs(V1, F1, n1) - target;
          double const disc = B * B - 4 * A * C0;
          double const kap = A > 0 ? (-B + std::sqrt(std::max(disc, 0.0))) / (2 * A) : 0.0;
          double Vn[3];
          for (int c = 0; c < 3; ++c) Vn[c] = V1[c] + kap * u[c];
          if (disc < 0 && A > 0) {
            double dv[3];
            for (int c = 0; c < 3; ++c) dv[c] = -F1[c] / (2 * A) - V1[c];
            double const A2 = A * (dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2]);
            double const B2 = 2 * A * (V1[0] * dv[0] + V1[1] * dv[1] + V1[2] * dv[2]) +
                              (dv[0] * F1[0] + dv[1] * F1[1] + dv[2] * F1[2]);
            double const d2 = B2 * B2 - 4 * A2 * C0;
            double const sq = std::sqrt(std::max(d2, 0.0));
            double const k2 = A2 > 0 ? (-B2 + sq) / (2 * A2) : 0.0,
                         k1 = A2 > 0 ? (-B2 - sq) / (2 * A2) : 0.0;
            double kk = std::abs(k1) < std::abs(k2) ? k1 : k2;
            if (d2 < 0) kk = 1.0;
            for (int c = 0; c < 3; ++c) Vn[c] = V1[c] + kk * dv[c];
          }
          double Vf[3];
          for (int c = 0; c < 3; ++c) {
            auto const vi = static_cast<std::int64_t>(std::nearbyint(S * Vn[c]));
            q.V[3 * j + c] = vi;
            Vf[c] = static_cast<double>(vi) / S;
          }
          lost[j] = target - Qs(Vf, F1, n1);
          if (q.kc) q.Re[j] = lost[j], lost[j] = lost[j] - Re0;
          rest[j] = paid;
          made[j] = m;
          q.ns[j] = n1;
          if (q.sink && n1 > 0) {
            sank[j] = Qs(Vf, F1, n1);
            q.ns[j] = 0;
            for (int c = 0; c < 3; ++c) q.V[3 * j + c] = 0, q.RV[3 * j + c] = 0;
          }
        }
      });
      for (std::size_t j = 0; j < L; ++j) {
        q.lost += lost[j];
        q.rest += rest[j];
        q.created += made[j];
        q.drawn += drew[j];
        if (q.bq > 0) q.banked += static_cast<double>(q.nq[j]);
        q.sunk += sank[j];
        sank[j] = 0.0;
      }
      std::copy(q.pcs.begin(), q.pcs.end(), q.p.begin());
      for (std::size_t a = 0; a < q.screen.size(); ++a) {
        auto const j = static_cast<std::size_t>(q.screen[a]);
        double const f = q.damp[a];
        for (std::size_t i = 7 * j; i < 7 * j + 7; ++i)
          q.p[i] = 2 * std::llround(f * static_cast<double>(q.p[i]) / 2);
        for (std::size_t t = 12 * j; t < 12 * j + 12; ++t)
          q.C[t] = std::llround(f * static_cast<double>(q.C[t]));
      }
      ++q.t;
    }
  }

  // discrete: step_subcycle + _apply_amr_reflux. Analogue: time refinement
  // with conservation enforced on the continuum flux through the coarse/fine
  // surface.
  void step_subcycle(double, double) { throw not_implemented("step_subcycle", "step_all_subcycle"); }

 private:
  template <typename F>
  void _par(std::size_t n, F&& f) {
    if (!pool_) {
      f(std::size_t{0}, n);
      return;
    }
    pool_->detach_blocks<std::size_t>(0, n, f);
    pool_->wait();
  }

  // every pair (a, b) of x (4 reals) turned by -th: (a cos + b sin, b cos - a sin) (e^{-i th} on a + i b).
  static void _turn_pairs(double const* x, double th, double* out) {
    auto const c = std::cos(th), s = std::sin(th);
    for (int p = 0; p < 4; p += 2) {
      auto const a = x[p], b = x[p + 1];
      out[p]     = a * c + b * s;
      out[p + 1] = b * c - a * s;
    }
  }

  static void _require_no_face_bc(AdaptiveCellCluster& cl, std::string const& what) {
    if (!cl.bc) return;
    auto const& bc = *cl.bc;
    if (bc.fn || bc.has_face_ghosts() || bc.remote_flux != 0.0 || !bc.outflow_active.empty() ||
        !bc.outflow_taper_weight.empty() || !bc.gamma.empty() || !bc.gamma_face.empty())
      throw not_implemented(what + " with a face BC", "_step_pass2_bc");
  }

  // W_k sigma_f / (h n_f) on face k of leaf j (neighbour n).
  static double _coef(AdaptiveCellCluster& cl, anchor::ClusterAnchors const& an, std::size_t j,
                      std::size_t k, std::int32_t n, double inv_h) {
    if (an.medium()) return an.coef[k * cl.leaf_indices.size() + j];
    return 0.5 * (an.sig[j] + an.sig[static_cast<std::size_t>(n)]) * an.w[k] * inv_h;
  }

  static void _pass1(AdaptiveCellCluster& cl, anchor::ClusterAnchors const& an, TimeStepper const& ts,
                     std::size_t b, std::size_t e, double const* g = nullptr) {
    auto const inv_h = 1.0 / an.h;
    for (std::size_t j = b; j < e; ++j) {
      EQ_MCA_BEGIN("continuous_pass1");
      auto cell       = cl[cl.leaf_indices[j]];
      auto const dt   = ts(cell.L, cell.level);
      double acc      = 0.0;
      for (std::size_t k = 0; k < CellSlab::NF; ++k) {
        auto const n = an.nbj[j * CellSlab::NF + k];
        if (n >= 0)
          acc += _coef(cl, an, j, k, n, inv_h) * cell.phi[k] *
                 (g ? 0.5 * (g[j] + g[static_cast<std::size_t>(n)]) : 1.0);
      }
      if (!cell.fixed_u) cell.u += -dt * acc;
      EQ_MCA_END("continuous_pass1");
    }
  }

  static void _pass2(AdaptiveCellCluster& cl, anchor::ClusterAnchors const& an, TimeStepper const& ts,
                     std::size_t b, std::size_t e) {
    auto const inv_h = 1.0 / an.h;
    for (std::size_t j = b; j < e; ++j) {
      EQ_MCA_BEGIN("continuous_pass2");
      auto cell      = cl[cl.leaf_indices[j]];
      auto const dt  = ts(cell.L, cell.level);
      for (std::size_t k = 0; k < CellSlab::NF; ++k) {
        auto const n = an.nbj[j * CellSlab::NF + k];
        if (n < 0 || (cell.fixed_phi & (1u << k))) continue;
        cell.phi[k] += -dt * _coef(cl, an, j, k, n, inv_h) *
                       (cl[cl.leaf_indices[static_cast<std::size_t>(n)]].u - cell.u);
      }
      EQ_MCA_END("continuous_pass2");
    }
  }

  // G = [B]_x, the antisymmetric gradient curl_K_adjoint spreads to the faces.
  static std::array<std::array<double, 3>, 3> _cross(double const* Bj) {
    std::array<std::array<double, 3>, 3> G{};
    G[1][2] += Bj[0];
    G[2][1] -= Bj[0];
    G[2][0] += Bj[1];
    G[0][2] -= Bj[1];
    G[0][1] += Bj[2];
    G[1][0] -= Bj[2];
    return G;
  }

  // Stages of curl_curl_sym up to Q = K^T K phi reconstructed per leaf (in
  // an.A): A = Pw phi, B = curl A, Q_j = sum_k (dA_nb,mirror - dA_j,k) with
  // dA_j,k = P_j[:,k] . [B_j]_x / h computed on the fly.
  void _curl_curl_Q(AdaptiveCellCluster& cl, anchor::ClusterAnchors& an, double const* phi) {
    auto const L  = cl.leaf_indices.size();
    auto const NF = anchor::NF;
    auto const inv_h = 1.0 / an.h;
    auto phi_at = [&](std::size_t j, std::size_t k) {
      return phi ? phi[k * L + j] : cl[cl.leaf_indices[j]].phi[k];
    };
    _par(L, [&](std::size_t b, std::size_t e) {
      for (std::size_t j = b; j < e; ++j) {
        auto const* pw = an.pw(j);
        for (int r = 0; r < 3; ++r) {
          double a = 0.0;
          for (std::size_t k = 0; k < NF; ++k)
            if (an.nbj[j * NF + k] >= 0) a += pw[r * NF + k] * phi_at(j, k);
          an.A[j * 3 + r] = a;
        }
      }
    });
    _par(L, [&](std::size_t b, std::size_t e) {
      for (std::size_t j = b; j < e; ++j) {
        auto const* pj = an.p(j);
        double G[3][3] = {};
        for (std::size_t k = 0; k < NF; ++k) {
          auto const n = an.nbj[j * NF + k];
          if (n < 0) continue;
          for (int c = 0; c < 3; ++c) {
            auto const dA = an.A[static_cast<std::size_t>(n) * 3 + c] - an.A[j * 3 + c];
            for (int r = 0; r < 3; ++r) G[r][c] += pj[r * NF + k] * dA;
          }
        }
        an.B[j * 3 + 0] = (G[1][2] - G[2][1]) * inv_h;
        an.B[j * 3 + 1] = (G[2][0] - G[0][2]) * inv_h;
        an.B[j * 3 + 2] = (G[0][1] - G[1][0]) * inv_h;
      }
    });
    // Scatter A[nb] += dA as a gather: level-0 wiring is symmetric,
    // nb[nb[j][k]][mirror k] = j. A is dead after B, so Q reuses it.
    _par(L, [&](std::size_t b, std::size_t e) {
      for (std::size_t j = b; j < e; ++j) {
        auto const* pj = an.p(j);
        auto const Gj  = _cross(&an.B[j * 3]);
        double Q[3]    = {};
        for (std::size_t k = 0; k < NF; ++k) {
          auto const n = an.nbj[j * NF + k];
          if (n < 0) continue;
          auto const nn = static_cast<std::size_t>(n);
          auto const* pn = an.p(nn);
          auto const Gn  = _cross(&an.B[nn * 3]);
          auto const km  = anchor::mirror_face[k];
          for (int c = 0; c < 3; ++c) {
            double own = 0.0, back = 0.0;
            for (int r = 0; r < 3; ++r) {
              own += pj[r * NF + k] * Gj[r][c];
              back += pn[r * NF + km] * Gn[r][c];
            }
            Q[c] += back * inv_h - own * inv_h;
          }
        }
        for (int c = 0; c < 3; ++c) an.A[j * 3 + c] = Q[c];
      }
    });
  }

  // C0SQ (Pw_j[:,k] . Q_j - Pw_n[:,mirror k] . Q_n), after _curl_curl_Q.
  static double _curl_curl_face(anchor::ClusterAnchors const& an, std::size_t j, std::size_t k) {
    auto const NF = anchor::NF;
    auto const n  = static_cast<std::size_t>(an.nbj[j * NF + k]);
    auto const km = anchor::mirror_face[k];
    auto const* pj = an.pw(j);
    auto const* pn = an.pw(n);
    double yj = 0.0, yn = 0.0;
    for (int r = 0; r < 3; ++r) {
      yj += pj[r * NF + k] * an.A[j * 3 + r];
      yn += pn[r * NF + km] * an.A[n * 3 + r];
    }
    return an.c0sq * (yj - yn);
  }

  // DEC star (r, s): *1 = r a_c/8 (hex) : a_c/8 (square), *2 = s/a_c.
  static std::array<double, 2> _dec_star(anchor::ClusterAnchors const& an, bool geo) {
    if (geo) return {3.0, 1.0};
    auto const r = an.w[0] * an.w[0] / (an.w[8] * an.w[8]);
    return {r, 0.25 * (r + 1.0)};
  }

  // *2 x circulation per triangle template, 0 where a triangle is missing.
  void _dec_tri(AdaptiveCellCluster& cl, anchor::ClusterAnchors& an, double const* phi, bool geo) {
    auto const L  = cl.leaf_indices.size();
    auto const NF = anchor::NF;
    auto const h  = an.h;
    auto const s2 = _dec_star(an, geo)[1] * std::sqrt(3.0) / (2.0 * h);
    an.tri.resize(L * 12);
    auto phi_at = [&](std::size_t j, std::size_t k) {
      return phi ? phi[k * L + j] : cl[cl.leaf_indices[j]].phi[k];
    };
    auto const& w = an.w;
    _par(L, [&](std::size_t b, std::size_t e) {
      for (std::size_t j = b; j < e; ++j)
        for (std::size_t t = 0; t < 12; ++t) {
          auto const [s, k, m] = anchor::tris()[t];
          auto const n = an.nbj[j * NF + k], l = an.nbj[j * NF + s];
          double c = 0.0;
          if (n >= 0 && l >= 0 && an.nbj[static_cast<std::size_t>(n) * NF + m] == l)
            c = s2 * h *
                (phi_at(j, k) / w[k] + phi_at(static_cast<std::size_t>(n), m) / w[m] - phi_at(j, s) / w[s]);
          an.tri[j * 12 + t] = c;
        }
    });
  }

  // d1^T gathered onto the face copy (j, k), without the h/W_k factor: first
  // hex edge of a triangle based at j, its second edge (based one hop back
  // along mirror k'), or its square edge (subtracted).
  static double _dec_sum(anchor::ClusterAnchors const& an, std::size_t j, std::size_t k) {
    auto const NF = anchor::NF;
    double y = 0.0;
    for (std::size_t t = 0; t < 12; ++t) {
      auto const [s, kk, m] = anchor::tris()[t];
      if (kk == k) y += an.tri[j * 12 + t];
      if (s == k) y -= an.tri[j * 12 + t];
      if (m == k) {
        auto const b = an.nbj[j * NF + anchor::mirror_face[kk]];
        if (b >= 0) y += an.tri[static_cast<std::size_t>(b) * 12 + t];
      }
    }
    return y;
  }

  // cartan_transport contributions gathered onto the face copy (j, k), as
  // _dec_sum, from a per-face table: (triangle t, slot, hop to its base or -1).
  struct CartG {
    std::uint8_t t, slot;
    std::int8_t via;
  };
  static std::array<std::vector<CartG>, anchor::NF> const& _cart_table() {
    static auto const g = [] {
      std::array<std::vector<CartG>, anchor::NF> r;
      for (std::uint8_t t = 0; t < 12; ++t) {
        auto const [s, kk, m] = anchor::tris()[t];
        r[kk].push_back({t, 0, -1});
        r[s].push_back({t, 2, -1});
        r[m].push_back({t, 1, static_cast<std::int8_t>(anchor::mirror_face[kk])});
      }
      return r;
    }();
    return g;
  }
  struct CartTab {
    std::array<std::array<CartG, 6>, anchor::NF> e{};
    std::array<std::uint8_t, anchor::NF> n{};
  };
  static CartTab const& _cart_tab() {
    static auto const t = [] {
      CartTab r;
      auto const& v = _cart_table();
      for (std::size_t k = 0; k < anchor::NF; ++k) {
        if (v[k].size() > r.e[k].size()) throw std::logic_error("_cart_tab: more than 6 entries on a face");
        r.n[k] = static_cast<std::uint8_t>(v[k].size());
        std::copy(v[k].begin(), v[k].end(), r.e[k].begin());
      }
      return r;
    }();
    return t;
  }
  // an.gcap[j] = G'(S_j) = 1 + (S_j/S_c)^p, S_j = 1/4 sum_k phi_jk^2.
  void _cap_g(AdaptiveCellCluster& cl, anchor::ClusterAnchors& an, double const* phi) {
    auto const L = cl.leaf_indices.size(), NF = anchor::NF;
    an.gcap.resize(L);
    double const inv = 1.0 / cap_S_;
    _par(L, [&](std::size_t b, std::size_t e) {
      for (std::size_t j = b; j < e; ++j) {
        double S = 0.0;
        for (std::size_t k = 0; k < NF; ++k) {
          if (an.nbj[j * NF + k] < 0) continue;
          double const v = phi ? phi[k * L + j] : cl[cl.leaf_indices[j]].phi[k];
          S += v * v;
        }
        double const x = 0.25 * S * inv;
        double xp = x;
        for (int i = 1; i < cap_p_; ++i) xp *= x;
        an.gcap[j] = 1.0 + xp;
      }
    });
  }

  static double _cart_sum(anchor::ClusterAnchors const& an, CartTab const& tab, std::size_t k, std::size_t j) {
    double y = 0.0;
    for (std::size_t i = 0; i < tab.n[k]; ++i) {
      auto const& g = tab.e[k][i];
      std::int64_t b = static_cast<std::int64_t>(j);
      if (g.via >= 0) b = an.nbj[j * anchor::NF + static_cast<std::size_t>(g.via)];
      if (b >= 0) y += an.cart[static_cast<std::size_t>(b) * 36 + g.t * 3u + g.slot];
    }
    return y;
  }

  // (W_k/h) / *1_k (y_j,k - y_n,mirror k), after _dec_tri with the same star.
  static double _dec_face(anchor::ClusterAnchors const& an, std::size_t j, std::size_t k, bool geo) {
    auto const n  = static_cast<std::size_t>(an.nbj[j * anchor::NF + k]);
    auto const ac = 2.0 * an.h / std::sqrt(3.0);
    auto const s1 = k < 8 ? _dec_star(an, geo)[0] * ac / 8.0 : ac / 8.0;
    return an.w[k] / an.h / s1 * (_dec_sum(an, j, k) - _dec_sum(an, n, anchor::mirror_face[k]));
  }

  Curl curl_ = Curl::dec;
  bool cartan_sigma_ = false;
  double cap_S_ = 0.0;
  int cap_p_ = 1;
  double cartan_vcap_ = 0.0;
  anchor::Weights weights_ = anchor::Weights::iso;
  std::size_t n_threads_ = 1;
  std::unique_ptr<BS::thread_pool<>> pool_;
  std::vector<anchor::ClusterAnchors> anchors_;
};

// discrete: AdaptiveLatticeEvolver. Same dispatch on TimeStepper.
class AdaptiveLatticeEvolver {
 public:
  explicit AdaptiveLatticeEvolver(AdaptiveLattice& lat) : lat_{lat} {}

  void step(TimeStepper const& ts, std::size_t n_steps = 1) {
    for (std::size_t i = 0; i < n_steps; ++i) {
      if (ts.subcycle)
        lat_.step_subcycle(ts.dt_base, ts.ratio);
      else
        lat_.step_all(ts);
    }
  }
  void step(double dt, std::size_t n_steps = 1) { step(TimeStepper::make_fixed(dt), n_steps); }
  void amr_adapt() { lat_.adapt_all(); }
  void rebuild() { lat_.rebuild_all(); }

 private:
  AdaptiveLattice& lat_;
};

}  // namespace equilibrium::dst::continuous

#endif  // _EQUILIBRIUM_CORE_DATA_LATTICE_CONTINUOUS_ADAPTIVE_LATTICE_HPP_
