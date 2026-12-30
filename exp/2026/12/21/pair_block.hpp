  struct PairGeo {
    static constexpr int FWD[7] = {7, 6, 5, 4, 9, 11, 13};
    static constexpr int LV[7][3] = {{1, 1, 1}, {1, 1, -1}, {1, -1, 1}, {1, -1, -1}, {2, 0, 0}, {0, 2, 0}, {0, 0, 2}};
    static constexpr std::int64_t W[7] = {3, 3, 3, 3, 1, 1, 1};
    static constexpr int LEG_I[12][3] = {{3, 0, 4}, {2, 1, 4}, {1, 2, 4}, {0, 3, 4}, {2, 0, 5}, {3, 1, 5},
                                         {1, 3, 5}, {0, 2, 5}, {1, 0, 6}, {3, 2, 6}, {2, 3, 6}, {0, 1, 6}};
    static constexpr int LEG_F[12][3] = {{-1, 4, -1}, {-1, 5, -1}, {-1, 6, -1}, {-1, 7, -1}, {2, 2, -1},  {3, 3, -1},
                                         {-1, 11, -1}, {-1, 11, -1}, {1, 1, -1}, {3, 3, -1}, {-1, 13, -1}, {-1, 13, -1}};
    static constexpr int LEG_S[12][3] = {{1, 1, -1}, {1, 1, -1}, {1, 1, -1}, {1, 1, -1}, {-1, 1, -1}, {-1, 1, -1},
                                         {1, -1, -1}, {1, -1, -1}, {-1, 1, -1}, {-1, 1, -1}, {1, -1, -1}, {1, -1, -1}};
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
  static std::int32_t _nb(anchor::ClusterAnchors const& an, std::size_t j, int f) {
    return f < 0 ? static_cast<std::int32_t>(j) : an.nbj[j * anchor::NF + static_cast<std::size_t>(f)];
  }
  static int _mir(int f) { return f < 0 ? -1 : static_cast<int>(anchor::mirror_face[static_cast<std::size_t>(f)]); }

  void set_pair(AdaptiveCellCluster& cl, double ceil, std::int64_t Qd, std::int64_t S, double rf) {
    auto& an = anchors(cl);
    auto const L = cl.leaf_indices.size();
    for (std::size_t j = 0; j < L; ++j)
      for (std::size_t k = 0; k < anchor::NF; ++k)
        if (an.nbj[j * anchor::NF + k] < 0) throw std::invalid_argument("set_pair: needs a periodic box (every face present)");
    auto& q = an.pair;
    q = anchor::ClusterAnchors::Pair{};
    q.ceil = ceil, q.Qd = static_cast<double>(Qd), q.Qi = Qd, q.S = S, q.e0 = 4.0 * ceil, q.rr = rf * 4.0 * ceil;
    q.p.assign(7 * L, 0), q.C.assign(12 * L, 0), q.V.assign(3 * L, 0), q.ns.assign(L, 0);
    q.Rp.assign(7 * L, 0), q.Rc.assign(12 * L, 0), q.RV.assign(3 * L, 0), q.Rs.assign(7 * L, 0.0);
    q.sc.assign(L, 1.0), q.pc.assign(7 * L, 0.0), q.rel.assign(7 * L, 0.0), q.F0.assign(3 * L, 0.0), q.F1.assign(3 * L, 0.0);
    q.g.assign(7 * L, 0.0), q.tmp.assign(3 * L, 0.0), q.pcs.assign(7 * L, 0);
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
  std::int64_t _pair_curlT(anchor::ClusterAnchors const& an, std::vector<std::int64_t> const& C, std::size_t j, int i) const {
    using G = PairGeo;
    std::int64_t acc = 0;
    for (int t = 0; t < 12; ++t)
      for (int e = 0; e < 3; ++e)
        if (G::LEG_I[t][e] == i) acc += G::LEG_S[t][e] * C[12 * static_cast<std::size_t>(_nb(an, j, _mir(G::LEG_F[t][e]))) + t];
    return acc;
  }
  static double _gq(double Qd, std::int64_t n) { return n > 0 ? Qd / static_cast<double>(std::max<std::int64_t>(n, 1)) : 0.0; }

  double pair_energy(AdaptiveCellCluster& cl) {
    auto& an = anchors(cl);
    auto& q  = pair(cl);
    using G = PairGeo;
    auto const L = cl.leaf_indices.size();
    double e = 0.0;
    for (std::size_t j = 0; j < L; ++j) {
      for (int t = 0; t < 12; ++t) e += static_cast<double>(q.C[12 * j + t]) * static_cast<double>(q.C[12 * j + t]);
      for (int i = 0; i < 7; ++i) {
        double const pv = static_cast<double>(q.p[7 * j + i]);
        e += static_cast<double>(G::W[i]) * pv * pv - pv * static_cast<double>(_pair_curlT(an, q.C, j, i)) / 2;
      }
      double F[3];
      _pair_F(an, q.p.data(), j, F);
      double const gq = _gq(q.Qd, q.ns[j]);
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
      double const gq = _gq(q.Qd, q.ns[j]);
      for (int c = 0; c < 3; ++c) {
        double const v = static_cast<double>(q.V[3 * j + c]) / static_cast<double>(q.S);
        e += gq * v * v;
      }
    }
    return e;
  }

  void step_pair(AdaptiveCellCluster& cl, std::size_t n_steps = 1) {
    auto& an = anchors(cl);
    auto& q  = pair(cl);
    using G = PairGeo;
    auto const L = cl.leaf_indices.size();
    std::vector<double> lost(L), rest(L);
    std::vector<std::int64_t> made(L);
    double const S = static_cast<double>(q.S);
    for (std::size_t step = 0; step < n_steps; ++step) {
      _par(L, [&](std::size_t lo, std::size_t hi) {
        for (std::size_t j = lo; j < hi; ++j) {
          for (int t = 0; t < 12; ++t) {
            std::int64_t cp = 0;
            for (int e = 0; e < 3; ++e)
              cp += G::LEG_S[t][e] * q.p[7 * static_cast<std::size_t>(_nb(an, j, G::LEG_F[t][e])) + G::LEG_I[t][e]];
            q.C[12 * j + t] += _carry(-cp, 2, q.Rc[12 * j + t]);
          }
          std::int64_t Fi[3] = {0, 0, 0};
          for (int i = 0; i < 7; ++i) {
            auto const jb = static_cast<std::size_t>(_nb(an, j, _mir(G::FWD[i])));
            std::int64_t const both = q.p[7 * j + i] + q.p[7 * jb + i];
            for (int c = 0; c < 3; ++c) Fi[c] += G::W[i] * G::LV[i][c] * both;
          }
          for (int c = 0; c < 3; ++c) q.V[3 * j + c] += _carry(q.S * q.ns[j] * Fi[c], q.Qi, q.RV[3 * j + c]);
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
            std::int64_t const k = _carry(q.S * gi - 2 * G::W[i] * pr, 4 * G::W[i] * q.S, q.Rp[7 * j + i]);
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
          double const Ms = std::sqrt(m2 / 32);
          q.sc[j] = Ms > q.ceil ? q.ceil / std::max(Ms, 1.0) : 1.0;
        }
      });
      _par(L, [&](std::size_t lo, std::size_t hi) {
        for (std::size_t j = lo; j < hi; ++j)
          for (int i = 0; i < 7; ++i) {
            auto const jf = static_cast<std::size_t>(_nb(an, j, G::FWD[i]));
            double const s = std::min(q.sc[j], q.sc[jf]);
            std::size_t const a = 7 * j + static_cast<std::size_t>(i);
            double const pv = static_cast<double>(q.p[a]);
            if (s < 1.0) {
              double const xs = pv * s + q.Rs[a];
              double const pc = 2 * std::nearbyint(xs / 2);
              q.pcs[a] = static_cast<std::int64_t>(pc);
              q.Rs[a] = xs - pc;
            } else {
              q.pcs[a] = q.p[a];
            }
            double const w = static_cast<double>(G::W[i]), h = q.g[a], pcv = static_cast<double>(q.pcs[a]);
            q.rel[a] = (w * (pv * pv) - pv * h / 2) - (w * (pcv * pcv) - pcv * h / 2);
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
          made[j] = 0, rest[j] = 0.0, lost[j] = 0.0;
          double const dn = std::abs(dF[0]) + std::abs(dF[1]) + std::abs(dF[2]);
          bool const act = (E != 0.0) || (dn > 0.0);
          if (!act) continue;
          auto const n0 = q.ns[j];
          double V0[3];
          for (int c = 0; c < 3; ++c) V0[c] = static_cast<double>(q.V[3 * j + c]) / S;
          auto Qs = [&](double const* V, double const* F, std::int64_t n) {
            double const vv = V[0] * V[0] + V[1] * V[1] + V[2] * V[2];
            double const vf = V[0] * F[0] + V[1] * F[1] + V[2] * F[2];
            return _gq(q.Qd, n) * vv + vf;
          };
          double const Q0 = Qs(V0, F0, n0);
          std::int64_t m = E > 0 ? std::max<std::int64_t>(1, static_cast<std::int64_t>(std::floor(E / q.e0))) : 0;
          double const paid = std::min(q.rr * static_cast<double>(m), std::max(E, 0.0));
          std::int64_t const n1 = n0 + m;
          double const target = Q0 + E - paid;
          double V1[3], u[3];
          for (int c = 0; c < 3; ++c)
            V1[c] = n0 > 0 ? V0[c] * static_cast<double>(n1) / static_cast<double>(std::max<std::int64_t>(n0, 1)) : 0.0;
          double const un = std::sqrt(dF[0] * dF[0] + dF[1] * dF[1] + dF[2] * dF[2]);
          double const vn = std::sqrt(V0[0] * V0[0] + V0[1] * V0[1] + V0[2] * V0[2]);
          for (int c = 0; c < 3; ++c) u[c] = un > 0 ? dF[c] / un : (vn > 0 ? V0[c] / vn : 0.0);
          double const A = _gq(q.Qd, n1);
          double const B = 2 * A * (V1[0] * u[0] + V1[1] * u[1] + V1[2] * u[2]) + (u[0] * F1[0] + u[1] * F1[1] + u[2] * F1[2]);
          double const C0 = Qs(V1, F1, n1) - target;
          double const disc = B * B - 4 * A * C0;
          double const kap = A > 0 ? (-B + std::sqrt(std::max(disc, 0.0))) / (2 * A) : 0.0;
          double Vn[3];
          for (int c = 0; c < 3; ++c) Vn[c] = V1[c] + kap * u[c];
          if (disc < 0 && A > 0) {
            double dv[3];
            for (int c = 0; c < 3; ++c) dv[c] = -F1[c] / (2 * A) - V1[c];
            double const A2 = A * (dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2]);
            double const B2 = 2 * A * (V1[0] * dv[0] + V1[1] * dv[1] + V1[2] * dv[2]) + (dv[0] * F1[0] + dv[1] * F1[1] + dv[2] * F1[2]);
            double const d2 = B2 * B2 - 4 * A2 * C0;
            double const sq = std::sqrt(std::max(d2, 0.0));
            double const k2 = A2 > 0 ? (-B2 + sq) / (2 * A2) : 0.0, k1 = A2 > 0 ? (-B2 - sq) / (2 * A2) : 0.0;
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
          rest[j] = paid;
          made[j] = m;
          q.ns[j] = n1;
        }
      });
      for (std::size_t j = 0; j < L; ++j) {
        q.lost += lost[j];
        q.rest += rest[j];
        q.created += made[j];
      }
      std::copy(q.pcs.begin(), q.pcs.end(), q.p.begin());
      ++q.t;
    }
  }

