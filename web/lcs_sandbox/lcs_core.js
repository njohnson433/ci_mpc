/* LCS / C3 sandbox core, browser + node. JS port of ci_mpc_planner/ci_mpc_planner/lcs_toy.py (1D model);
 * validated against it by web/lcs_sandbox/validate.py.
 *
 * LCS (C3 / dairlib form), rebuilt at every solve about the current state x0:
 *   x+ = A x + B u + D lam + d,   0 <= lam _|_ eta = E x + F lam + H u + c >= 0
 * C3: the same C3+ ADMM as lcs_toy.C3, but the QP is condensed (x and eta eliminated through the dynamics), so its
 * only variables are [u_k, lam_k] per stage; solved by a dense OSQP-style ADMM with Ruiz scaling. Same optimum as
 * the Python QP (equalities eliminated exactly). */
(function (root) {
  "use strict";

  const DEFAULTS = {
    params: { dt: 0.02, w: 0.05, m_cube: 0.2, m_finger: 0.5, g: 9.81, mu_table: 0.4, soft: 0.0, b_cube: 0.0, b_finger: 2.0 },
    c3: { N: 15, rho0: 0.1, rho_growth: 1.6, admm_iters: 10, dual_rescale: true, w_eta: 1.0, eta_nonneg: true, u_max: 10.0,
          projection: "c3plus", g_x: 100.0, g_u: 1.0, qp_kappa: 1.0 },
    cost: { goal: 0.10, q_x: 1000.0, q_v: 1.0, q_vf: 0.1, qf_scale: 10.0, r: 0.01, q_gap: 0.0 },
  };

  // ---------------------------------------------------------------------------------------------- linear algebra
  const zeros = (r, c) => Array.from({ length: r }, () => new Float64Array(c));
  const vzeros = (n) => new Float64Array(n);
  function matvec(M, v) {
    const out = vzeros(M.length);
    for (let i = 0; i < M.length; i++) { let s = 0; const r = M[i]; for (let j = 0; j < v.length; j++) s += r[j] * v[j]; out[i] = s; }
    return out;
  }
  function matTvec(M, v, n) { // M^T v, M is m x n
    const out = vzeros(n);
    for (let i = 0; i < M.length; i++) { const vi = v[i]; if (vi === 0) continue; const r = M[i]; for (let j = 0; j < n; j++) out[j] += r[j] * vi; }
    return out;
  }
  function matmul(A, B) {
    const n = B[0].length, out = zeros(A.length, n);
    for (let i = 0; i < A.length; i++) for (let k = 0; k < B.length; k++) { const a = A[i][k]; if (a === 0) continue; const bk = B[k], oi = out[i]; for (let j = 0; j < n; j++) oi[j] += a * bk[j]; }
    return out;
  }
  function cholesky(K) { // in place lower factor of an SPD matrix (array of rows); returns L
    const n = K.length, L = zeros(n, n);
    for (let j = 0; j < n; j++) {
      let s = K[j][j];
      for (let k = 0; k < j; k++) s -= L[j][k] * L[j][k];
      if (s <= 0) s = 1e-12;
      const d = Math.sqrt(s); L[j][j] = d;
      for (let i = j + 1; i < n; i++) { let t = K[i][j]; for (let k = 0; k < j; k++) t -= L[i][k] * L[j][k]; L[i][j] = t / d; }
    }
    return L;
  }
  function cholSolve(L, b) {
    const n = L.length, y = vzeros(n);
    for (let i = 0; i < n; i++) { let s = b[i]; const r = L[i]; for (let k = 0; k < i; k++) s -= r[k] * y[k]; y[i] = s / r[i]; }
    for (let i = n - 1; i >= 0; i--) { let s = y[i]; for (let k = i + 1; k < n; k++) s -= L[k][i] * y[k]; y[i] = s / L[i][i]; }
    return y;
  }
  const normInf = (v) => { let m = 0; for (let i = 0; i < v.length; i++) { const a = Math.abs(v[i]); if (a > m) m = a; } return m; };

  /* Dense QP:  min 1/2 x'Px + q'x  s.t.  l <= C x <= u.  OSQP's ADMM (sigma, alpha 1.6, adaptive rho, Ruiz scaling).
   * warm = {x, y} (unscaled) or null. Returns {x, y, iters, status}. */
  function qpSolve(P, q, C, l, u, warm, opt) {
    opt = Object.assign({ epsAbs: 1e-6, epsRel: 1e-6, maxIter: 6000, sigma: 1e-6, alpha: 1.6, rho: 0.1 }, opt || {});
    const n = q.length, m = C.length;
    // Ruiz equilibration of the KKT matrix [[P, C'], [C, 0]]
    const D = new Float64Array(n).fill(1), E = new Float64Array(m).fill(1);
    let Ps = P.map((r) => Float64Array.from(r)), Cs = C.map((r) => Float64Array.from(r));
    for (let it = 0; it < 15; it++) {
      const dn = new Float64Array(n), dm = new Float64Array(m);
      for (let j = 0; j < n; j++) { let mx = 0; for (let i = 0; i < n; i++) mx = Math.max(mx, Math.abs(Ps[i][j])); for (let i = 0; i < m; i++) mx = Math.max(mx, Math.abs(Cs[i][j])); dn[j] = mx > 1e-8 ? 1 / Math.sqrt(mx) : 1; }
      for (let i = 0; i < m; i++) { let mx = 0; for (let j = 0; j < n; j++) mx = Math.max(mx, Math.abs(Cs[i][j])); dm[i] = mx > 1e-8 ? 1 / Math.sqrt(mx) : 1; }
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) Ps[i][j] *= dn[i] * dn[j];
      for (let i = 0; i < m; i++) for (let j = 0; j < n; j++) Cs[i][j] *= dm[i] * dn[j];
      for (let j = 0; j < n; j++) D[j] *= dn[j];
      for (let i = 0; i < m; i++) E[i] *= dm[i];
    }
    const qs = vzeros(n); for (let j = 0; j < n; j++) qs[j] = D[j] * q[j];
    let cnorm = 0; for (let i = 0; i < n; i++) { let s = 0; for (let j = 0; j < n; j++) s = Math.max(s, Math.abs(Ps[i][j])); cnorm += s; }
    const cs = 1 / Math.max(Math.min(Math.max(cnorm / n, normInf(qs)), 1e4), 1e-4);
    for (let i = 0; i < n; i++) { qs[i] *= cs; for (let j = 0; j < n; j++) Ps[i][j] *= cs; }
    const ls = vzeros(m), us = vzeros(m);
    for (let i = 0; i < m; i++) { ls[i] = l[i] * E[i]; us[i] = u[i] * E[i]; }
    let rho = opt.rho;
    const rhoVec = () => { const r = vzeros(m); for (let i = 0; i < m; i++) r[i] = (ls[i] === us[i]) ? 1e3 * rho : (ls[i] < -1e19 && us[i] > 1e19 ? 1e-6 : rho); return r; };
    let rv = rhoVec();
    const factor = () => {
      const K = Ps.map((r) => Float64Array.from(r));
      for (let i = 0; i < n; i++) K[i][i] += opt.sigma;
      for (let k = 0; k < m; k++) { const r = Cs[k], rk = rv[k]; for (let i = 0; i < n; i++) { const a = r[i] * rk; if (a === 0) continue; const Ki = K[i]; for (let j = 0; j < n; j++) Ki[j] += a * r[j]; } }
      return cholesky(K);
    };
    let L = factor();
    let x = vzeros(n), y = vzeros(m), z = vzeros(m);
    if (warm && warm.x && warm.x.length === n) {
      for (let j = 0; j < n; j++) x[j] = warm.x[j] / D[j];
      if (warm.y && warm.y.length === m) for (let i = 0; i < m; i++) y[i] = warm.y[i] * cs / E[i];
    }
    z = matvec(Cs, x); for (let i = 0; i < m; i++) z[i] = Math.min(Math.max(z[i], ls[i]), us[i]);
    let status = "max_iter", iter = 0;
    for (iter = 1; iter <= opt.maxIter; iter++) {
      const rhs = vzeros(n);
      const t = vzeros(m); for (let i = 0; i < m; i++) t[i] = rv[i] * z[i] - y[i];
      const Ct = matTvec(Cs, t, n);
      for (let j = 0; j < n; j++) rhs[j] = opt.sigma * x[j] - qs[j] + Ct[j];
      const xt = cholSolve(L, rhs);
      const zt = matvec(Cs, xt);
      for (let j = 0; j < n; j++) x[j] = opt.alpha * xt[j] + (1 - opt.alpha) * x[j];
      for (let i = 0; i < m; i++) {
        const zr = opt.alpha * zt[i] + (1 - opt.alpha) * z[i];
        const zn = Math.min(Math.max(zr + y[i] / rv[i], ls[i]), us[i]);
        y[i] += rv[i] * (zr - zn);
        z[i] = zn;
      }
      if (iter % 10 === 0 || iter === opt.maxIter) {
        // residuals in unscaled units
        const Cx = matvec(Cs, x), Px = matvec(Ps, x), Cty = matTvec(Cs, y, n);
        let rp = 0, nCx = 0, nz = 0; for (let i = 0; i < m; i++) { rp = Math.max(rp, Math.abs((Cx[i] - z[i]) / E[i])); nCx = Math.max(nCx, Math.abs(Cx[i] / E[i])); nz = Math.max(nz, Math.abs(z[i] / E[i])); }
        let rd = 0, nPx = 0, nCty = 0, nq = 0; for (let j = 0; j < n; j++) { rd = Math.max(rd, Math.abs((Px[j] + qs[j] + Cty[j]) / (D[j] * cs))); nPx = Math.max(nPx, Math.abs(Px[j] / (D[j] * cs))); nCty = Math.max(nCty, Math.abs(Cty[j] / (D[j] * cs))); nq = Math.max(nq, Math.abs(qs[j] / (D[j] * cs))); }
        const ep = opt.epsAbs + opt.epsRel * Math.max(nCx, nz), ed = opt.epsAbs + opt.epsRel * Math.max(nPx, nCty, nq);
        if (rp <= ep && rd <= ed) { status = "solved"; break; }
        if (iter % 50 === 0) { // adaptive rho (OSQP rule), scaled residuals
          let rps = 0, ncs = 0, rds = 0, nds = 0;
          for (let i = 0; i < m; i++) { rps = Math.max(rps, Math.abs(Cx[i] - z[i])); ncs = Math.max(ncs, Math.abs(Cx[i]), Math.abs(z[i])); }
          for (let j = 0; j < n; j++) { rds = Math.max(rds, Math.abs(Px[j] + qs[j] + Cty[j])); nds = Math.max(nds, Math.abs(Px[j]), Math.abs(Cty[j]), Math.abs(qs[j])); }
          const ratio = Math.sqrt((rps / Math.max(ncs, 1e-12)) / Math.max(rds / Math.max(nds, 1e-12), 1e-12));
          const rnew = Math.min(Math.max(rho * ratio, 1e-6), 1e6);
          if (rnew > 5 * rho || rnew < rho / 5) { rho = rnew; rv = rhoVec(); L = factor(); }
        }
      }
    }
    const xo = vzeros(n); for (let j = 0; j < n; j++) xo[j] = x[j] * D[j];
    const yo = vzeros(m); for (let i = 0; i < m; i++) yo[i] = y[i] * E[i] / cs;
    return { x: xo, y: yo, iters: iter, status };
  }

  // ---------------------------------------------------------------------------------------------- model (1D)
  const Push1D = {
    name: "1D", nq: 2, nu: 1,
    xLabels: ["x_c", "x_f", "v_c", "v_f"], uLabels: ["u"],
    mass: (p) => [[p.m_cube, 0], [0, p.m_finger]],
    forces: (p) => ({ f0: [0, 0], Bd: [[p.b_cube, 0], [0, p.b_finger]], Bq: [[0], [1]] }),
    contacts: (q, p) => [
      { name: "stick", phi: q[0] - p.w / 2 - q[1], Jn: [1, -1], Jt: null, mu: 0, load: 0 },
      { name: "table", phi: 0, Jn: null, Jt: [1, 0], mu: p.mu_table, load: p.m_cube * p.g },
    ],
    x0: (p, gap = 0.02) => [0, -p.w / 2 - gap, 0, 0],
    cost(cc, p) {
      const Q = [[cc.q_x, 0, 0, 0], [0, 0, 0, 0], [0, 0, cc.q_v, 0], [0, 0, 0, cc.q_vf]];
      const Qf = Q.map((r) => r.map((v) => v * cc.qf_scale));
      const lin = cc.q_gap > 0 ? [{ a: [1, -1, 0, 0], b: p.w / 2, w: cc.q_gap }] : [];
      return { Q, Qf, xg: [cc.goal, 0, 0, 0], R: [[cc.r]], lin };
    },
  };

  // ---------------------------------------------------------------------------------------------- LCS
  const ETA_NAME = { n: "gap", "t+": "slip+", "t-": "slip-", gam: "cone" };
  function lamLayout(cts) {
    const lay = [];
    cts.forEach((ct, i) => { if (ct.Jn) lay.push([i, "n"]); if (ct.Jt) lay.push([i, "t+"], [i, "t-"], [i, "gam"]); });
    return lay;
  }
  function inv2(M) { // small dense inverse (Gauss-Jordan)
    const n = M.length, A = M.map((r, i) => [...r, ...Array.from({ length: n }, (_, j) => (i === j ? 1 : 0))]);
    for (let c = 0; c < n; c++) {
      let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(A[r][c]) > Math.abs(A[p][c])) p = r;
      [A[c], A[p]] = [A[p], A[c]];
      const d = A[c][c]; for (let j = 0; j < 2 * n; j++) A[c][j] /= d;
      for (let r = 0; r < n; r++) if (r !== c) { const f = A[r][c]; for (let j = 0; j < 2 * n; j++) A[r][j] -= f * A[c][j]; }
    }
    return A.map((r) => r.slice(n));
  }
  const dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);
  const mv = (M, v) => M.map((r) => dot(r, v));

  function buildLCS(model, x, p) {
    const nq = model.nq, nu = model.nu, dt = p.dt;
    const q = x.slice(0, nq);
    const Minv = inv2(model.mass(p));
    const { f0, Bd, Bq } = model.forces(p);
    const cts = model.contacts(q, p), lay = lamLayout(cts), nl = lay.length;
    const J = Array.from({ length: nq }, () => Array(nl).fill(0));
    lay.forEach(([i, k], j) => { const ct = cts[i]; for (let r = 0; r < nq; r++) J[r][j] = k === "n" ? ct.Jn[r] : k === "t+" ? ct.Jt[r] : k === "t-" ? -ct.Jt[r] : 0; });
    const MB = Minv.map((r) => Bd[0].map((_, j) => dot(r, Bd.map((b) => b[j]))));
    const Av = Array.from({ length: nq }, (_, i) => Array.from({ length: nq }, (_, j) => (i === j ? 1 : 0) - dt * MB[i][j]));
    const Bv = Minv.map((r) => Array.from({ length: nu }, (_, j) => dt * dot(r, Bq.map((b) => b[j]))));
    const Dv = Minv.map((r) => Array.from({ length: nl }, (_, j) => dt * dot(r, J.map((b) => b[j]))));
    const dv = mv(Minv, f0).map((v) => dt * v);
    const nx = 2 * nq;
    const A = Array.from({ length: nx }, () => Array(nx).fill(0));
    for (let i = 0; i < nq; i++) { A[i][i] = 1; for (let j = 0; j < nq; j++) { A[i][nq + j] = dt * Av[i][j]; A[nq + i][nq + j] = Av[i][j]; } }
    const B = [...Bv.map((r) => r.map((v) => dt * v)), ...Bv];
    const D = [...Dv.map((r) => r.map((v) => dt * v)), ...Dv];
    const d = [...dv.map((v) => dt * v), ...dv];
    const E = Array.from({ length: nl }, () => Array(nx).fill(0));
    const F = Array.from({ length: nl }, () => Array(nl).fill(0));
    const H = Array.from({ length: nl }, () => Array(nu).fill(0));
    const c = Array(nl).fill(0);
    const col = {}; lay.forEach(([i, k], j) => { col[i + k] = j; });
    const rowT = (Jv, M) => M[0].map((_, j) => dot(Jv, M.map((r) => r[j]))); // Jv^T M
    lay.forEach(([i, k], j) => {
      const ct = cts[i];
      if (k === "n") {
        const JA = rowT(ct.Jn, Av);
        for (let r = 0; r < nq; r++) { E[j][r] = ct.Jn[r] / dt; E[j][nq + r] = JA[r]; }
        F[j] = rowT(ct.Jn, Dv); F[j][j] += p.soft;
        H[j] = rowT(ct.Jn, Bv);
        c[j] = (ct.phi - dot(ct.Jn, q)) / dt + dot(ct.Jn, dv);
      } else if (k === "t+" || k === "t-") {
        const s = k === "t+" ? 1 : -1, JA = rowT(ct.Jt, Av);
        for (let r = 0; r < nq; r++) E[j][nq + r] = s * JA[r];
        F[j] = rowT(ct.Jt, Dv).map((v) => s * v); F[j][col[i + "gam"]] += 1;
        H[j] = rowT(ct.Jt, Bv).map((v) => s * v);
        c[j] = s * dot(ct.Jt, dv);
      } else {
        F[j][col[i + "t+"]] = -1; F[j][col[i + "t-"]] = -1;
        if (ct.Jn) F[j][col[i + "n"]] = ct.mu; else c[j] = ct.mu * ct.load;
      }
    });
    const contactIdx = {}; lay.forEach(([i], j) => { (contactIdx[cts[i].name] = contactIdx[cts[i].name] || []).push(j); });
    return {
      A, B, D, d, E, F, H, c, contacts: cts, layout: lay, contactIdx,
      xLabels: model.xLabels.slice(), uLabels: model.uLabels.slice(),
      lamLabels: lay.map(([i, k]) => `${cts[i].name}.${k}`), etaLabels: lay.map(([i, k]) => `${cts[i].name}.${ETA_NAME[k]}`),
    };
  }

  // ---------------------------------------------------------------------------------------------- LCP
  function lemke(M, q, maxIter = 500, tol = 1e-12) {
    const n = q.length;
    if (n === 0 || q.every((v) => v >= -tol)) return { z: Array(n).fill(0), ok: true };
    const T = Array.from({ length: n }, (_, i) => [...Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)), ...M[i].map((v) => -v), -1, q[i]]);
    const basis = Array.from({ length: n }, (_, i) => i), z0 = 2 * n, W = 2 * n + 2;
    const pivot = (r, e) => { const d = T[r][e]; for (let j = 0; j < W; j++) T[r][j] /= d; for (let i = 0; i < n; i++) if (i !== r) { const f = T[i][e]; if (f !== 0) for (let j = 0; j < W; j++) T[i][j] -= f * T[r][j]; } };
    let r = 0; for (let i = 1; i < n; i++) if (q[i] < q[r]) r = i;
    pivot(r, z0); let leaving = basis[r]; basis[r] = z0;
    for (let it = 0; it < maxIter; it++) {
      const entering = leaving < n ? leaving + n : leaving - n;
      let best = Infinity, cand = [];
      for (let i = 0; i < n; i++) if (T[i][entering] > tol) { const rt = T[i][W - 1] / T[i][entering]; if (rt < best - 1e-12) { best = rt; cand = [i]; } else if (rt <= best + 1e-12) cand.push(i); }
      if (!cand.length) return { z: Array(n).fill(0), ok: false };
      const zr = cand.find((i) => basis[i] === z0); r = zr !== undefined ? zr : cand[0];
      pivot(r, entering); leaving = basis[r]; basis[r] = entering;
      if (leaving === z0) { const z = Array(n).fill(0); basis.forEach((b, i) => { if (b >= n && b < 2 * n) z[b - n] = T[i][W - 1]; }); return { z, ok: true }; }
    }
    return { z: Array(n).fill(0), ok: false };
  }
  function lcpResidual(M, q, z) {
    let r = 0; const w = M.map((row, i) => dot(row, z) + q[i]);
    for (let i = 0; i < q.length; i++) r = Math.max(r, -Math.min(z[i], 0), -Math.min(w[i], 0), Math.abs(z[i] * w[i]));
    return r;
  }

  // ---------------------------------------------------------------------------------------------- plant
  /* Truth step, assembled independently in impulse units (as lcs_toy.Plant): Lemke, Anitescu QP fallback. */
  function plantStep(model, x, u, p) {
    const nq = model.nq, dt = p.dt, q = x.slice(0, nq), v = x.slice(nq);
    const Minv = inv2(model.mass(p)), { f0, Bd, Bq } = model.forces(p);
    const fu = f0.map((f, i) => f - dot(Bd[i], v) + dot(Bq[i], u));
    const vstar = v.map((vi, i) => vi + dt * dot(Minv[i], fu));
    const cts = model.contacts(q, p), lay = lamLayout(cts), nl = lay.length;
    const G = Array.from({ length: nq }, () => Array(nl).fill(0));
    lay.forEach(([i, k], j) => { const ct = cts[i]; for (let r = 0; r < nq; r++) G[r][j] = k === "n" ? ct.Jn[r] : k === "t+" ? ct.Jt[r] : k === "t-" ? -ct.Jt[r] : 0; });
    const Rm = Array.from({ length: nl }, () => Array(nq).fill(0)), Ml = Array.from({ length: nl }, () => Array(nl).fill(0)), rr = Array(nl).fill(0);
    const idx = {}; lay.forEach(([i, k], j) => { idx[i + k] = j; });
    lay.forEach(([i, k], j) => {
      const ct = cts[i];
      if (k === "n") { Rm[j] = ct.Jn.slice(); rr[j] = ct.phi / dt; Ml[j][j] += p.soft / dt; }
      else if (k === "t+" || k === "t-") { const s = k === "t+" ? 1 : -1; Rm[j] = ct.Jt.map((a) => s * a); Ml[j][idx[i + "gam"]] += 1; }
      else { Ml[j][idx[i + "t+"]] -= 1; Ml[j][idx[i + "t-"]] -= 1; if (ct.Jn) Ml[j][idx[i + "n"]] += ct.mu; else rr[j] = ct.mu * ct.load * dt; }
    });
    const MG = Minv.map((row) => G[0].map((_, j) => dot(row, G.map((g) => g[j]))));
    for (let i = 0; i < nl; i++) for (let j = 0; j < nl; j++) Ml[i][j] += dot(Rm[i], MG.map((r) => r[j]));
    const ql = Rm.map((r, i) => dot(r, vstar) + rr[i]);
    let { z: pimp, ok } = lemke(Ml, ql);
    if (!ok || lcpResidual(Ml, ql, pimp) > 1e-7) { pimp = anitescu(cts, lay, Minv, vstar, dt); ok = false; }
    const dvp = mv(MG, pimp);
    const vplus = vstar.map((vi, i) => vi + dvp[i]);
    const qplus = q.map((qi, i) => qi + dt * vplus[i]);
    return { x: [...qplus, ...vplus], lam: pimp.map((pi) => pi / dt), ok };
  }
  function anitescu(cts, lay, Minv, vstar, dt) {
    const gens = [], r = [], lo = [], hi = [], owner = [];
    cts.forEach((ct, i) => {
      if (ct.Jn) {
        const dirs = ct.Jt ? [ct.Jn.map((a, k) => a + ct.mu * ct.Jt[k]), ct.Jn.map((a, k) => a - ct.mu * ct.Jt[k])] : [ct.Jn];
        dirs.forEach((g, k) => { gens.push(g); r.push(ct.phi / dt); lo.push(0); hi.push(Infinity); owner.push([i, k]); });
      } else if (ct.Jt) { gens.push(ct.Jt); r.push(0); const lim = ct.mu * ct.load * dt; lo.push(-lim); hi.push(lim); owner.push([i, "box"]); }
    });
    const ng = gens.length;
    const P = zeros(ng, ng);
    for (let a = 0; a < ng; a++) for (let b = 0; b < ng; b++) P[a][b] = dot(gens[a], mv(Minv, gens[b])) + (a === b ? 1e-12 : 0);
    const qv = Float64Array.from(gens.map((g, a) => dot(g, vstar) + r[a]));
    const C = zeros(ng, ng); for (let a = 0; a < ng; a++) C[a][a] = 1;
    const b = qpSolve(P, qv, C, Float64Array.from(lo), Float64Array.from(hi), null, { epsAbs: 1e-10, epsRel: 1e-10, maxIter: 20000 }).x;
    const idx = {}; lay.forEach(([i, k], j) => { idx[i + k] = j; });
    const pimp = Array(lay.length).fill(0);
    const force = Array(vstar.length).fill(0); gens.forEach((g, a) => g.forEach((gv, k) => { force[k] += gv * b[a]; }));
    const vplus = vstar.map((vi, i) => vi + dot(Minv[i], force));
    owner.forEach(([i, k], a) => {
      const ct = cts[i];
      if (k === "box") { pimp[idx[i + "t+"]] += Math.max(b[a], 0); pimp[idx[i + "t-"]] += Math.max(-b[a], 0); }
      else { pimp[idx[i + "n"]] += b[a]; if (ct.Jt) pimp[idx[i + (k === 0 ? "t+" : "t-")]] += ct.mu * b[a]; }
    });
    cts.forEach((ct, i) => { if (ct.Jt) pimp[idx[i + "gam"]] = Math.abs(dot(ct.Jt, vplus)) * dt; });
    return pimp;
  }

  // ---------------------------------------------------------------------------------------------- C3
  function c3Solve(lcs, x0, cost, cfg) {
    const t0 = (typeof performance !== "undefined" ? performance : Date).now();
    const { A, B, D, d, E, F, H, c } = lcs;
    const nx = A.length, nu = B[0].length, nl = D[0].length, N = cfg.N, ns = nu + nl, n = N * ns;
    // condensed prediction: x_k = Sx[k] w + sx[k] (k = 0..N), eta_k = Se[k] w + se[k] (k = 0..N-1)
    const Sx = [zeros(nx, n)], sx = [Float64Array.from(x0)];
    for (let k = 0; k < N; k++) {
      const S = matmul(A, Sx[k]), s = Float64Array.from(mv(A, sx[k]).map((v, i) => v + d[i]));
      for (let i = 0; i < nx; i++) { for (let j = 0; j < nu; j++) S[i][k * ns + j] += B[i][j]; for (let j = 0; j < nl; j++) S[i][k * ns + nu + j] += D[i][j]; }
      Sx.push(S); sx.push(s);
    }
    const Se = [], se = [];
    for (let k = 0; k < N; k++) {
      const S = matmul(E, Sx[k]), s = Float64Array.from(mv(E, sx[k]).map((v, i) => v + c[i]));
      for (let i = 0; i < nl; i++) { for (let j = 0; j < nu; j++) S[i][k * ns + j] += H[i][j]; for (let j = 0; j < nl; j++) S[i][k * ns + nu + j] += F[i][j]; }
      Se.push(S); se.push(s);
    }
    // cost
    const P = zeros(n, n), q = vzeros(n);
    for (let k = 1; k <= N; k++) {
      const Wk = (k === N ? cost.Qf : cost.Q).map((r) => r.slice()), gk = Array(nx).fill(0);
      const QW = k === N ? cost.Qf : cost.Q;
      const Qxg = mv(QW, cost.xg); for (let i = 0; i < nx; i++) gk[i] -= 2 * Qxg[i];
      for (const t of cost.lin) for (let i = 0; i < nx; i++) { gk[i] -= 2 * t.w * t.b * t.a[i]; for (let j = 0; j < nx; j++) Wk[i][j] += t.w * t.a[i] * t.a[j]; }
      const WS = matmul(Wk, Sx[k]);
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { let s = 0; for (let r = 0; r < nx; r++) s += Sx[k][r][i] * WS[r][j]; P[i][j] += 2 * s; }
      const lin = mv(Wk, sx[k]).map((v, i) => 2 * v + gk[i]);
      const add = matTvec(Sx[k], lin, n); for (let i = 0; i < n; i++) q[i] += add[i];
    }
    for (let k = 0; k < N; k++) for (let i = 0; i < nu; i++) for (let j = 0; j < nu; j++) P[k * ns + i][k * ns + j] += 2 * cost.R[i][j];
    // stacked eta map and the ADMM metric pieces
    const SeAll = [], seAll = []; for (let k = 0; k < N; k++) for (let i = 0; i < nl; i++) { SeAll.push(Se[k][i]); seAll.push(se[k][i]); }
    const ne = SeAll.length;
    const SeTSe = zeros(n, n);
    for (const r of SeAll) for (let i = 0; i < n; i++) { const a = r[i]; if (a === 0) continue; for (let j = 0; j < n; j++) SeTSe[i][j] += a * r[j]; }
    const lamIdx = []; for (let k = 0; k < N; k++) for (let i = 0; i < nl; i++) lamIdx.push(k * ns + nu + i);
    // constraints: lam >= 0, eta >= 0 (optional), |u| <= u_max
    const C = [], lo = [], hi = [];
    for (const j of lamIdx) { const r = vzeros(n); r[j] = 1; C.push(r); lo.push(0); hi.push(Infinity); }
    if (cfg.eta_nonneg) SeAll.forEach((r, i) => { C.push(Float64Array.from(r)); lo.push(-seAll[i]); hi.push(Infinity); });
    for (let k = 0; k < N; k++) for (let i = 0; i < nu; i++) { const r = vzeros(n); r[k * ns + i] = 1; C.push(r); lo.push(-cfg.u_max); hi.push(cfg.u_max); }
    const lo64 = Float64Array.from(lo), hi64 = Float64Array.from(hi);
    // ADMM in consensus form: blocks per stage k in consensus depend on the projection (PROJ_BLOCKS)
    const proj = cfg.projection || "c3plus", blocks = PROJ_BLOCKS[proj];
    const gx = cfg.g_x, gu = cfg.g_u, gl = 1.0, ge = cfg.w_eta;
    const Mc = zeros(n, n); // consensus metric in w
    if (blocks.lam) for (const j of lamIdx) Mc[j][j] += gl;
    if (blocks.eta) for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) Mc[i][j] += ge * SeTSe[i][j];
    if (blocks.u) for (let k = 0; k < N; k++) for (let i = 0; i < nu; i++) Mc[k * ns + i][k * ns + i] += gu;
    if (blocks.x) for (let k = 1; k < N; k++) { const S = Sx[k]; for (const r of S) for (let i = 0; i < n; i++) { const a = r[i] * gx; if (a === 0) continue; for (let j = 0; j < n; j++) Mc[i][j] += a * r[j]; } }
    const blk = () => ({ x: Array.from({ length: N }, () => vzeros(nx)), u: Array.from({ length: N }, () => vzeros(nu)), l: Array.from({ length: N }, () => vzeros(nl)), e: Array.from({ length: N }, () => vzeros(nl)) });
    let dl = blk(), om = blk();
    let rho = cfg.rho0;
    let w = null, warm = null, z = null;
    const violHist = [], compHist = [];
    let qpIters = 0;
    const projWarm = Array(N).fill(null);
    for (let it = 0; it < cfg.admm_iters; it++) {
      const Pk = P.map((r, i) => Float64Array.from(r, (v, j) => v + rho * Mc[i][j])), qk = Float64Array.from(q);
      for (let k = 0; k < N; k++) {
        if (blocks.lam) for (let i = 0; i < nl; i++) qk[k * ns + nu + i] -= rho * gl * (dl.l[k][i] - om.l[k][i]);
        if (blocks.u) for (let i = 0; i < nu; i++) qk[k * ns + i] -= rho * gu * (dl.u[k][i] - om.u[k][i]);
        if (blocks.eta) { const t = se[k].map((v, i) => v - (dl.e[k][i] - om.e[k][i])); const a = matTvec(Se[k], t, n); for (let i = 0; i < n; i++) qk[i] += rho * ge * a[i]; }
        if (blocks.x && k > 0) { const t = sx[k].map((v, i) => v - (dl.x[k][i] - om.x[k][i])); const a = matTvec(Sx[k], t, n); for (let i = 0; i < n; i++) qk[i] += rho * gx * a[i]; }
      }
      const res = qpSolve(Pk, qk, C, lo64, hi64, warm);
      qpIters += res.iters;
      w = res.x; warm = { x: res.x, y: res.y };
      // z blocks of the QP solution
      z = blk();
      for (let k = 0; k < N; k++) {
        z.x[k] = k === 0 ? Float64Array.from(x0) : Float64Array.from(mv(Sx[k], w).map((v, i) => v + sx[k][i]));
        z.u[k] = Float64Array.from(w.slice(k * ns, k * ns + nu)); z.l[k] = Float64Array.from(w.slice(k * ns + nu, (k + 1) * ns));
        z.e[k] = Float64Array.from(mv(Se[k], w).map((v, i) => v + se[k][i]));
      }
      // projection of z + omega, stage by stage
      let viol = 0, comp = 0;
      for (let k = 0; k < N; k++) {
        const v = { x: z.x[k].map((a, i) => a + om.x[k][i]), u: z.u[k].map((a, i) => a + om.u[k][i]), l: z.l[k].map((a, i) => a + om.l[k][i]), e: z.e[k].map((a, i) => a + om.e[k][i]) };
        if (k === 0) v.x = Float64Array.from(x0);
        const d = PROJECTIONS[proj](lcs, v, k === 0, cfg, gl, projWarm, k);
        for (const b of ["x", "u", "l", "e"]) {
          const inC = b === "x" ? blocks.x && k > 0 : b === "u" ? blocks.u : b === "l" ? blocks.lam : blocks.eta;
          if (inC) for (let i = 0; i < d[b].length; i++) { om[b][k][i] += z[b][k][i] - d[b][i]; viol = Math.max(viol, Math.abs(z[b][k][i] - d[b][i])); }
          dl[b][k] = Float64Array.from(d[b]);
        }
        for (let i = 0; i < nl; i++) comp = Math.max(comp, Math.min(Math.max(z.l[k][i], 0), Math.max(z.e[k][i], 0)), -Math.min(z.l[k][i], 0), -Math.min(z.e[k][i], 0));
      }
      violHist.push(viol); compHist.push(comp);
      rho *= cfg.rho_growth;
      if (cfg.dual_rescale) for (const b of ["x", "u", "l", "e"]) for (const a of om[b]) for (let i = 0; i < a.length; i++) a[i] /= cfg.rho_growth;
    }
    const X = Sx.map((S, k) => Array.from(mv(S, w).map((v, i) => v + sx[k][i])));
    const U = [], Lam = [], Eta = [], LamP = [];
    let comp = 0;
    for (let k = 0; k < N; k++) {
      U.push(Array.from(z.u[k])); Lam.push(Array.from(z.l[k])); Eta.push(Array.from(z.e[k])); LamP.push(Array.from(dl.l[k]));
      for (let i = 0; i < nl; i++) comp = Math.max(comp, Math.abs(Lam[k][i] * Eta[k][i]));
    }
    const t1 = (typeof performance !== "undefined" ? performance : Date).now();
    return { u0: U[0], X, U, Lam, Eta, LamProj: LamP, viol: violHist[violHist.length - 1], violHist, compHist, comp, time: (t1 - t0) / 1000, qpIters };
  }

  // ---------------------------------------------------------------------------------------------- projections
  /* Each takes the stage target v = z + omega = {x, u, l, e} and returns delta = {x, u, l, e} with e = the eta
   * consistent with (x, u, l) where the method defines it. xFixed: stage 0 (x = x0 is not a decision). */
  const PROJ_BLOCKS = {
    c3plus: { lam: true, eta: true },          // dairlib C3Plus: x, u pass through
    miqp: { x: true, u: true, lam: true },     // dairlib C3MIQP (exact; enumerated here instead of big-M + Gurobi)
    qp: { x: true, u: true, lam: true },       // dairlib C3QP (convex relaxation, complementarity not enforced)
    lemke: { lam: true },                      // sandbox only: physics forces for the planned x, u
  };
  const etaOf = (lcs, x, u, l) => lcs.c.map((c, i) => c + dot(lcs.E[i], x) + dot(lcs.H[i], u) + dot(lcs.F[i], l));
  function projC3plus(lcs, v, xFixed, cfg, gl) {
    const nl = v.l.length, l = vzeros(nl), e = vzeros(nl);
    for (let i = 0; i < nl; i++) {
      const a = v.l[i], b = v.e[i];
      const costA = gl * Math.min(a, 0) ** 2 + cfg.w_eta * b * b, costB = gl * a * a + cfg.w_eta * Math.min(b, 0) ** 2;
      if (costA <= costB) l[i] = Math.max(a, 0); else e[i] = Math.max(b, 0);
    }
    return { x: v.x, u: v.u, l, e };
  }
  function projLemke(lcs, v) {
    const q = lcs.c.map((c, i) => c + dot(lcs.E[i], v.x) + dot(lcs.H[i], v.u));
    const { z, ok } = lemke(lcs.F, q);
    const l = ok ? z : Array.from(v.l, (a) => Math.max(a, 0));
    return { x: v.x, u: v.u, l: Float64Array.from(l), e: Float64Array.from(etaOf(lcs, v.x, v.u, l)) };
  }
  // stage variables y = [x (if free), u, lam]; gap(y) = G y + g0
  function stageVars(lcs, v, xFixed, cfg, gl) {
    const nx = v.x.length, nu = v.u.length, nl = v.l.length, ox = xFixed ? 0 : nx, ny = ox + nu + nl;
    const t = vzeros(ny), W = vzeros(ny);
    for (let i = 0; i < ox; i++) { t[i] = v.x[i]; W[i] = cfg.g_x; }
    for (let i = 0; i < nu; i++) { t[ox + i] = v.u[i]; W[ox + i] = cfg.g_u; }
    for (let i = 0; i < nl; i++) { t[ox + nu + i] = v.l[i]; W[ox + nu + i] = gl; }
    const G = lcs.E.map((r, i) => { const g = vzeros(ny); for (let j = 0; j < ox; j++) g[j] = r[j]; for (let j = 0; j < nu; j++) g[ox + j] = lcs.H[i][j]; for (let j = 0; j < nl; j++) g[ox + nu + j] = lcs.F[i][j]; return g; });
    const g0 = lcs.c.map((c, i) => c + (xFixed ? dot(lcs.E[i], v.x) : 0));
    const unpack = (y) => {
      const x = xFixed ? Float64Array.from(v.x) : Float64Array.from(y.slice(0, nx));
      const u = Float64Array.from(y.slice(ox, ox + nu)), l = Float64Array.from(y.slice(ox + nu));
      return { x, u, l, e: Float64Array.from(etaOf(lcs, x, u, l)) };
    };
    return { ny, ox, nu, nl, t, W, G, g0, unpack };
  }
  function solveSmall(S, b) { // Gaussian elimination with partial pivoting; returns null if singular
    const m = b.length, A = S.map((r, i) => [...r, b[i]]);
    for (let c = 0; c < m; c++) {
      let p = c; for (let r = c + 1; r < m; r++) if (Math.abs(A[r][c]) > Math.abs(A[p][c])) p = r;
      if (Math.abs(A[p][c]) < 1e-12) return null;
      [A[c], A[p]] = [A[p], A[c]];
      for (let r = c + 1; r < m; r++) { const f = A[r][c] / A[c][c]; if (f) for (let j = c; j <= m; j++) A[r][j] -= f * A[c][j]; }
    }
    const x = Array(m).fill(0);
    for (let r = m - 1; r >= 0; r--) { let s = A[r][m]; for (let j = r + 1; j < m; j++) s -= A[r][j] * x[j]; x[r] = s / A[r][r]; }
    return x;
  }
  /* MIQP projection: min sum W (y - t)^2 s.t. lam >= 0, gap >= 0, lam _|_ gap. Exact by active-set enumeration:
   * per pair {lam_i = 0}, {gap_i = 0} or both; each pattern is an equality-constrained QP (closed form); the best
   * pattern whose solution satisfies the remaining inequalities is the global optimum. */
  function projMIQP(lcs, v, xFixed, cfg, gl) {
    const S = stageVars(lcs, v, xFixed, cfg, gl), { ny, ox, nu, nl, t, W, G, g0 } = S;
    let best = null, bestCost = Infinity;
    const npat = 3 ** nl;
    for (let pat = 0; pat < npat; pat++) {
      const rows = [], rhs = [];
      let code = pat; const mode = [];
      for (let i = 0; i < nl; i++) { mode.push(code % 3); code = Math.floor(code / 3); }
      for (let i = 0; i < nl; i++) {
        if (mode[i] !== 1) { const r = vzeros(ny); r[ox + nu + i] = 1; rows.push(r); rhs.push(0); }
        if (mode[i] !== 0) { rows.push(G[i]); rhs.push(-g0[i]); }
      }
      const m = rows.length;
      const Smat = Array.from({ length: m }, (_, a) => Array.from({ length: m }, (_, b) => { let s = 0; for (let j = 0; j < ny; j++) s += rows[a][j] * rows[b][j] / W[j]; return s; }));
      const bvec = rows.map((r, a) => rhs[a] - dot(r, t));
      const mu = solveSmall(Smat, bvec);
      if (!mu) continue;
      const y = Float64Array.from(t);
      for (let a = 0; a < m; a++) for (let j = 0; j < ny; j++) y[j] += rows[a][j] * mu[a] / W[j];
      let ok = true;
      for (let i = 0; i < nl && ok; i++) { if (y[ox + nu + i] < -1e-9) ok = false; if (dot(G[i], y) + g0[i] < -1e-9) ok = false; }
      if (!ok) continue;
      let cst = 0; for (let j = 0; j < ny; j++) cst += W[j] * (y[j] - t[j]) ** 2;
      if (cst < bestCost) { bestCost = cst; best = y; }
    }
    return best ? S.unpack(best) : projLemke(lcs, v);
  }
  /* QP projection (after dairlib C3QP): min 1/2 sum W (y - t)^2 + kappa/2 lam' F lam  s.t. lam >= 0, gap >= 0.
   * No complementarity constraint; lam' F lam is the part of lam' eta that depends on lam alone, so it discourages
   * force where it would also open the gap. (dairlib replaces the lam weight by alpha F; with the Stewart-Trinkle
   * slip variable gamma, whose F column has zero symmetric part, that QP is unbounded, so the lam weight stays.) */
  function projQP(lcs, v, xFixed, cfg, gl, warmArr, k) {
    const S = stageVars(lcs, v, xFixed, cfg, gl), { ny, ox, nu, nl, t, W, G, g0 } = S;
    const P = zeros(ny, ny), q = vzeros(ny);
    for (let j = 0; j < ny; j++) { P[j][j] = W[j]; q[j] = -W[j] * t[j]; }
    for (let i = 0; i < nl; i++) for (let j = 0; j < nl; j++) P[ox + nu + i][ox + nu + j] += cfg.qp_kappa * 0.5 * (lcs.F[i][j] + lcs.F[j][i]);
    const C = [], lo = [], hi = [];
    for (let i = 0; i < nl; i++) { const r = vzeros(ny); r[ox + nu + i] = 1; C.push(r); lo.push(0); hi.push(Infinity); }
    for (let i = 0; i < nl; i++) { C.push(Float64Array.from(G[i])); lo.push(-g0[i]); hi.push(Infinity); }
    const res = qpSolve(P, q, C, Float64Array.from(lo), Float64Array.from(hi), warmArr[k], { epsAbs: 1e-8, epsRel: 1e-8 });
    warmArr[k] = { x: res.x, y: res.y };
    return S.unpack(res.x);
  }
  const PROJECTIONS = { c3plus: projC3plus, miqp: projMIQP, qp: projQP, lemke: projLemke };

  // ---------------------------------------------------------------------------------------------- modes
  function contactModes(lcs, lam, fTol = 1e-3, vTol = 1e-3) {
    const out = {};
    lcs.contacts.forEach((ct) => {
      const k = {}; lcs.contactIdx[ct.name].forEach((j) => { k[lcs.lamLabels[j].split(".")[1]] = j; });
      const fn = "n" in k ? lam[k.n] : ct.load;
      out[ct.name] = fn < fTol ? "open" : !("gam" in k) ? "contact" : lam[k.gam] > vTol ? "slide" : "stick";
    });
    return out;
  }
  function contactForces(lcs, lam) {
    const out = {};
    lcs.contacts.forEach((ct) => {
      const k = {}; lcs.contactIdx[ct.name].forEach((j) => { k[lcs.lamLabels[j].split(".")[1]] = j; });
      out[ct.name] = { n: "n" in k ? lam[k.n] : ct.load, t: "t+" in k ? lam[k["t+"]] - lam[k["t-"]] : 0 };
    });
    return out;
  }

  // ---------------------------------------------------------------------------------------------- closed loop
  class Sandbox {
    constructor(opts = {}) {
      this.model = Push1D;
      this.pModel = Object.assign({}, DEFAULTS.params, opts.pModel);
      this.pPlant = Object.assign({}, DEFAULTS.params, opts.pPlant);
      this.c3 = Object.assign({}, DEFAULTS.c3, opts.c3);
      this.cost = Object.assign({}, DEFAULTS.cost, opts.cost);
      this.reset();
    }
    reset(x0) {
      this.x = x0 ? x0.slice() : this.model.x0(this.pPlant);
      this.t = 0; this.hist = []; this.last = null; this.lcs = null;
    }
    solve() {
      this.lcs = buildLCS(this.model, this.x, this.pModel);
      const info = c3Solve(this.lcs, this.x, this.model.cost(this.cost, this.pModel), this.c3);
      info.planModes = info.LamProj.map((l) => contactModes(this.lcs, l));
      this.last = info;
      return info;
    }
    /* One control period. u given: hand control (no C3); else C3 chooses u. */
    step(uHand) {
      const info = uHand === undefined ? this.solve() : null;
      const u = uHand === undefined ? info.u0 : [uHand];
      const pp = Object.assign({}, this.pPlant, { dt: this.pModel.dt });
      const lcsP = buildLCS(this.model, this.x, pp);
      const r = plantStep(this.model, this.x, u, pp);
      this.hist.push({ t: this.t, x: this.x.slice(), u: u.slice(), lam: r.lam, forces: contactForces(lcsP, r.lam), modes: contactModes(lcsP, r.lam),
        viol: info ? info.viol : NaN, comp: info ? info.comp : NaN, compLast: info && info.compHist ? info.compHist[info.compHist.length - 1] : NaN, time: info ? info.time : NaN, lcsP });
      this.x = r.x; this.t += this.pModel.dt;
      if (uHand !== undefined) this.lcs = buildLCS(this.model, this.x, this.pModel);
      return info;
    }
    summary() {
      const xs = this.hist.map((h) => h.x[0]); const times = this.hist.map((h) => h.time).filter((v) => !isNaN(v)).sort((a, b) => a - b);
      return { x_err_mm: 1000 * (this.x[0] - this.cost.goal), x_c_max_mm: 1000 * Math.max(...xs, this.x[0]), solve_ms_med: times.length ? 1000 * times[Math.floor(times.length / 2)] : 0,
        viol_med: (() => { const v = this.hist.map((h) => h.viol).filter((a) => !isNaN(a)).sort((a, b) => a - b); return v.length ? v[Math.floor(v.length / 2)] : NaN; })() };
    }
  }

  const api = { DEFAULTS, Push1D, buildLCS, lemke, lcpResidual, plantStep, c3Solve, qpSolve, contactModes, contactForces, Sandbox, PROJECTIONS, PROJ_BLOCKS };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.LCSCore = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
