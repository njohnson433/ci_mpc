// One-step (N = 1) pusher-box QP of scripts/derivations/pusher_box_qp_n1.py, solved in the browser.
// z = [x, q, v_p, v, u, lam, lam+, lam-, eta, eta+, eta-]; zero initial state.
//   cost  Qq (q - q_ref)^2 + Qvp v_p^2 + Qv v^2 + R u^2 + ap lam^2 + at (lam+^2 + lam-^2) + bp eta^2 + bt (eta+^2 + eta-^2)
//   (the whiteboard has one Q for Qq = Qvp = Qv)
// Contact models:
//   "penalty": the whiteboard QP, no sign / complementarity constraints (one linear KKT solve).
//   "comp":    exact complementarity 0 <= lam_i _|_ eta_i >= 0 for the 3 pairs, solved by enumerating, per pair,
//              {eta = 0, lam >= 0}, {lam = 0, eta >= 0}, {both 0}: 27 equality-constrained QPs, keep the cheapest feasible.
//              The penalty terms still apply as written.
(function (root) {
  const NAMES = ['x', 'q', 'v_p', 'v', 'u', 'lambda', 'lambda_+', 'lambda_-', 'eta', 'eta_+', 'eta_-'];
  const PAIRS = [[5, 8, 'pusher'], [6, 9, 'table +'], [7, 10, 'table −']];
  const DEFAULTS = { dt: 0.01, m: 1.0, mp: 0.5, mu: 0.5, g: 9.81, Qq: 10, Qvp: 10, Qv: 10, R: 0.1,
    ap: 1e-3, at: 1e-3, bp: 1, bt: 1, phi0: 0, qref: 0.1 };

  function solveLinear(M, rhs) {            // Gaussian elimination, partial pivoting (M is n x n, copied)
    const n = rhs.length, A = M.map((r, i) => [...r, rhs[i]]);
    for (let c = 0; c < n; c++) {
      let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(A[r][c]) > Math.abs(A[p][c])) p = r;
      if (Math.abs(A[p][c]) < 1e-14) return null;
      [A[c], A[p]] = [A[p], A[c]];
      for (let r = c + 1; r < n; r++) { const f = A[r][c] / A[c][c]; if (f) for (let k = c; k <= n; k++) A[r][k] -= f * A[c][k]; }
    }
    const x = new Array(n).fill(0);
    for (let r = n - 1; r >= 0; r--) { let s = A[r][n]; for (let k = r + 1; k < n; k++) s -= A[r][k] * x[k]; x[r] = s / A[r][r]; }
    return x;
  }

  function problem(p) {
    const { dt, m, mp, mu, g } = p;
    const P = [0, p.Qq, p.Qvp, p.Qv, p.R, p.ap, p.at, p.at, p.bp, p.bt, p.bt];
    const c = new Array(11).fill(0); c[1] = -2 * p.Qq * p.qref;
    const rows = [], b = [];
    const row = (coef, rhs) => { const r = new Array(11).fill(0); for (const k in coef) r[k] = coef[k]; rows.push(r); b.push(rhs); };
    row({ 2: 1, 4: -dt, 5: dt / mp }, 0);                                   // v_p = dt (u - lam / m_p)
    row({ 3: 1, 5: -dt / m, 6: -dt * mu / m, 7: dt * mu / m }, 0);           // v = dt/m (lam + mu (lam+ - lam-))
    row({ 0: 1, 2: -dt }, 0);                                               // x = dt v_p
    row({ 1: 1, 3: -dt }, 0);                                               // q = dt v
    row({ 8: 1, 3: -1, 2: 1 }, p.phi0 / dt);                                // eta = phi0/dt + v - v_p
    row({ 9: 1, 6: -dt / m, 7: -dt / m, 3: -mu }, -dt * g);                 // eta+ = w + mu v
    row({ 10: 1, 6: -dt / m, 7: -dt / m, 3: mu }, -dt * g);                 // eta- = w - mu v
    return { P, c, rows, b };
  }

  function eqQP(pr, extraZero) {           // min z'Pz + c'z  s.t. rows z = b, z_k = 0 for k in extraZero
    const rows = pr.rows.slice(), b = pr.b.slice();
    for (const k of extraZero) { const r = new Array(11).fill(0); r[k] = 1; rows.push(r); b.push(0); }
    const ne = rows.length, n = 11 + ne;
    const K = Array.from({ length: n }, () => new Array(n).fill(0)), rhs = new Array(n).fill(0);
    for (let i = 0; i < 11; i++) { K[i][i] = 2 * pr.P[i] + 1e-12; rhs[i] = -pr.c[i]; }
    for (let j = 0; j < ne; j++) for (let i = 0; i < 11; i++) { K[i][11 + j] = rows[j][i]; K[11 + j][i] = rows[j][i]; }
    for (let j = 0; j < ne; j++) rhs[11 + j] = b[j];
    const y = solveLinear(K, rhs);
    if (!y) return null;
    const z = y.slice(0, 11);
    z.nu = y.slice(11, 18);   // multipliers of the 7 dynamics / gap equations (L = C + sum nu_i h_i)
    // infeasible mode combinations (e.g. both friction edges active while sliding) give a singular KKT matrix that
    // elimination does not always flag: reject any solution that does not satisfy its own constraints
    for (let j = 0; j < ne; j++) {
      let r = -b[j], s = Math.abs(b[j]);
      for (let i = 0; i < 11; i++) { r += rows[j][i] * z[i]; s += Math.abs(rows[j][i] * z[i]); }
      if (Math.abs(r) > 1e-9 * (1 + s)) return null;
    }
    return z;
  }

  function terms(p, z) {
    return {
      'Q·(q−q_ref)²': p.Qq * (z[1] - p.qref) ** 2, 'Q·v_p²': p.Qvp * z[2] ** 2, 'Q·v²': p.Qv * z[3] ** 2,
      'R·u²': p.R * z[4] ** 2, 'α_p·λ²': p.ap * z[5] ** 2, 'α_t·(λ₊²+λ₋²)': p.at * (z[6] ** 2 + z[7] ** 2),
      'β_p·η²': p.bp * z[8] ** 2, 'β_t·(η₊²+η₋²)': p.bt * (z[9] ** 2 + z[10] ** 2),
    };
  }

  function solve(params, model) {
    const p = Object.assign({}, DEFAULTS, params), pr = problem(p);
    let best = null, modes = null;
    if (model === 'comp') {
      const tol = 1e-9;
      for (let k = 0; k < 27; k++) {
        const ms = [k % 3, Math.floor(k / 3) % 3, Math.floor(k / 9)];  // 0 contact (eta=0), 1 separate (lam=0), 2 both
        const zero = [];
        ms.forEach((mo, i) => { const [l, e] = PAIRS[i]; if (mo !== 1) zero.push(e); if (mo !== 0) zero.push(l); });
        const z = eqQP(pr, zero); if (!z) continue;
        const ok = ms.every((mo, i) => { const [l, e] = PAIRS[i]; return (mo === 0 ? z[l] >= -tol : true) && (mo === 1 ? z[e] >= -tol : true); });
        if (!ok) continue;
        const J = Object.values(terms(p, z)).reduce((a, v) => a + v, 0);
        if (!best || J < best.J - 1e-15) best = { z, J }, modes = ms;
      }
    } else {
      const z = eqQP(pr, []);
      best = { z, J: Object.values(terms(p, z)).reduce((a, v) => a + v, 0) };
    }
    const z = best.z, out = {};
    NAMES.forEach((nm, i) => out[nm] = z[i]);
    z.nu.forEach((v, i) => out['nu' + i] = v);
    out.w = -p.dt * p.g + p.dt / p.m * (z[6] + z[7]);
    out.J = best.J;
    out.terms = terms(p, z);
    out.modes = modes ? modes.map((mo, i) => PAIRS[i][2] + ': ' + ['contact', 'separated', 'touching, no force'][mo]) : null;
    return out;
  }

  // The weight ratios that decide the behaviour (N = 1, zero initial state); see the page text.
  function ratios(params) {
    const p = Object.assign({}, DEFAULTS, params);
    return {
      tableShare: 4 * p.bt * p.dt ** 2 / (p.at * p.m ** 2 + 4 * p.bt * p.dt ** 2),       // s*/mg (penalty, exact)
      uOverLam: p.R / (p.ap * p.mp ** 2),          // price of pusher acceleration via u vs via lam
      vCap: p.Qq * p.dt * p.qref / (p.Qv + p.Qq * p.dt ** 2),   // box speed if the box were free to move [m/s]
      gapVel: p.phi0 / p.dt,                       // the gap as eta sees it [m/s]
      frictionVsPush: (p.ap * p.m ** 2) / (p.at * p.m ** 2 / (2 * p.mu ** 2)),  // box accel price: via lam / via friction
    };
  }


  // Why does the box move? Box momentum: m v / dt = lam + f, f = mu (lam+ - lam-) (table friction).
  //   0 stuck      |v| < vEps
  //   1 pushes     lam > 0 drives, friction resists (f opposes v)            <- physical
  //   2 assist     lam > 0 drives, friction also along v (partial artefact)
  //   3 friction   friction along v and |f| >= |lam| (table propels the box)  <- artefact
  //   4 pulls      lam < 0 (pusher attracts the box)                          <- artefact
  const REGIMES = ['stuck', 'pushes', 'push + friction assist', 'friction propulsion', 'pulls'];
  function classify(o, params, vEps = 1e-6) {
    const p = Object.assign({}, DEFAULTS, params), f = p.mu * (o['lambda_+'] - o['lambda_-']), sv = Math.sign(o.v);
    let code;
    if (Math.abs(o.v) < vEps) code = 0;
    else if (f * sv > 0 && Math.abs(f) >= Math.abs(o.lambda)) code = 3;
    else if (o.lambda < 0) code = 4;
    else if (f * sv > 0) code = 2;
    else code = 1;
    return { code, name: REGIMES[code], f, pushShare: Math.abs(o.v) < vEps ? 0 : o.lambda / (p.m * o.v / p.dt) };
  }

  const api = { solve, ratios, classify, REGIMES, DEFAULTS, NAMES };
  if (typeof module !== 'undefined') module.exports = api; else root.PBQP = api;
})(typeof window !== 'undefined' ? window : globalThis);
