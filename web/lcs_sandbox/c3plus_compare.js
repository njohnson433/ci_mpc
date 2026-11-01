// Fair C3+ comparison: our settings vs Push Anything code settings on the push (1D).
// usage (ONLY=ours,pa,... to pick setups): node c3plus_compare.js list  -> prints job count;  node c3plus_compare.js <i>  -> runs job i, prints JSON
const L = require('./lcs_core.js');
const CFG_ALL = {
  ours: { projection: 'c3plus', w_eta: 1 },
  pa:   { projection: 'c3plus', admm_iters: 4, rho_growth: 3, rho0: 0.4, g_eta_qp: 0.5, w_eta: 0.001, final_weight: 1000, final_contacts: ['stick'], passthrough_xu: false },
  pa_it10:{ projection: 'c3plus', admm_iters: 10, rho_growth: 3, rho0: 0.4, g_eta_qp: 0.5, w_eta: 0.001, final_weight: 1000, final_contacts: ['stick'], passthrough_xu: false },
  pa_g16:{ projection: 'c3plus', admm_iters: 4, rho_growth: 1.6, rho0: 0.4, g_eta_qp: 0.5, w_eta: 0.001, final_weight: 1000, final_contacts: ['stick'], passthrough_xu: false },
  pa_r01:{ projection: 'c3plus', admm_iters: 4, rho_growth: 3, rho0: 0.1, g_eta_qp: 0.5, w_eta: 0.001, final_weight: 1000, final_contacts: ['stick'], passthrough_xu: false },
  pa_fw1:{ projection: 'c3plus', admm_iters: 4, rho_growth: 3, rho0: 0.4, g_eta_qp: 0.5, w_eta: 0.001, final_weight: 1, final_contacts: ['stick'], passthrough_xu: false },
  pa_ge1:{ projection: 'c3plus', admm_iters: 4, rho_growth: 3, rho0: 0.4, g_eta_qp: 1, w_eta: 0.001, final_weight: 1000, final_contacts: ['stick'], passthrough_xu: false },
  ours_fw:{ projection: 'c3plus', w_eta: 1, final_weight: 1000, final_contacts: ['stick'] },
  pa_w1:{ projection: 'c3plus', admm_iters: 4, rho_growth: 3, rho0: 0.4, g_eta_qp: 0.5, w_eta: 1, final_weight: 1000, final_contacts: ['stick'], passthrough_xu: false },
};
const ONLY = process.env.ONLY ? process.env.ONLY.split(',') : Object.keys(CFG_ALL);
const CFG = Object.fromEntries(ONLY.map(k => [k, CFG_ALL[k]]));
const cases = [];
// tuning grid (our rho0 0.1 was chosen on this grid): model = plant, 3 s
for (const m of [0.05, 0.2, 0.5, 1.0]) for (const mu of [0.2, 0.4, 0.8])
  cases.push({ set: 'grid', name: `m${m} mu${mu}`, pM: { m_cube: m, mu_table: mu }, pP: { m_cube: m, mu_table: mu }, steps: 150 });
// held-out (fixed before running): model mismatch, other goals, other start gaps, Anitescu planner LCS, low mu; 4 s
const H = [
  ['mu model .3 / plant .5', { mu_table: 0.3 }, { mu_table: 0.5 }],
  ['mu model .5 / plant .3', { mu_table: 0.5 }, { mu_table: 0.3 }],
  ['m model .2 / plant .4', { m_cube: 0.2 }, { m_cube: 0.4 }],
  ['m model .4 / plant .2', { m_cube: 0.4 }, { m_cube: 0.2 }],
  ['mu 0.1', { mu_table: 0.1 }, { mu_table: 0.1 }],
  ['m .1 mu .6', { m_cube: 0.1, mu_table: 0.6 }, { m_cube: 0.1, mu_table: 0.6 }],
  ['anitescu planner', { formulation: 'anitescu' }, {}],
];
for (const [n, pM, pP] of H) cases.push({ set: 'held', name: n, pM, pP, steps: 200 });
for (const g of [0.05, 0.15, 0.2]) cases.push({ set: 'held', name: `goal ${g}`, cost: { goal: g }, steps: 200 });
for (const gap of [0.005, 0.05]) cases.push({ set: 'held', name: `gap ${gap}`, gap, steps: 200 });
const jobs = [];
for (const c of cases) for (const k of Object.keys(CFG)) jobs.push([k, c]);
if (process.argv[2] === 'list') { console.log(jobs.length); process.exit(0); }
const [k, c] = jobs[+process.argv[2]];
const sb = new L.Sandbox({ pModel: c.pM, pPlant: c.pP, c3: CFG[k], cost: c.cost });
if (c.gap !== undefined) sb.reset([0, -sb.pPlant.w / 2 - c.gap, 0, 0]);
for (let i = 0; i < c.steps; i++) sb.step();
const s = sb.summary();
console.log(JSON.stringify({ cfg: k, set: c.set, name: c.name, err: s.x_err_mm, max: s.x_c_max_mm, ms: s.solve_ms_med }));
