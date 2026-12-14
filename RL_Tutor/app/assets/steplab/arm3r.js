/* The planar 3R arm of the MuJoCo exercises (mujoco_3r/my_3r.py), written the way it
   was coded there: planar twists V = (ω, vx, vz), 3×3 poses [[R, p], [0, 1]],
   exp_planar, Ad_Planar, ad_planar, the Jacobians, Σ Jᵢᵀ𝒢ᵢJᵢ, the RNEA, forward
   dynamics, both IK methods and the four controllers.
   The arm moves in the x–z plane (z up, gravity −z). Angles from +x towards +z.
   L = [1, .8, .6] m, m = [2, 1.5, 1] kg, COM at mid-length, I = mL²/12.        */
(function (root) {
const A3 = {};
const L = A3.L = [1, .8, .6], m = A3.m = [2, 1.5, 1], g0 = A3.g0 = 9.81, n = 3;
A3.lc = L.map(x => x / 2); A3.I = m.map((mi, i) => mi * L[i] * L[i] / 12);

/* ---------- small linear algebra ---------- */
const mul = A3.mul = (A, B) => A.map(r => B[0].map((_, j) => r.reduce((s, x, k) => s + x * B[k][j], 0)));
const mv = A3.mv = (A, x) => A.map(r => r.reduce((s, a, k) => s + a * x[k], 0));
const tr = A3.tr = A => A[0].map((_, j) => A.map(r => r[j]));
const add = A3.add = (a, b) => a.map((x, i) => x + b[i]);
const sub = A3.sub = (a, b) => a.map((x, i) => x - b[i]);
const scl = A3.scl = (a, k) => a.map(x => x * k);
const dot = A3.dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
const eye = A3.eye = k => Array.from({ length: k }, (_, i) => Array.from({ length: k }, (_, j) => +(i === j)));
const fromCols = A3.fromCols = c => c[0].map((_, i) => c.map(col => col[i]));
const madd = (A, B) => A.map((r, i) => r.map((x, j) => x + B[i][j]));
A3.solve = (A, b) => {                     // Gaussian elimination, partial pivoting
  const k = A.length, M = A.map((r, i) => r.concat([b[i]]));
  for (let c = 0; c < k; c++) {
    let p = c; for (let r = c + 1; r < k; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]];
    for (let r = c + 1; r < k; r++) { const f = M[r][c] / M[c][c]; for (let j = c; j <= k; j++) M[r][j] -= f * M[c][j]; }
  }
  const x = new Array(k).fill(0);
  for (let r = k - 1; r >= 0; r--) { let s = M[r][k]; for (let j = r + 1; j < k; j++) s -= M[r][j] * x[j]; x[r] = s / M[r][r]; }
  return x;
};
A3.inv = A => fromCols(eye(A.length).map(e => A3.solve(A, e)));
A3.det3 = A => A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1]) - A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0]) + A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0]);
A3.wrap = a => { let x = (a + Math.PI) % (2 * Math.PI); if (x < 0) x += 2 * Math.PI; return x - Math.PI; };

/* ---------- planar poses and twists ---------- */
A3.pose = x => { const c = Math.cos(x[2]), s = Math.sin(x[2]); return [[c, -s, x[0]], [s, c, x[1]], [0, 0, 1]]; };   // pose_to_T
A3.invT = T => { const R = [[T[0][0], T[1][0]], [T[0][1], T[1][1]]], p = [T[0][2], T[1][2]];
  return [[R[0][0], R[0][1], -(R[0][0] * p[0] + R[0][1] * p[1])], [R[1][0], R[1][1], -(R[1][0] * p[0] + R[1][1] * p[1])], [0, 0, 1]]; };
A3.Rof = T => [[T[0][0], T[0][1]], [T[1][0], T[1][1]]];
A3.pof = T => [T[0][2], T[1][2]];
A3.angle = T => Math.atan2(T[1][0], T[0][0]);
/* e^[S]θ for a revolute S = (1, vx, vz): joint point q = (a, b) from v = (b, −a); p = (I − R) q */
A3.exp = (S, th) => {
  const a = -S[2], b = S[1], c = Math.cos(th), s = Math.sin(th);
  return [[c, -s, (1 - c) * a + s * b], [s, c, -s * a + (1 - c) * b], [0, 0, 1]];
};
A3.jointPoint = S => [-S[2], S[1]];
/* G(θ) for ω = 1 (planar): p = G(θ) v */
A3.G = th => [[Math.sin(th), -(1 - Math.cos(th))], [1 - Math.cos(th), Math.sin(th)]];
/* Ad_T on (ω, vx, vz): ω' = ω, v' = R v + ω (p_z, −p_x) */
A3.Ad = T => [[1, 0, 0], [T[1][2], T[0][0], T[0][1]], [-T[0][2], T[1][0], T[1][1]]];
/* ad_V on (ω, vx, vz) */
A3.ad = V => [[0, 0, 0], [V[2], 0, -V[0]], [-V[1], V[0], 0]];
/* log of a planar pose: V = S θ */
A3.log = T => {
  const th = Math.atan2(T[1][0], T[0][0]), p = [T[0][2], T[1][2]];
  if (Math.abs(th) < 1e-12) return { V: [0, p[0], p[1]], th: 0, q: null };
  const c = Math.cos(th), s = Math.sin(th), IR = [[1 - c, s], [-s, 1 - c]];
  const q = A3.solve(IR, p);
  return { V: scl([1, q[1], -q[0]], th), th, q };
};

/* ---------- the arm's constant data ---------- */
A3.S = [[1, 0, 0], [1, 0, -L[0]], [1, 0, -(L[0] + L[1])]];          // screw axes in {s} at home
A3.Mh = A3.pose([L[0] + L[1] + L[2], 0, 0]);                          // hand at home
A3.comHome = [L[0] / 2, L[0] + L[1] / 2, L[0] + L[1] + L[2] / 2];
A3.Mc = A3.comHome.map(c => A3.pose([c, 0, 0]));                     // M_i: COM frames at home
A3.A = A3.Mc.map((Mi, i) => mv(A3.Ad(A3.invT(Mi)), A3.S[i]));       // A_i = Ad(M_i⁻¹) S_i
A3.Mrel = A3.Mc.map((Mi, i) => mul(A3.invT(Mi), i ? A3.Mc[i - 1] : eye(3)));   // M_{i,i-1}
A3.Mtip = mul(A3.invT(A3.Mh), A3.Mc[2]);                              // M_{4,3}
A3.Gs = m.map((mi, i) => [[A3.I[i], 0, 0], [0, mi, 0], [0, 0, mi]]); // spatial inertia 𝒢_i

/* ---------- kinematics ---------- */
A3.points = q => { const P = [[0, 0]]; let a = 0;
  for (let i = 0; i < n; i++) { a += q[i]; P.push([P[i][0] + L[i] * Math.cos(a), P[i][1] + L[i] * Math.sin(a)]); } return P; };
A3.fkT = q => { let T = eye(3); for (let i = 0; i < n; i++) T = mul(T, A3.exp(A3.S[i], q[i])); return mul(T, A3.Mh); };
A3.fk = q => { const T = A3.fkT(q); return [T[0][2], T[1][2], A3.angle(T)]; };
A3.fkTrig = q => { const a = [q[0], q[0] + q[1], q[0] + q[1] + q[2]];
  return [dot(L, a.map(Math.cos)), dot(L, a.map(Math.sin)), a[2]]; };
A3.jacSpaceCols = q => { const cols = []; let T = eye(3);
  for (let i = 0; i < n; i++) { cols.push(mv(A3.Ad(T), A3.S[i])); T = mul(T, A3.exp(A3.S[i], q[i])); } return cols; };
A3.jacSpace = q => fromCols(A3.jacSpaceCols(q));
/* hand velocity in world axes, from J_s and Meriam: ṗ = v + ω × p */
A3.jacWorld = q => { const Js = A3.jacSpace(q), x = A3.fk(q);
  return [Js[1].map((v, j) => v - Js[0][j] * x[1]), Js[2].map((v, j) => v + Js[0][j] * x[0]), Js[0].slice()]; };
A3.jacBody = q => mul(A3.Ad(A3.invT(A3.fkT(q))), A3.jacSpace(q));
A3.jacFromBody = q => { const Jb = A3.jacBody(q), R = A3.Rof(A3.fkT(q));
  const top = mul(R, [Jb[1], Jb[2]]); return [top[0], top[1], Jb[0]]; };
A3.jacTrig = q => { const a = [q[0], q[0] + q[1], q[0] + q[1] + q[2]], s = a.map((x, i) => L[i] * Math.sin(x)), c = a.map((x, i) => L[i] * Math.cos(x));
  return [[-(s[0] + s[1] + s[2]), -(s[1] + s[2]), -s[2]], [c[0] + c[1] + c[2], c[1] + c[2], c[2]], [1, 1, 1]]; };
A3.JdotQd = (q, qd, h = 1e-6) => mv(A3.jacWorld(add(q, scl(qd, h))).map((r, i) => r.map((x, j) => (x - A3.jacWorld(sub(q, scl(qd, h)))[i][j]) / (2 * h))), qd);

/* ---------- IK ---------- */
A3.ikNewton = (xg, q0, iters = 30, tol = 1e-10) => {
  let q = q0.slice(); const hist = [];
  for (let k = 0; k < iters; k++) {
    const e = sub(xg, A3.fk(q)); e[2] = A3.wrap(e[2]); hist.push({ q: q.slice(), e, n: Math.hypot(...e) });
    if (Math.hypot(...e) < tol) break;
    let dq = A3.solve(A3.jacWorld(q), e); const k = Math.hypot(...dq);
    if (!(k < .5)) dq = scl(dq, .5 / (k || 1));            // limit a step near a singularity
    q = add(q, dq);
  }
  return { q, hist };
};
A3.ikLog = (xg, q0, iters = 30, tol = 1e-10) => {
  let q = q0.slice(); const Tsd = A3.pose(xg), hist = [];
  for (let k = 0; k < iters; k++) {
    const Tbd = mul(A3.invT(A3.fkT(q)), Tsd), lg = A3.log(Tbd);
    hist.push({ q: q.slice(), Vb: lg.V, n: Math.hypot(...lg.V) });
    if (Math.hypot(...lg.V) < tol) break;
    q = add(q, A3.solve(A3.jacBody(q), lg.V));
  }
  return { q, hist };
};

/* ---------- dynamics, link by link with Jacobians ---------- */
A3.linkPose = (q, i) => { let T = eye(3); for (let k = 0; k <= i; k++) T = mul(T, A3.exp(A3.S[k], q[k])); return mul(T, A3.Mc[i]); };
A3.jacLink = (q, i) => { const Js = A3.jacSpace(q).map(r => r.map((x, j) => j > i ? 0 : x));
  return mul(A3.Ad(A3.invT(A3.linkPose(q, i))), Js); };
A3.massSum = q => { let M = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]; const parts = [];
  for (let i = 0; i < n; i++) { const J = A3.jacLink(q, i), P = mul(mul(tr(J), A3.Gs[i]), J); parts.push(P); M = madd(M, P); }
  return { M, parts }; };
A3.Jdot = (q, qd, i, h = 1e-6) => { const a = A3.jacLink(add(q, scl(qd, h)), i), b = A3.jacLink(sub(q, scl(qd, h)), i);
  return a.map((r, k) => r.map((x, j) => (x - b[k][j]) / (2 * h))); };
/* c(q, q̇) = Σ Jᵢᵀ(𝒢ᵢ J̇ᵢ q̇ − ad_Vᵀ 𝒢ᵢ Vᵢ);  noAd drops the second term (the wrong "J̇ only" version) */
A3.corJ = (q, qd, noAd = false) => { let c = [0, 0, 0]; const parts = [];
  for (let i = 0; i < n; i++) {
    const J = A3.jacLink(q, i), V = mv(J, qd), Vd = mv(A3.Jdot(q, qd, i), qd), G = A3.Gs[i];
    const Fch = mv(G, Vd), Ftu = noAd ? [0, 0, 0] : scl(mv(tr(A3.ad(V)), mv(G, V)), -1), F = add(Fch, Ftu);
    const t = mv(tr(J), F); parts.push({ V, Vd, Fch, Ftu, F, t }); c = add(c, t);
  }
  return { c, parts }; };
A3.gravJ = q => { let t = [0, 0, 0]; const parts = [];
  for (let i = 0; i < n; i++) {
    const R = A3.Rof(A3.linkPose(q, i)), fb = mv(tr(R), [0, m[i] * g0]), F = [0, fb[0], fb[1]], ti = mv(tr(A3.jacLink(q, i)), F);
    parts.push({ fb, F, t: ti }); t = add(t, ti);
  }
  return { g: t, parts }; };

/* ---------- RNEA (Modern Robotics 8.3), planar ---------- */
A3.rnea = (q, qd, qdd, o = {}) => {
  const grav = o.grav === undefined ? g0 : o.grav, Ftip = o.Ftip || [0, 0, 0];
  let V = [0, 0, 0], Vd = [0, 0, grav]; const T = [], Vs = [], Vds = [];
  for (let i = 0; i < n; i++) {
    const A = A3.A[i], Ti = mul(A3.exp(A, -q[i]), A3.Mrel[i]);
    V = add(mv(A3.Ad(Ti), V), scl(A, qd[i]));
    Vd = add(add(mv(A3.Ad(Ti), Vd), scl(mv(A3.ad(V), A), qd[i])), scl(A, qdd[i]));
    T.push(Ti); Vs.push(V); Vds.push(Vd);
  }
  const tau = [0, 0, 0], Fs = new Array(n), own = new Array(n), passed = new Array(n);
  let F = Ftip.slice(), Tn = A3.Mtip;
  for (let i = n - 1; i >= 0; i--) {
    const G = A3.Gs[i];
    passed[i] = mv(tr(A3.Ad(Tn)), F);
    own[i] = sub(mv(G, Vds[i]), mv(tr(A3.ad(Vs[i])), mv(G, Vs[i])));
    F = add(passed[i], own[i]); Fs[i] = F; tau[i] = dot(A3.A[i], F); Tn = T[i];
  }
  return o.trace ? { tau, T, V: Vs, Vd: Vds, F: Fs, own, passed } : tau;
};
A3.massRNEA = q => fromCols(eye(3).map(e => A3.rnea(q, [0, 0, 0], e, { grav: 0 })));
A3.cRNEA = (q, qd) => A3.rnea(q, qd, [0, 0, 0], { grav: 0 });
A3.gRNEA = q => A3.rnea(q, [0, 0, 0], [0, 0, 0]);
A3.fd = (q, qd, tau) => A3.solve(A3.massRNEA(q), sub(tau, A3.rnea(q, qd, [0, 0, 0])));
A3.energy = (q, qd) => {
  const K = 0.5 * dot(qd, mv(A3.massRNEA(q), qd));
  let P = 0; for (let i = 0; i < n; i++) P += m[i] * g0 * A3.linkPose(q, i)[1][2];
  return { K, P, E: K + P };
};

/* ---------- the circle and the four controllers ---------- */
A3.desired = (t, c = { w: 1, r: .4, cx: 1.4, cz: .3 }) => {
  const { w, r, cx, cz } = c, C = Math.cos(w * t), S = Math.sin(w * t);
  return { x: [cx + r * C, cz + r * S, 0], xd: [-r * w * S, r * w * C, 0], xdd: [-r * w * w * C, -r * w * w * S, 0] };
};
A3.controller = (mode, t, q, qd, kp = 100, kd = 20, dc) => {
  const Kp = kp, Kd = kd, z = [0, 0, 0], gq = A3.gRNEA(q);
  if (mode === 'zero') return z;
  if (mode === 'a') return gq;
  const d = A3.desired(t, dc);
  if (mode === 'b' || mode === 'c') {
    const qdes = A3.ikNewton(d.x, q, 20).q, Jd = A3.jacWorld(qdes), qd_d = A3.solve(Jd, d.xd);
    const e = sub(qdes, q).map(A3.wrap), ed = sub(qd_d, qd);
    if (mode === 'b') return add(add(scl(e, Kp), scl(ed, Kd)), gq);
    const qdd_d = A3.solve(Jd, sub(d.xdd, A3.JdotQd(qdes, qd_d)));
    return A3.rnea(q, qd, add(add(qdd_d, scl(ed, Kd)), scl(e, Kp)));
  }
  // 'd': operational space
  const x = A3.fk(q), J = A3.jacWorld(q), xd = mv(J, qd), e = sub(d.x, x); e[2] = A3.wrap(e[2]);
  const xdd_cmd = add(add(d.xdd, scl(sub(d.xd, xd), Kd)), scl(e, Kp));
  const M = A3.massRNEA(q), c = A3.cRNEA(q, qd), Ji = A3.inv(J), JiT = tr(Ji);
  const Lam = mul(mul(JiT, M), Ji), mu = sub(mv(JiT, c), mv(Lam, A3.JdotQd(q, qd))), p = mv(JiT, gq);
  return mv(tr(J), add(add(mv(Lam, xdd_cmd), mu), p));
};

root.A3 = A3;
if (typeof module !== 'undefined') module.exports = A3;
})(typeof window !== 'undefined' ? window : globalThis);
