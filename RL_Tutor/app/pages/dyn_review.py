"""Summary — Dynamics: a review built from coding the planar 3R arm in MuJoCo
(mujoco_3r/my_3r.py). One lab explorer per topic (dyn_review.html#topic=...),
each preceded by plain-text notes: the questions that came up and what
answered them, so a later review does not need every page and video again."""

INTRO = (
    "This page replaces the dynamics recap with the arm I coded myself: a planar 3R arm "
    "(L = 1, 0.8, 0.6 m; m = 2, 1.5, 1 kg; COM at mid-length) in the x–z plane, z up. "
    "Every function was checked against MuJoCo (mujoco_3r/three_r.xml, check.py). "
    "Each section below: my notes first, then a lab that recomputes everything live."
)

# (topic key in dyn_review.html, heading, [plain-text notes])
TOPICS = [
    ("fk", "1 · Forward kinematics", [
        "Question: what does fk(q) even ask? Answer: given three joint angles, return [x, z, φ] — where the tip is and which way the last link points. fk(0,0,0) = [2.4, 0, 0].",
        "Screw axis S = (ω, v) with v = −ω × q, read at home. It never contains θ̇: S is the axis, velocity is S·θ̇ later. Joints at x = 0, 1, 1.8 give S = (1,0,0), (1,0,−1), (1,0,−1.8). Keep one order (ω, vx, vz) everywhere.",
        "exp_planar: R = [[c,−s],[s,c]] and p = (I − R) q. G(θ) is not (I − R); the identity is G(θ)v = (I − R)q. In the code [a, b] = (−v_z, v_x) is q recovered from v, not v itself.",
        "Bugs: * instead of @, M as a tuple instead of a 3×3, pose row (c, s) instead of (s, c), pose_to_T(a, b, c) instead of pose_to_T([a, b, c]), using a helper before its cell has run.",
    ]),
    ("jac", "2 · Jacobian", [
        "What the check wants: the hand's velocity in world axes, [ẋ, ż, φ̇] = J θ̇. Neither the space nor the body Jacobian is that directly.",
        "Space J: its v is the velocity of the body point passing through the origin. Meriam carries it to the hand: ṗ = v + ω × p (ẋ = vx − ωz, ż = vz + ωx). The twist gives v_A and ω; the formula moves them.",
        "Body J = Ad(T⁻¹) J_s: right point (the hand) but measured in the hand's turned axes; rotate with R. At 'arm up' and 'arm flat' J_b's column 1 is the same; only R knows which way the hand faces.",
        "The expected answer was simply ∂fk/∂q from the trig formula. Velocities go back with J⁻¹ (or J⁺), forces with Jᵀ: θ̇ = Jᵀẋ is wrong even for square J. A fat J has a null space (self-motion), not a leak.",
    ]),
    ("ik", "3 · Inverse kinematics", [
        "Newton–Raphson: e = x_goal − fk(q) with the angle wrapped, q ← q + J⁻¹e, until |e| is tiny; cap the iterations. My first loop had the condition backwards and never updated q or e.",
        "log R: θ from the trace (tr R = 1 + 2 cos θ); [ω̂] = (R − Rᵀ)/(2 sin θ) because transposing Rodrigues flips only the skew term, so the symmetric parts cancel. In the plane θ = atan2(R10, R00).",
        "log T: v = G⁻¹(θ)p, or in the plane solve (I − R)q = p for the turning point. The twist is S·θ, not S.",
        "IKinBody (my log-of-T idea): T_bd = T_sb⁻¹ T_sd, V_b = log(T_bd), q ← q + J_b⁺ V_b. A body twist goes with J_b; recompute everything each pass.",
    ]),
    ("mass", "4 · Mass matrix", [
        "𝒢ᵢ = diag(mL²/12, m, m) is one rod's own inertia at its own middle — not the mass the hand feels (that is Λ). mL²/12, not /2.",
        "Each link gets its own frame at its COM (x = 0.5, 1.4, 2.1 at home): only there 𝒢 is diagonal and constant. Jᵢ is the twist of that frame, with columns after i zeroed (Js[:, i+1:] = 0: all rows, columns i+1 to the end).",
        "𝒱ᵢ is the twist (ω and v), not just the COM velocity: ½𝒱ᵀ𝒢𝒱 = ½Iω² + ½m|v|². Summing the rods' energies gives M = Σ Jᵢᵀ𝒢ᵢJᵢ.",
        "Column by column: RNEA with θ̇ = 0, grav = 0, θ̈ = e_j returns M e_j = column j — the torques that make only joint j accelerate. At (0, 90°, 0): M = [[4.727, 1.56, 0.36], [1.56, 1.56, 0.36], [0.36, 0.36, 0.12]].",
    ]),
    ("cg", "5 · Velocity products and gravity", [
        "𝒱 = Jθ̇ and 𝒱̇ = Jθ̈ + J̇θ̇ are right; but F = 𝒢𝒱̇ − ad_𝒱ᵀ𝒢𝒱. The extra term is the momentum turning with the frame (m ω×v, centripetal). J̇ alone missed about 0.2 N·m.",
        "Two sources of velocity products: kinematic (ad_𝒱 A θ̇, inside J̇θ̇) and dynamic (−ad_𝒱ᵀ𝒢𝒱). c is everything left in τ when θ̈ = 0 and gravity is off.",
        "Gravity: each rod needs an upward m g at its COM; write it in the rod's axes with Rᵀ (body Jacobian) and send it to the joints with Jᵢᵀ. The RNEA does the same by letting the base accelerate up at g.",
        "Link i loads joints 1…i. Jacobian route = rows of that table, RNEA = columns from the hand down. Bugs: ad_planar(V.T) instead of ad_planar(V).T, and G @ Vdot where G @ V belongs.",
    ]),
    ("rnea", "6 · Inverse dynamics (RNEA)", [
        "Constant data: A_i = Ad(M_i⁻¹)S_i = (1, 0, L_i/2), M_{i,i−1} = M_i⁻¹M_{i−1} (subscripts cancel; inverse swaps them), M_tip = hand seen from link 3, 𝒢_i.",
        "T_{i,i−1} = e^{−[A_i]θ_i}M_{i,i−1}: the parent seen from link i. Joint i does not move the parent in the world, but it moves link i, so the relative pose changes by −θ (turn your head, the room seems to turn the other way).",
        "Forward pass: 𝒱_i = Ad𝒱_{i−1} + A_iθ̇_i; 𝒱̇_i = Ad𝒱̇_{i−1} + ad_{𝒱_i}A_iθ̇_i + A_iθ̈_i, starting from 𝒱̇₀ = (0, 0, +g). The bracket uses the current 𝒱_i (equal to the parent's moved twist, since ad_A A = 0).",
        "Backward pass: F_i = Adᵀ(T_{i+1,i})F_{i+1} + 𝒢𝒱̇ − ad_𝒱ᵀ𝒢𝒱 (passed on + own need, from a free-body diagram), τ_i = A_iᵀF_i. 'Recursive' means a recurrence, written as two loops.",
    ]),
    ("fd", "7 · Forward dynamics and simulation", [
        "Forward dynamics answers the opposite question: θ̈ = M⁻¹(τ − c − g). M from three RNEA calls (θ̇ = 0, grav = 0, θ̈ = e_j), c + g from one call with θ̈ = 0, then np.linalg.solve.",
        "grav must be a function argument (default 9.81), otherwise grav=0 cannot be passed; F_tip must be zeros(3), not 0.",
        "Integrate: θ̇ += θ̈ dt, then θ += θ̇ dt with the new velocity (semi-implicit Euler, energy stays near constant). Explicit Euler pumps energy in. MuJoCo uses RK4, and a falling 3-link arm is chaotic, so compare only 0.5 s.",
    ]),
    ("ctrl", "8 · Control", [
        "(a) τ = g(q): the arm floats; no spring, so it does not come back. (b) PD + g with q_d from IK and q̇_d = J⁻¹ẋ_d: tracks the circle with ~1.5 cm lag, because PD does not supply Mθ̈ + c.",
        "(c) Computed torque: θ̈_d = J⁻¹(ẍ_d − J̇θ̇_d), θ̈_cmd = θ̈_d + K_dė + K_pe, τ = RNEA(θ, θ̇, θ̈_cmd). The error obeys ë + K_dė + K_pe = 0: below 0.1 mm.",
        "(d) OSC: same loop in hand coordinates, no IK: F = Λẍ_cmd + μ + p, τ = JᵀF, with Λ = J⁻ᵀMJ⁻¹, μ = J⁻ᵀc − ΛJ̇θ̇, p = J⁻ᵀg — found by substituting τ = JᵀF and θ̈ = J⁻¹(ẍ − J̇θ̇) into τ = Mθ̈ + c + g.",
        "(c) and (d) are the same controller for a square J and an exact model; OSC makes the gains a spring on the hand and breaks at singularities.",
    ]),
]
