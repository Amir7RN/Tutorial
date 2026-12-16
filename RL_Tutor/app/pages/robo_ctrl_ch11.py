"""
Chapter 11 (robot control) explanation cards, written from the Modern Robotics
11.1-11.6 video transcripts:

    motion control    the questions (why one PID shape for velocity, acceleration and
                      torque inputs?), answered
    task space        the motion-control laws in task space, derived once (recap)
    force control     the force-control law, derived once (recap)
    hybrid control    the questions (is motion the null space of force? what does P do?)
                      and the derivation of P and of the hybrid law

The lab explorers that go with them are assets/steplab/motion_control_explained.html
and assets/steplab/hybrid_explained.html.
"""

from __future__ import annotations

from ..widgets import Card, body
from .robo_common import plain
from .robo_dyn_ch8 import _table


def _derive(rows) -> str:
    """A derivation as a table: step number, equation, why this line follows."""
    return _table(["", "line", "why"],
                  [(f"{i}", f"<span style='font-family:Consolas,monospace'>{eq}</span>", why)
                   for i, (eq, why) in enumerate(rows, start=1)])


# ---------------------------------------------------------------- motion control
MOTION_QA = [
    ("What does “motion control” actually mean?",
     "One thing only: make the robot follow a desired trajectory θ_d(t) (or X_d(t) for the "
     "hand) that chapter 9 produced. Position, velocity and acceleration are not three "
     "different goals. θ̇_d(t) and θ̈_d(t) are just the derivatives of the one goal θ_d(t), "
     "and the error is always measured as a position error θ_e = θ_d − θ (with its "
     "derivative θ̇_e and its integral ∫θ_e)."),
    ("Then why is there a “velocity control”, an “acceleration control” and a “torque control”?",
     "Those names describe what the hardware lets you command, not what you want the robot to "
     "do. Some drives take a velocity set-point and run their own fast velocity loop (most "
     "industrial arms, the wheels of mobile robots): your command u is θ̇. Others take a "
     "torque (current-controlled motors): your command is τ. With a dynamic model you can "
     "decide an acceleration first and let M̃ turn it into torque (computed torque): your "
     "command is effectively θ̈. The goal, following θ_d(t), is the same in all three."),
    ("So why does the same formula K_p θ_e + K_i ∫θ_e + K_d θ̇_e appear in all of them?",
     "Because the question is always the same: given how far I am from where I should be, "
     "what correction should I add? PID is the generic answer: a correction proportional to "
     "the error (spring), to its integral (removes steady offsets), to its rate (damper). "
     "What differs is where the correction is injected: added to a velocity command, added "
     "to a desired acceleration, or used directly as a torque. That choice sets the units of "
     "the gains (1/s, 1/s², N·m/rad) and the order of the error dynamics."),
    ("Why does the velocity law have no D term, and the torque law needs one?",
     "Count the integrators between your command and θ. A velocity command reaches θ "
     "through one, so θ̇ = K_p θ_e already gives first-order error dynamics θ̇_e + K_p θ_e = 0, "
     "with nothing to oscillate. A torque goes through two (τ → θ̈ → θ̇ → θ); a spring K_p alone "
     "would make the joint oscillate forever, so you need the damper K_d. Adding the "
     "integral raises the order by one: PI with velocity inputs gives 2nd order, PID with "
     "torque inputs gives 3rd order."),
    ("Why does P control lag a moving target, and why does PD sag under gravity?",
     "P needs an error to produce a command. To move at θ̇_d = c, θ̇ = K_p θ_e needs θ_e = c/K_p. "
     "To hold a weight at rest, τ = K_p θ_e + K_d θ̇_e needs K_p θ_e = m g r cos θ. In both cases "
     "the integral term fixes it (∫θ_e keeps the command up while θ_e → 0), or better, "
     "feedforward does: send θ̇_d directly, or compute ĝ(θ)."),
    ("What does feedforward add?",
     "The trajectory is known in advance, so you do not have to wait for an error to start "
     "moving. Velocity inputs: θ̇ = θ̇_d + K_p θ_e + K_i ∫θ_e makes θ̇_d cancel out of the error "
     "dynamics. Torque inputs: the model feedforward M̃θ̈_d + h̃ supplies most of the torque; "
     "the PID only fixes what the model got wrong. Feedforward alone never recovers from an "
     "error, so it is always paired with feedback."),
    ("Why is the integral gain dangerous with torque inputs?",
     "It adds a third root. For the ideal 2nd-order PD loop only practical limits (noise, "
     "saturation, flexible parts, the 1 kHz sample rate) capped the gains. The 3rd-order "
     "PID loop M s³ + (b + K_d) s² + K_p s + K_i = 0 goes unstable even in theory once "
     "K_i > (b + K_d) K_p / M. So K_i is kept small or zero, and the integral is capped "
     "(anti-windup)."),
    ("Computed torque: why is it the “gold standard”, and when is it not?",
     "τ = M̃(θ̈_d + K_p θ_e + K_i ∫θ_e + K_d θ̇_e) + h̃ cancels the arm's own dynamics. With an "
     "exact model the error obeys θ̈_e + K_d θ̇_e + K_p θ_e = 0 at every posture and along "
     "every trajectory, and the model supplies the torque before any error appears. With a "
     "bad model (±50 % here) it can do worse than a plain PID, and M̃, h̃ cost computation. "
     "PD + gravity compensation is the cheap middle ground."),
]


def motion_questions_card() -> Card:
    c = Card("motion control: the questions, answered in plain words (videos 11.1–11.4)")
    c.add(plain(
        "Read these first. The lab explorer below runs every law of videos 11.3 and 11.4 on "
        "one joint in gravity: the roots of its error dynamics, the joint angle, and the "
        "command split term by term (feedforward, P, I, D, model)."))
    for q, a in MOTION_QA:
        c.add(body(f"<b>{q}</b><br>{a}"))
    c.add(body(_table(
        ["hardware accepts", "law (Modern Robotics)", "error dynamics (exact model)"],
        [("joint velocity", "θ̇ = θ̇_d + K_pθ_e + K_i∫θ_e", "θ̈_e + K_pθ̇_e + K_iθ_e = 0"),
         ("joint torque, no model", "τ = K_pθ_e + K_i∫θ_e + K_dθ̇_e",
          "Mθ_e‴ + (b + K_d)θ̈_e + K_pθ̇_e + K_iθ_e = 0 (near a set-point)"),
         ("joint torque, gravity model", "τ = K_pθ_e + K_dθ̇_e + ĝ(θ)",
          "Mθ̈_e + (b + K_d)θ̇_e + K_pθ_e = 0 (set-point)"),
         ("joint torque, full model", "τ = M̃(θ̈_d + K_pθ_e + K_i∫θ_e + K_dθ̇_e) + h̃",
          "θ_e‴ + K_dθ̈_e + K_pθ̇_e + K_iθ_e = 0 (any trajectory)")])))
    return c


# ---------------------------------------------------------------- task space recap
def task_space_recap_card() -> Card:
    c = Card("recap: task-space motion control, derived once (video 11.3 part 3, 11.4 part 3)")
    c.add(plain(
        "Everything you need from the earlier pages to get the task-space laws, on one card. "
        "Same idea as the joint laws: feedforward plus PI(D) on an error, only now the error "
        "is between two hand frames, so it is a twist, and the joint command is recovered at "
        "the end with J⁻¹ (velocity inputs) or Jᵀ (torque inputs)."))
    c.add(body("<b>Ingredients</b> (from the kinematics and dynamics pages):"))
    c.add(body(_table(
        ["symbol", "meaning", "from"],
        [("X = T_sb(θ), X_d = T_sd(t)", "actual and desired hand frames in SE(3)", "forward kinematics"),
         ("V_b = X⁻¹Ẋ, V_d = X_d⁻¹Ẋ_d", "actual / desired hand twist, each in its own hand frame", "twists"),
         ("V_b = J_b(θ) θ̇", "joint speeds to hand twist", "body Jacobian"),
         ("X_bd = X⁻¹X_d", "desired frame seen from the actual frame (subscript cancellation: T_bs T_sd)", "rigid motions"),
         ("[Ad_{X_bd}]", "re-expresses a twist written in {d} in {b}", "adjoint"),
         ("X_e = log(X⁻¹X_d)^∨", "the twist that takes {b} to {d} in unit time: the configuration error", "matrix log, IK"),
         ("F_b = Λ(θ) V̇_b + η(θ, V_b)", "hand wrench vs hand acceleration; Λ = (J_b M⁻¹ J_bᵀ)⁻¹", "task-space dynamics"),
         ("τ = J_bᵀ F_b", "hand wrench to joint torques", "statics")])))
    c.add(body("<b>A. Velocity inputs</b> — the joint law θ̇ = θ̇_d + K_pθ_e + K_i∫θ_e, lifted to the hand:"))
    c.add(body(_derive([
        ("θ̇ = θ̇_d + K_p θ_e + K_i ∫θ_e",
         "the joint-space law (feedforward + PI) we want to copy"),
        ("θ_e → X_e = log(X⁻¹X_d)^∨",
         "a position error between frames is a twist: the twist that moves {b} onto {d} in 1 s, expressed in {b}"),
        ("θ̇_d → [Ad_{X_bd}] V_d",
         "the feedforward is the desired twist; V_d is written in {d}, the command must be in {b}, so change frames with the adjoint of X_bd = X⁻¹X_d"),
        ("V_b(t) = [Ad_{X⁻¹X_d}] V_d + K_p X_e + K_i ∫X_e dt",
         "the commanded hand twist"),
        ("θ̇ = J_b†(θ) V_b",
         "convert to joint speeds: J_b⁻¹ if square, pseudoinverse if redundant"),
        ("X_e → 0 at rate set by K_p, K_i",
         "with the twist achieved exactly, X_e obeys the same PI error dynamics as θ_e did"),
    ])))
    c.add(body(
        "<b>Decoupled variant</b>: treat rotation and position separately, "
        "ω_b = R⁻¹R_d ω_d + K_p ω_e + K_i∫ω_e with [ω_e] = log(Rᵀ R_d), and ṗ = ṗ_d + K_p(p_d − p) "
        "+ K_i∫(p_d − p). The coupled twist law moves the frame along a screw; the decoupled law "
        "moves the origin along a straight line.", dim=True))
    c.add(body("<b>B. Torque inputs</b> — the joint law τ = M̃(θ̈_d + PID) + h̃, lifted to the hand:"))
    c.add(body(_derive([
        ("τ = M(θ)θ̈ + h(θ, θ̇)",
         "joint dynamics (chapter 8)"),
        ("V_b = J_b θ̇,   V̇_b = J_b θ̈ + J̇_b θ̇",
         "differentiate the Jacobian relation"),
        ("F_b = Λ V̇_b + η,  Λ = (J_b M⁻¹ J_bᵀ)⁻¹,  η = J_b⁻ᵀ h − Λ J̇_b θ̇",
         "substitute θ̈ = J_b⁻¹(V̇_b − J̇_bθ̇) into τ = Mθ̈ + h and multiply by J_b⁻ᵀ (task-space dynamics)"),
        ("F_b = Λ̃ (a_cmd) + η̃",
         "computed torque idea: choose the hand acceleration a_cmd you want, let the model turn it into a wrench"),
        ("a_cmd = d/dt([Ad_{X⁻¹X_d}] V_d) + K_p X_e + K_i ∫X_e + K_d V_e",
         "feedforward acceleration + PID on the twist error; V_e = [Ad_{X⁻¹X_d}]V_d − V_b is the velocity error"),
        ("τ = J_bᵀ(θ) F_b",
         "every task-space torque law ends here"),
        ("Λ̃ = Λ, η̃ = η ⇒ V̇_e + K_d V_e + K_p X_e + K_i∫X_e ≈ 0",
         "exact model: the hand error obeys linear PID error dynamics in every direction"),
    ])))
    c.add(body(
        "<b>Cheaper relatives.</b> Drop Λ̃: F_b = K_p X_e + K_d V_e + g-wrench gives "
        "Jacobian-transpose (task-space PD + gravity) control, stable for set-points. With "
        "velocity-controlled drives use A and stop. The lab below adds a null-space posture "
        "torque to law B on a redundant arm.", dim=True))
    return c


# ---------------------------------------------------------------- force control recap
def force_recap_card() -> Card:
    c = Card("recap: force control, derived once (video 11.5)")
    c.add(plain(
        "Force control: the goal is a wrench F_d on the environment, not a motion. Picture the "
        "hand set in concrete: it can push in every direction and never moves. The derivation "
        "is three lines; the rest is about the force sensor."))
    c.add(body(_derive([
        ("τ = M(θ)θ̈ + c(θ, θ̇) + g(θ) + Jᵀ(θ) F_tip",
         "dynamics with a wrench F_tip applied by the hand to the environment (chapter 8)"),
        ("θ̇ ≈ 0, θ̈ ≈ 0  ⇒  τ = g(θ) + Jᵀ(θ) F_tip",
         "force tasks are slow or static, so drop the velocity and acceleration terms"),
        ("τ = g̃(θ) + Jᵀ(θ) F_d",
         "control law without a force sensor: hold the arm up, then add the torques that make the hand push F_d (only joint angles are measured)"),
        ("F_e = F_d − F_tip (measured by a 6-axis F/T sensor)",
         "with a wrist force-torque sensor we can measure the wrench error"),
        ("τ = g̃(θ) + Jᵀ(θ) ( F_d + K_fp F_e + K_fi ∫F_e dt )",
         "PI force feedback + feedforward + gravity compensation"),
        ("g̃ ≠ g ⇒ constant wrench error; the K_fi integral removes it",
         "same job as K_i holding the weight in the motion PID"),
    ])))
    c.add(body(
        "<b>No D term</b>, for two reasons from the video: (1) in the rigid-body model there is no "
        "dynamics between τ and the hand wrench — the force answers instantly, so there is "
        "nothing for a derivative to damp; (2) force sensors are noisy, and differentiating "
        "noise amplifies it. Force readings are low-pass filtered in practice. A real force "
        "loop often adds velocity damping −K_damp V_b for safety when the hand loses contact."))
    c.add(body(_table(
        ["", "motion control", "force control"],
        [("goal", "x(t) follows x_d(t)", "hand pushes F_d"),
         ("error", "configuration error X_e (a twist)", "wrench error F_e = F_d − F"),
         ("law", "F_b = Λ̃(V̇_d + K_pX_e + K_i∫X_e + K_dV_e) + η̃", "F = F_d + K_fpF_e + K_fi∫F_e"),
         ("to joints", "τ = J_bᵀF_b", "τ = g̃(θ) + JᵀF"),
         ("D term", "yes: inertia", "no: no dynamics, noisy sensor")])))
    c.add(body(
        "Force control alone only makes sense when the hand cannot move in any direction. "
        "When some directions are free (a board, a door), use hybrid motion–force control: "
        "the next page.", dim=True))
    return c


# ---------------------------------------------------------------- hybrid control
HYBRID_QA = [
    ("What is hybrid motion–force control?",
     "Control the motion in the directions where the hand is free, and the force in the "
     "directions where the environment blocks it, at the same time. Erasing a whiteboard: "
     "motion v_x, v_y, ω_z in the board's plane; force f_z into the board and moments "
     "m_x, m_y. Opening a door: 1 motion (rotation about the hinge), 5 wrench components."),
    ("Why can't I control both motion and force in the same direction?",
     "Along a blocked direction the world fixes the motion (zero), so only the force is "
     "yours to choose. Along a free direction nothing resists, so any force you choose is "
     "spent accelerating the hand; only the motion is yours to choose. These are the natural "
     "constraints (set by the world) and artificial constraints (set by you). With k "
     "constraints: k force directions + (6 − k) motion directions."),
    ("Is motion in the null space of force, and force in the null space of motion?",
     "Almost — but the precise statement is about duality, not one shared space. The "
     "allowed twists are the null space of A (A V = 0). The wrenches the constraint can "
     "take are the row space of A (Aᵀλ). Twists and wrenches are different objects; what "
     "links them is power, FᵀV. For every allowed twist and every constraint wrench, "
     "(Aᵀλ)ᵀV = λᵀ(AV) = 0: constraint wrenches do no work on allowed motions (they are "
     "“workless”, page 141). So the force space is exactly the set of wrenches that "
     "annihilate every allowed twist, and vice versa — they are reciprocal complements."),
    ("Then what does P do?",
     "P works only on wrenches. It splits any wrench F into PF, which makes the hand move "
     "and causes no constraint force, and (I − P)F, which only presses on the constraint and "
     "causes no motion. PF + (I − P)F = F. In the hybrid law P filters the wrench the motion "
     "controller asks for, and I − P filters the wrench the force controller asks for, so "
     "each loop can be designed as if it were alone."),
    ("Why is P not just “keep the tangential components”?",
     "Because a wrench turns into acceleration through Λ⁻¹, and the hand's inertia couples "
     "directions. To accelerate along the free direction t without loading the wall, the "
     "hand needs the wrench Λt, which generally has a component along the wall normal n. "
     "P lands on the line Λt, not on t: it is an oblique projection along n, not an "
     "orthogonal one. Only when t happens to be an eigenvector of Λ does P reduce to the "
     "simple selection matrix t tᵀ. The lab's step 4 lets you drag a wrench and see the "
     "parallelogram."),
    ("Where does the formula for P come from?",
     "The same three moves as constrained dynamics on page 141, with Λ in place of M: write "
     "F = Λẍ + η + Aᵀλ with Aẋ = 0; differentiate the constraint, Aẍ = −Ȧẋ; solve for "
     "the unknown multipliers λ; substitute back. λ disappears and what multiplies F is "
     "P = I − Aᵀ(AΛ⁻¹Aᵀ)⁻¹AΛ⁻¹, of rank 6 − k."),
    ("What is hard about it in practice?",
     "You must know the constraint: where the board is and which way its normal points. "
     "Contacts are really inequality constraints (the eraser can lift off), friction "
     "exists, and switching between free space and contact is a transition the hybrid law "
     "does not handle by itself. That is why impedance control is often preferred for "
     "uncertain contact."),
]


def hybrid_questions_card() -> Card:
    c = Card("hybrid control: the questions, answered in plain words (video 11.6)")
    c.add(plain(
        "These follow the video. The lab explorer (top of this page) shows each answer on a "
        "2R arm pressing on a wall while it slides along it: first pure force control, then "
        "the wall, the derivation of P, a wrench you drag to see P split it, the hybrid "
        "controller, and what goes wrong without P."))
    for q, a in HYBRID_QA:
        c.add(body(f"<b>{q}</b><br>{a}"))
    return c


def hybrid_derivation_card() -> Card:
    c = Card("hybrid control, derived once")
    c.add(plain(
        "Unknowns: the hand acceleration and the k constraint forces λ. Given: the wrench F "
        "we command. Goal: an expression that says which part of F moves the hand."))
    c.add(body(_derive([
        ("A(θ) V_b = 0",
         "k Pfaffian constraints on the hand twist (whiteboard k = 3, door k = 5, wall in the lab k = 1)"),
        ("F_b = Λ(θ) V̇_b + η(θ, V_b) + Aᵀ(θ) λ",
         "task-space dynamics plus the constraint wrench; the rows of A span every wrench the environment can resist, λ picks one"),
        ("A V̇_b + Ȧ V_b = 0",
         "differentiate the constraint: the acceleration must keep satisfying it"),
        ("V̇_b = Λ⁻¹(F_b − η − Aᵀλ)",
         "solve line 2 for the acceleration"),
        ("λ = (AΛ⁻¹Aᵀ)⁻¹ [ AΛ⁻¹(F_b − η) + Ȧ V_b ]",
         "substitute line 4 into line 3 and solve the k × k system for λ"),
        ("P = I − Aᵀ(AΛ⁻¹Aᵀ)⁻¹AΛ⁻¹",
         "putting λ back into line 2 gives P F_b = P(Λ V̇_b + η): λ is gone"),
        ("P Aᵀ = 0,  A Λ⁻¹ P = 0,  P² = P,  rank P = 6 − k",
         "constraint wrenches are wiped out; what survives causes no constraint force; P is a projection"),
        ("F_b = P[ Λ̃(V̇_d + K_pX_e + K_i∫X_e + K_dV_e) ] + (I − P)[ F_d + K_fpF_e + K_fi∫F_e ] + η̃",
         "the hybrid law: motion law filtered by P, force law filtered by I − P"),
        ("τ = J_bᵀ(θ) F_b",
         "to the joints, as always"),
    ])))
    c.add(body(
        "Rules for the references: the desired motion must satisfy A V_d = 0 (do not ask to "
        "move into the board), and the desired wrench must be in the row space of A, "
        "F_d = Aᵀλ_d (do not ask to push along a free direction). If the environment moves "
        "(the door's mass), include its inertia in Λ.", dim=True))
    return c
