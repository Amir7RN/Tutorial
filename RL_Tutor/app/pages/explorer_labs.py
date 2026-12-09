"""
LAB EXPLORERS -- unnumbered, lab-only pages that walk one topic slowly, every
symbol tied back to the earlier pages and every line derived before it is used.
The cards and text of the numbered pages around them already cover the topic.

    ForwardKinematicsExplainedPage   after page 124 (product of exponentials)
                                      assets/steplab/fk_explained.html
    TaskSpaceExplainedPage           after page 140 (task-space dynamics)
                                      assets/steplab/task_space_explained.html

The recursive Newton-Euler explorer after page 137 lives in rnea_explained.py.
All are NUM = 0 (like the GP primer) so inserting them renumbers nothing; they
are placed in the sidebar in app/pages/__init__.py, and Page.__init__ shows the
lab through each class's STEP_LABS entry.
"""

from __future__ import annotations

from .base import Page
from .robo_common import SEC_DYN, SEC_KIN


class ForwardKinematicsExplainedPage(Page):
    TITLE = "Lab · Forward Kinematics, Every Symbol and Every Line"
    SUBTITLE = ("The product of exponentials of page 124, slowly: {s}, {b}, T = (R, p), M, "
                "S = (ω̂, −ω̂ × q), [S], e^[S]θ and B_i, each derived and checked on a planar 3R arm.")
    SECTION = SEC_KIN
    NOTES = "lab"

    def __init__(self, parent=None):
        super().__init__(parent)
        self.finish()


class TaskSpaceExplainedPage(Page):
    TITLE = "Lab · Task Space, Kinematics and Dynamics, Every Line"
    SUBTITLE = ("From x = f(θ) to ẋ = Jθ̇, ẍ = Jθ̈ + J̇θ̇ and τ = JᵀF, then from Mθ̈ + c + g = τ "
                "to F = Λẍ + μ + p, each line derived and checked on a 2R arm.")
    SECTION = SEC_DYN
    NOTES = "lab"

    def __init__(self, parent=None):
        super().__init__(parent)
        self.finish()
