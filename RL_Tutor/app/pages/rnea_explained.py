"""
LAB -- recursive Newton-Euler, every symbol and every line, placed right after
page 137 (the RNEA page). The cards and text of pages 137 and 138 already cover
the algorithm; this page is only the step lab (assets/steplab/rnea_explained.html),
which walks the same 3R arm slowly, ties each symbol back to the kinematics
pages, and derives each line before using it.

The page is unnumbered (NUM = 0, like the GP primer and the section summaries)
so that inserting it does not renumber any later page. It is added to the
sidebar in app/pages/__init__.py after the numbered lessons are stamped. The lab
is shown by Page.__init__ through its STEP_LABS entry.
"""

from __future__ import annotations

from .base import Page
from .robo_common import SEC_DYN


class NewtonEulerExplainedPage(Page):
    TITLE = "Lab · Newton–Euler, Every Symbol and Every Line"
    SUBTITLE = ("The recursion of page 137, slowly: what M, A_i, 𝒢_i, V, V̇, F and ad are "
                "in the notation of the kinematics pages, and why each line holds.")
    SECTION = SEC_DYN
    NOTES = "lab"

    def __init__(self, parent=None):
        super().__init__(parent)
        self.finish()
