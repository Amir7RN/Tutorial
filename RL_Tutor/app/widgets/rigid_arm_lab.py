"""Interactive 3D human-style arm for the C-Space & Rigid Motion lessons.

The picture, steps and live numbers live in app/assets/steplab/arm3d.html
(three.js, drawn with the same step-lab framework as the labs at the top of
each page). This module keeps the reference kinematics that page mirrors, so
the tests can check its numbers, and embeds the page at the bottom of every
lesson in LAB_PAGES and, with all lessons in one walk-through, on the section
summary.
"""
from __future__ import annotations

import numpy as np

from ctrlcore import robokin as rk
from .step_lab import StepLab

LAB_PAGES = (
    'RoboRoadmapPage', 'CSpacePage', 'CSpaceTopoPage', 'ConstraintsPage',
    'RotationsPage', 'AngularVelocityPage', 'ExpCoordsPage', 'TwistsPage',
    'ScrewMotionPage',
)


def arm_pose(q, tabletop=False):
    """Angles in radians; lengths in metres. Return joints and hand rotation."""
    yaw, elevation, elbow, roll = np.asarray(q, float)
    if tabletop:
        elevation = -np.arctan2(.65 * np.sin(elbow), .8 + .65 * np.cos(elbow))
    rz = rk.rot_exp([0, 0, yaw])
    upper = rz @ rk.rot_exp([0, -elevation, 0])
    fore = upper @ rk.rot_exp([0, -elbow, 0])
    shoulder = np.array([0., 0., 1.])
    joint = shoulder + upper @ [.8, 0, 0]
    hand = joint + fore @ [.65, 0, 0]
    return np.array([shoulder, joint, hand]), fore @ rk.rot_exp([roll, 0, 0]), elevation


def spatial_example(R, p, mode, progress):
    """A unit-rate spatial twist and its force dual, with matching origins."""
    V = (np.array([0., 0, 0, 0, 0, .35]) if mode == 1 else
         np.array([0., 0, 1, 0, 0, .18 if mode == 2 else 0]))
    T = rk.rp_to_T(R, p)
    moved = rk.exp6(V, progress * 2 * np.pi / 3) @ T
    f = np.array([0., 0, -5.])
    F = np.r_[np.cross(p, f), f]
    A = rk.adjoint(T)
    return moved, V, F, np.linalg.solve(A, V), A.T @ F

def first_page_number():
    """Sidebar number of the first lab page, so the web page labels follow renumbering."""
    from ..pages import LESSON_CLASSES
    return next(c.NUM for c in LESSON_CLASSES if c.__name__ == LAB_PAGES[0])


class RigidArmLab(StepLab):
    """arm3d.html for one lesson (its steps only) or, as the capstone, every lesson."""

    def __init__(self, lesson=0, capstone=False, parent=None):
        first = first_page_number()
        self.lesson_index = 'all' if capstone else int(lesson)
        title = (f'3D arm capstone · pages {first}–{first + len(LAB_PAGES) - 1}, every page on one arm'
                 if capstone else 'Interactive 3D lab · human-style arm')
        super().__init__('arm3d.html', title, height=900, parent=parent, prefix='',
                         fragment=f'lesson={self.lesson_index}&first={first}')
