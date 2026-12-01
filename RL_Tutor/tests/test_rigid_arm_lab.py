"""Numerical invariants and navigation for the spatial teaching arm."""
import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import unittest
import numpy as np
from PySide6.QtWidgets import QApplication

from app.widgets.rigid_arm_lab import arm_pose, spatial_example, LAB_PAGES


class ArmLabTests(unittest.TestCase):
    def test_link_lengths_rotation_and_table_constraint(self):
        for elbow in np.linspace(0, 150, 15):
            for constrained in (False, True):
                P, R, _ = arm_pose(np.radians([37, 20, elbow, 55]), constrained)
                np.testing.assert_allclose(np.linalg.norm(np.diff(P, axis=0), axis=1), [.8, .65])
                np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-14)
                self.assertAlmostEqual(np.linalg.det(R), 1)
                if constrained:
                    self.assertAlmostEqual(P[-1, 2], 1)

    def test_elbow_velocity_matches_finite_difference(self):
        from ctrlcore.robokin import rot_exp
        q = np.radians([37, 20, 65, 55])
        P, _, _ = arm_pose(q)
        dq = np.array([0, 0, 1e-6, 0])
        numerical = (arm_pose(q+dq)[0][-1]-arm_pose(q-dq)[0][-1])/2e-6
        omega = rot_exp([0, 0, q[0]]) @ [0, -1., 0]
        np.testing.assert_allclose(numerical, np.cross(omega, P[-1]-P[1]), atol=1e-9)

    def test_twist_wrench_power_and_motion(self):
        P, R, _ = arm_pose(np.radians([30, 15, 65, 25]))
        for mode in range(3):
            moved, V, F, Vb, Fb = spatial_example(R, P[-1], mode, .7)
            self.assertAlmostEqual(V@F, Vb@Fb)
            self.assertGreater(np.linalg.norm(moved[:3,3]-P[-1]), .01)
            np.testing.assert_allclose(Fb[:3], 0, atol=1e-14)

    def test_only_requested_lessons_are_targeted(self):
        from app.pages import LESSON_CLASSES
        names = [p.__name__ for p in LESSON_CLASSES]
        start = names.index(LAB_PAGES[0])
        self.assertEqual(tuple(names[start:start + len(LAB_PAGES)]), LAB_PAGES)
        self.assertEqual({LESSON_CLASSES[start + k].SECTION for k in range(len(LAB_PAGES))},
                         {'C-Space & Rigid Motion'})

    def test_page_integration_and_summary(self):
        from app.pages import PAGE_CLASSES, LESSON_CLASSES
        app = QApplication.instance() or QApplication([])
        by_name = {c.__name__: c for c in LESSON_CLASSES}
        first = by_name[LAB_PAGES[0]].NUM
        for k, name in enumerate(LAB_PAGES):
            page = by_name[name]()
            self.assertFalse(hasattr(page, 'lesson_animation'))
            self.assertEqual(page.rigid_arm_lab.lesson_index, k)
            self.assertEqual(page.rigid_arm_lab.url.fragment(), f'lesson={k}&first={first}')
            page.close()
        summary_type = next(c for c in PAGE_CLASSES if getattr(c, 'IS_SUMMARY', False)
                            and c.SECTION == 'C-Space & Rigid Motion')
        summary = summary_type()
        self.assertEqual(summary.arm_capstone.lesson_index, 'all')
        self.assertEqual(summary.recap_lab.url.fragment(), f'first={first}')
        self.assertEqual(summary.summary_movies, [])
        summary.close()
        app.processEvents()


@unittest.skipUnless(os.environ.get('RUN_BROWSER_TESTS'), 'set RUN_BROWSER_TESTS=1 (needs Chrome, ~2 min)')
class ArmLabBrowserTests(unittest.TestCase):
    """Render every step of the two web labs in headless Chrome; each page reports via data-selftest."""

    def run_page(self, page, fragment):
        import re, shutil, subprocess, tempfile
        chrome = next((p for p in (shutil.which('chrome'), shutil.which('google-chrome'),
                                   r'C:\Program Files\Google\Chrome\Application\chrome.exe') if p and os.path.exists(p)), None)
        if chrome is None:
            self.skipTest('Chrome not found')
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'app', 'assets', 'steplab', page)
        url = 'file:///' + path.replace(os.sep, '/') + '#' + fragment
        with tempfile.TemporaryDirectory() as prof:
            dom = subprocess.run([chrome, '--headless=new', f'--user-data-dir={prof}', '--no-first-run',
                                  '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--dump-dom', url],
                                 capture_output=True, text=True, encoding='utf-8', timeout=240).stdout
        return re.search(r'data-selftest="([^"]*)"', dom).group(1)

    def test_every_arm_step_renders(self):
        self.assertTrue(self.run_page('arm3d.html', 'lesson=all&selftest=1').startswith('OK'))

    def test_every_summary_step_renders(self):
        self.assertTrue(self.run_page('cspace_summary.html', 'selftest=1').startswith('OK'))


if __name__ == '__main__':
    unittest.main()
