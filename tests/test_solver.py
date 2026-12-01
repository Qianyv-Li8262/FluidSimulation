"""求解器与数值工具的单元测试：投影降散度、固体无滑移、插值、St 估计、数据编码。

运行：py -m unittest discover -s tests -v
"""

import base64
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "fluid"))
from solver import Fluid, TracerSet, bilinear, make_solid  # noqa: E402
import run_sim  # noqa: E402


class MaskShapeTest(unittest.TestCase):
    def test_circle_area(self):
        m = make_solid(128, 76, "circle", 40, 38, 6)
        self.assertTrue(abs(int(m.sum()) - np.pi * 36) <= 6, int(m.sum()))

    def test_square_is_exact(self):
        m = make_solid(128, 76, "square", 40, 38, 6)
        self.assertEqual(int(m.sum()), 13 * 13)

    def test_ellipse_area_scales_with_ratio(self):
        full = make_solid(128, 76, "ellipse", 64, 38, 10, ratio=1.0)
        flat = make_solid(128, 76, "ellipse", 64, 38, 10, ratio=0.5)
        self.assertLess(int(flat.sum()), int(full.sum()) // 2 + 4)


class ProjectionTest(unittest.TestCase):
    def setUp(self):
        self.nx, self.ny = 64, 40
        solid = make_solid(self.nx, self.ny, "circle", 16, 20, 6)
        self.f = Fluid(self.nx, self.ny, solid=solid, dt=1.0, nu=0.12,
                       iters=40, vorticity_gain=0.08, omega=1.0)

    def test_projection_reduces_divergence(self):
        drops = 0
        for _ in range(20):
            self.f.step()
            before, after = self.f.div_rms
            if after <= before * 1.02:
                drops += 1
        self.assertGreaterEqual(drops, 16)
        self.assertLess(self.f.div_rms[1], self.f.div_rms[0])
        self.assertLess(self.f.div_rms[1], 1.5e-2)

    def test_solid_has_no_slip(self):
        for _ in range(10):
            self.f.step()
        self.assertTrue(np.all(self.f.u[self.f.solid] == 0.0))
        self.assertTrue(np.all(self.f.v[self.f.solid] == 0.0))

    def test_field_stays_finite_and_bounded(self):
        for _ in range(20):
            self.f.step()
        self.assertTrue(np.isfinite(self.f.u).all())
        self.assertTrue(np.isfinite(self.f.v).all())
        speed = self.f.speed()
        self.assertGreater(float(speed.max()), 1.0)      # 绕流加速
        self.assertLess(float(speed.max()), 3.0)


class WallFrictionTest(unittest.TestCase):
    """固体壁面要对流体施加粘性剪切：两块平板夹出的通道里，均匀来流应发展成
    中间快、近壁慢的 Poiseuille 型剖面（充分发展时中心速度 = 1.5 倍平均速度）。
    只检查"固体内 u=0"发现不了这个问题：粘性步若对固体邻点取 Neumann，
    出口剖面会一直是平的。"""

    def test_channel_walls_slow_down_the_flow(self):
        nx, ny = 120, 24
        solid = np.zeros((ny, nx), dtype=bool)
        solid[:2, :] = True
        solid[-2:, :] = True
        f = Fluid(nx, ny, solid=solid, dt=1.0, nu=0.5, iters=40, vorticity_gain=0.0)
        for _ in range(400):
            f.step()
        prof = f.u[2:-2, 90]
        centre, wall = float(prof[prof.size // 2]), float(prof[0])
        self.assertGreater(centre, 1.25)
        self.assertLess(wall, 0.5)


class InterpolationTest(unittest.TestCase):
    def test_bilinear_is_exact_on_linear_field(self):
        ny, nx = 12, 16
        x, y = np.meshgrid(np.arange(nx, dtype=float), np.arange(ny, dtype=float))
        field = 2.0 * x - 3.0 * y + 1.0
        got = bilinear(field, np.array([3.25, 10.5]), np.array([2.5, 7.0]))
        want = 2.0 * np.array([3.25, 10.5]) - 3.0 * np.array([2.5, 7.0]) + 1.0
        np.testing.assert_allclose(got, want, atol=1e-12)

    def test_bilinear_clamps_outside_domain(self):
        f = np.arange(20, dtype=float).reshape(4, 5)
        self.assertAlmostEqual(float(bilinear(f, np.array([-3.0]), np.array([0.0]))[0]), 0.0, delta=1e-6)
        self.assertAlmostEqual(float(bilinear(f, np.array([99.0]), np.array([3.0]))[0]), 19.0, delta=1e-6)


class StrouhalTest(unittest.TestCase):
    def test_synthetic_vortex_street_frequency(self):
        dt = 0.5
        t = np.arange(0.0, 60.0, dt)
        series = np.sin(2.0 * np.pi * 0.2 * t)
        freq = run_sim.shed_frequency(series, dt)
        self.assertAlmostEqual(freq, 0.2, delta=0.01)

    def test_too_short_series_returns_zero(self):
        self.assertEqual(run_sim.shed_frequency(np.array([0.0, 1.0, 0.0]), 0.5), 0.0)

    def test_low_amplitude_noise_is_not_a_vortex_street(self):
        dt = 0.5
        t = np.arange(0.0, 60.0, dt)
        rng = np.random.default_rng(3)
        noise = 0.01 * np.sin(2.0 * np.pi * 2.3 * t) + 0.002 * rng.standard_normal(t.size)
        self.assertEqual(run_sim.shed_frequency(noise, dt, min_std=0.04), 0.0)
        street = np.sin(2.0 * np.pi * 0.2 * t)
        self.assertAlmostEqual(run_sim.shed_frequency(street, dt, min_std=0.04), 0.2, delta=0.01)

    def test_irregular_crossings_are_not_a_vortex_street(self):
        # 幅值超过门槛但过零间隔混乱：翼型示例的假 St 就属于这一类
        dt = 0.5
        rng = np.random.default_rng(5)
        noise = 0.06 * rng.standard_normal(120)
        self.assertEqual(run_sim.shed_frequency(noise, dt, min_std=0.04), 0.0)


class EncodingTest(unittest.TestCase):
    def test_int16_roundtrip_error_is_bounded(self):
        lo, hi = -2.0, 2.0
        vals = np.linspace(lo, hi, 999)
        blob = base64.b64decode(run_sim.encode(vals, lo, hi))
        q = np.frombuffer(blob, dtype="<i2").astype(np.float64)
        back = lo + (q + run_sim.Q) / (2.0 * run_sim.Q) * (hi - lo)
        self.assertLess(float(np.max(np.abs(back - vals))), (hi - lo) / (2.0 * run_sim.Q) + 1e-12)

    def test_values_are_clipped_to_range(self):
        blob = base64.b64decode(run_sim.encode(np.array([-10.0, 10.0]), 0.0, 1.0))
        q = np.frombuffer(blob, dtype="<i2")
        self.assertEqual(int(q.min()), -int(run_sim.Q))
        self.assertEqual(int(q.max()), int(run_sim.Q))


class TracerTest(unittest.TestCase):
    def test_tracers_record_paths_inside_domain(self):
        f = Fluid(60, 36, dt=1.0, nu=0.1, iters=20, vorticity_gain=0.0)
        tr = TracerSet(f, count=12, max_points=30, rng=np.random.default_rng(1))
        for k in range(24):
            f.step()
            tr.advance(record=True, tick=k)
        segs = tr.flush()
        self.assertGreaterEqual(len(segs), 1)
        for start, pts in segs:
            self.assertIsInstance(int(start), int)
            self.assertEqual(pts.shape[1], 3)
            self.assertTrue(np.isfinite(pts).all())
            # 记录发生在越界判定之前，允许一步的溢出
            self.assertGreaterEqual(float(pts[:, 0].min()), -2.0)
            self.assertLessEqual(float(pts[:, 0].max()), f.nx + 1.0)
            self.assertGreaterEqual(float(pts[:, 1].min()), -2.0)
            self.assertLessEqual(float(pts[:, 1].max()), f.ny + 1.0)


if __name__ == "__main__":
    unittest.main()