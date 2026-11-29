"""导入几何的单元测试：投影面积、掩膜打包、图片二值化与异常路径。

运行：py -m unittest discover -s tests -v
"""

import base64
import os
import struct
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "fluid"))
import geometry as geom  # noqa: E402

AIRFOIL = os.path.join(ROOT, "models", "airfoil.stl")


def write_stl(path, tris):
    with open(path, "wb") as fh:
        fh.write(b"test".ljust(80, b"\0"))
        fh.write(struct.pack("<I", len(tris)))
        for t in tris:
            fh.write(struct.pack("<3f", 0, 0, 0))
            for v in t:
                fh.write(struct.pack("<3f", *v))
            fh.write(b"\0\0")


class AirfoilMaskTest(unittest.TestCase):
    """示例翼型：y 向投影是精确矩形，z 向投影面积接近解析翼型面积。"""

    def setUp(self):
        self.nx, self.ny = 224, 132
        self.size = 14
        self.cx, self.cy = 60, 66

    def mask(self, axis):
        return geom.mesh_mask(AIRFOIL, self.nx, self.ny, self.size, self.cx, self.cy, axis=axis)

    def test_y_projection_is_chord_span_rectangle(self):
        m = self.mask("y")
        # 弦长 1 × 展长 0.5，D = 2*size = 28 格 -> 28 × 14 = 392
        self.assertLessEqual(abs(int(m.sum()) - 392), 2)
        ys, xs = np.where(m)
        self.assertGreaterEqual(xs.max() - xs.min() + 1, 27)
        self.assertGreaterEqual(ys.max() - ys.min() + 1, 13)

    def test_z_projection_matches_airfoil_area(self):
        m = self.mask("z")
        # NACA 0012 面积约 0.082 弦长²，28 格弦长 -> 约 64 格；薄翼上下缘取整会略偏大
        self.assertTrue(60 <= int(m.sum()) <= 84, int(m.sum()))
        ys, xs = np.where(m)
        self.assertEqual(xs.min(), 46)          # 前缘在 cx-14
        self.assertLessEqual(xs.max(), self.cx + 14)

    def test_x_projection_is_thickness_span_rectangle(self):
        m = self.mask("x")
        # 厚度 0.12 × 展长 0.5 = 0.06；最长边 0.5 -> 缩放 56 格/单位，约 188 格
        self.assertTrue(150 <= int(m.sum()) <= 190, int(m.sum()))

    def test_mask_is_centred(self):
        ys, xs = np.where(self.mask("z"))
        self.assertLessEqual(abs(0.5 * (xs.min() + xs.max()) - self.cx), 2.5)
        self.assertLessEqual(abs(0.5 * (ys.min() + ys.max()) - self.cy), 1.5)


class MaskEncodingTest(unittest.TestCase):
    def test_bit_packing_matches_js_bit_order(self):
        m = np.zeros((3, 5), dtype=bool)
        m[0, 0] = m[1, 2] = m[2, 4] = True
        blob = base64.b64decode(geom.encode_mask(m))
        bits = np.unpackbits(np.frombuffer(blob, dtype=np.uint8), bitorder="little")
        np.testing.assert_array_equal(bits[: m.size], m.ravel())
        self.assertEqual(len(blob), (m.size + 7) // 8)


class ImageMaskTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.size = 20
        self.nx, self.ny = 224, 132
        self.cx, self.cy = 90, 66

    def tearDown(self):
        self.dir.cleanup()

    def make_disc(self, name, rgba=False, transparent=True):
        img = Image.new("RGBA" if rgba else "L", (101, 101), (255, 255, 255, 255) if rgba else 255)
        d = ImageDraw.Draw(img)
        fill = (0, 0, 0, 255) if rgba else 0
        if rgba and transparent:
            img = Image.new("RGBA", (101, 101), (0, 0, 0, 0))
            d = ImageDraw.Draw(img)
            fill = (200, 30, 30, 255)
        d.ellipse([25, 25, 75, 75], fill=fill)
        path = os.path.join(self.dir.name, name)
        img.save(path)
        return path

    def test_dark_disc_is_object(self):
        m = geom.image_mask(self.make_disc("dark.png"), self.nx, self.ny, self.size,
                            self.cx, self.cy)
        # 裁剪后 51×51 的内容缩放到 40×40 格，圆面积占比 π*25²/51² ≈ 0.755
        self.assertTrue(1100 <= int(m.sum()) <= 1300, int(m.sum()))

    def test_invert_makes_background_object(self):
        m = geom.image_mask(self.make_disc("dark.png"), self.nx, self.ny, self.size,
                            self.cx, self.cy, invert=True)
        # 反相后物体是背景：40×40 格减去圆孔，约 1290 格
        self.assertTrue(1200 <= int(m.sum()) <= 1380, int(m.sum()))

    def test_alpha_channel_takes_priority(self):
        m = geom.image_mask(self.make_disc("alpha.png", rgba=True), self.nx, self.ny,
                            self.size, self.cx, self.cy)
        self.assertTrue(1100 <= int(m.sum()) <= 1300, int(m.sum()))


class ErrorPathTest(unittest.TestCase):
    def test_degenerate_projection_raises(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "line.stl")
            write_stl(path, [((0, 0, 0), (0, 0, 1), (0, 0, 2))])
            with self.assertRaises(ValueError):
                geom.mesh_mask(path, 64, 40, 8, 32, 20, axis="z")

    def test_unsupported_extension_raises(self):
        with self.assertRaises(ValueError):
            geom.load_mesh(os.path.join(ROOT, "models", "whatever.ply"))

    def test_obj_quad_is_triangulated(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "quad.obj")
            with open(path, "w", encoding="utf-8") as fh:
                fh.write("v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf -4 -3 -2 -1\n")
            tris = geom.load_mesh(path)
            self.assertEqual(tris.shape, (2, 3, 3))

    def test_empty_image_raises(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "white.png")
            Image.new("L", (32, 32), 255).save(path)
            with self.assertRaises(ValueError):
                geom.image_mask(path, 64, 40, 8, 32, 20)


if __name__ == "__main__":
    unittest.main()