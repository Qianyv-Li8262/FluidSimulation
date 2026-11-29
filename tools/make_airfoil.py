"""重新生成示例模型 models/airfoil.stl。

NACA 0012 翼型（弦长 1，最大厚度 0.12）沿厚度方向拉伸成展长 0.5 的薄翼：
x = 弦向，y = 厚度方向，z = 展向。因此沿 z 轴投影得到翼型轮廓，
沿 y 轴投影得到 1 × 0.5 的矩形板。
"""

import os
import struct

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "models", "airfoil.stl")


def naca(x):
    return 0.6 * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x ** 2
                  + 0.2843 * x ** 3 - 0.1015 * x ** 4)


def main():
    n = 70
    x = 0.5 * (1 - np.cos(np.linspace(0, np.pi, n)))
    yt = naca(x)
    upper = np.stack([x - 0.5, yt], axis=1)
    lower = np.stack([x - 0.5, -yt], axis=1)[::-1]
    outline = np.vstack([upper, lower[:-1]])          # 后缘闭合，去掉重复的前缘点
    m = len(outline)
    cent = outline.mean(axis=0)
    zz = 0.25

    def cap(a, b, z):
        return ((a[0], a[1], z), (b[0], b[1], z), (cent[0], cent[1], z))

    def wall(a, b):
        return (((a[0], a[1], -zz), (b[0], b[1], -zz), (b[0], b[1], zz)),
                ((a[0], a[1], -zz), (b[0], b[1], zz), (a[0], a[1], zz)))

    tris = []
    for i in range(m):
        a, b = outline[i], outline[(i + 1) % m]
        tris.append(cap(b, a, -zz))                   # 下盖，法向 -z
        tris.append(cap(a, b, zz))                    # 上盖，法向 +z
        tris.extend(wall(a, b))

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "wb") as fh:
        fh.write(b"NACA 0012 sample airfoil, chord 1, span 0.5".ljust(80, b"\0"))
        fh.write(struct.pack("<I", len(tris)))
        for t in tris:
            fh.write(struct.pack("<3f", 0, 0, 0))
            for v in t:
                fh.write(struct.pack("<3f", *v))
            fh.write(b"\0\0")

    v = np.array(tris, dtype=float).reshape(-1, 3)
    print("wrote", OUT, "%d tris" % len(tris))
    print("bbox", v.min(0).round(4), "->", v.max(0).round(4))


if __name__ == "__main__":
    main()