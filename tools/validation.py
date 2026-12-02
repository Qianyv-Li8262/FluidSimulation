"""可复现的物理验证实验：St–Re 关系、低 Re 回流区长度、散度残差下限。

    py tools/validation.py st-re            # 约 7 分钟
    py tools/validation.py recirculation    # 约 3-6 分钟
    py tools/validation.py divergence       # 约 1 分钟
    py tools/validation.py all

不属于单元测试（太慢），但所有数字都可以在这里重新跑出来；
README / 报告里引用的就是本脚本在默认网格（224×132，D=28）上的输出。
"""

import argparse
import copy
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "fluid"))
from solver import Fluid, make_solid  # noqa: E402
import run_sim  # noqa: E402

NX, NY = 224, 132
SIZE = 14.0
D = 2.0 * SIZE
CX = int(round(0.18 * NX))
CY = int(round(0.5 * NY))
PROBE_X = int(min(NX - 2, CX + 4.0 * D))
ST_GUESS = 0.2


def build_case(re, vcg=0.08, iters=60):
    solid = make_solid(NX, NY, "circle", CX, CY, SIZE)
    return Fluid(NX, NY, solid=solid, u_inf=1.0, dt=1.0, nu=D / re,
                 iters=iters, vorticity_gain=vcg)


def st_re(re_list, vcg=0.08, settle_transits=2.5, periods=4.0):
    """尾流探针的过零频率 → St = f·D/u∞。每档 Re 独立起步。

    等待与记录窗口与默认工况一致（2.5 个穿越时间、4 个预期周期），
    并同时给出过零间隔的 MAD/中位数——真实涡街应接近 0，宽带噪声约 0.5。
    """
    print("| Re | St | 探针标准差 | 间隔 MAD/中位 | 用时 / s |")
    print("| --- | --- | --- | --- | --- |")
    dt, every = 1.0, 2
    ticks = max(8, int(round(periods * (D / ST_GUESS) / (dt * every))))
    for re in re_list:
        t0 = time.time()
        f = build_case(re, vcg)
        for _ in range(int(round(settle_transits * NX))):
            f.step()
        probe = []
        for k in range(ticks * every):
            f.step()
            if (k + 1) % every == 0:
                probe.append(float(f.v[CY, PROBE_X]))
        x = np.asarray(probe)
        st = run_sim.shed_frequency(probe, every * dt, min_std=0.04) * D
        xc = x - np.median(x)
        cross = [(i + (a / (a - b) if a != b else 0.0)) * every * dt
                 for i, (a, b) in enumerate(zip(xc[:-1], xc[1:]))
                 if (a < 0.0 <= b) or (b < 0.0 <= a)]
        gaps = np.diff(cross) if len(cross) > 1 else np.array([1.0])
        mad = float(np.median(np.abs(gaps - np.median(gaps))) / np.median(gaps))
        print("| %d | %.3f | %.3f | %.2f | %.0f |"
              % (re, st, float(np.std(probe)), mad, time.time() - t0), flush=True)


def recirculation(re_list, vcg=0.0, steps=8000, check=250):
    """回流区长度：中心线上再附着点到物体后缘的距离 / D。

    测低 Re 定常流要关掉涡度约束（vcg=0），否则它注入的能量会改变尾流形态。
    文献值（无界流）：Re=20 约 0.9D，Re=40 约 2.2D。本程序是阻塞比
    D/H≈0.21 的通道，临界 Re 被压低到约 30：Re=20 是定常的，Re=40 已经
    周期脱落，Lr 会振荡；结论里按"时均 + 范围"如实给出。

    判据：中心线 u 先做 5 点平滑，找"u>0 且之后连续 5 格仍 >0"的第一个点，
    避免数值噪声造成的孤立过零被误当成再附着。
    """
    print("| Re | vcg | 末值 Lr/D | 后半程范围 |")
    print("| --- | --- | --- | --- |")
    rear = CX + int(SIZE)
    for re in re_list:
        f = build_case(re, vcg)
        history = []
        for step in range(1, steps + 1):
            f.step()
            if step % check:
                continue
            prof = np.convolve(f.u[CY, rear:], np.ones(5) / 5.0, mode="same")
            lr = 0.0
            for i in range(prof.size - 5):
                if prof[i] > 0.0 and np.all(prof[i:i + 5] > 0.0):
                    lr = i / D
                    break
            history.append(lr)
        tail = history[len(history) // 2:]
        print("| %d | %.2f | %.2f | %.2f–%.2f |"
              % (re, vcg, history[-1], min(tail), max(tail)), flush=True)


def _dilate(mask, radius):
    """掩膜的切比雪夫距离膨胀，用来把物面附近排除出统计区域。"""
    out = mask.copy()
    ny, nx = mask.shape
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            src = mask[max(0, -dy):min(ny, ny - dy), max(0, -dx):min(nx, nx - dx)]
            dst = out[max(0, dy):min(ny, ny + dy), max(0, dx):min(nx, nx + dx)]
            dst |= src
    return out


def divergence_floor(iters_list=(60, 240, 20000), settle=560, radius=3):
    """投影次数不是瓶颈：把 iters 加大两个数量级，残差几乎不动。

    同时给出"物面 radius 格以内剔除"的 RMS，排除"残差来自物面精度"的解释。
    """
    f = build_case(300)
    for _ in range(settle):
        f.step()
    solid = f.solid
    far = ~solid & ~_dilate(solid, radius)
    # 停在投影前的一步：平流 + 扩散 + 涡度约束做完，只差压力投影
    pre = copy.deepcopy(f)
    pre._advect()
    pre._diffuse()
    pre._confinement()
    pre._apply_bc()
    print("| iters | div_before | div_before(远离物面) | div_after | div_after(远离物面) | 用时 / s |")
    print("| --- | --- | --- | --- | --- | --- |")

    def rms(g, mask):
        up = g._pad(g.u)
        vp = g._pad(g.v)
        div = 0.5 * (up[1:-1, 2:] - up[1:-1, :-2]) + 0.5 * (vp[2:, 1:-1] - vp[:-2, 1:-1])
        return float(np.sqrt(np.mean(div[mask] ** 2)))

    for it in iters_list:
        g = copy.deepcopy(pre)
        g.iters = it
        before, before_far = rms(g, ~solid), rms(g, far)
        t0 = time.time()
        g._project()
        print("| %d | %.2e | %.2e | %.2e | %.2e | %.0f |"
              % (it, before, before_far, rms(g, ~solid), rms(g, far),
                 time.time() - t0), flush=True)


def main():
    p = argparse.ArgumentParser(description="物理验证实验")
    p.add_argument("study", choices=["st-re", "recirculation", "divergence", "all"],
                   nargs="?", default="all")
    p.add_argument("--re-list", default="100,200,300,400,600,1000")
    p.add_argument("--vcg", type=float, default=0.08, help="St–Re 扫描用的涡度约束强度")
    a = p.parse_args()
    re_list = [int(v) for v in a.re_list.split(",") if v]
    if a.study in ("st-re", "all"):
        print("\n## St–Re（圆柱，vcg=%.2f）\n" % a.vcg)
        st_re(re_list, vcg=a.vcg)
    if a.study in ("recirculation", "all"):
        print("\n## 回流区长度（圆柱，vcg=0 定常）\n")
        recirculation([20, 40])
    if a.study in ("divergence", "all"):
        print("\n## 散度残差 vs 压力迭代次数（默认工况 t=560）\n")
        divergence_floor()


if __name__ == "__main__":
    main()
