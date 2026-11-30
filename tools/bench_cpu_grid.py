import argparse
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fluid.cpu_solver import CpuStepFluid
from fluid.solver import make_solid


def measure(width, height, kernel, warmup, samples, threads, tile_rows, schedule='dynamic'):
    radius = width / 16.0
    solid = make_solid(width, height, 'circle', round(width * .18), round(height * .5), radius)
    fluid = CpuStepFluid(width, height, solid=solid, dt=1.0, nu=2 * radius / 300,
                         iters=60, vorticity_gain=.08, pressure_kernel=kernel,
                         threads=threads, tile_rows=tile_rows, schedule=schedule)
    for _ in range(warmup):
        fluid.step()
    elapsed = []
    for _ in range(samples):
        start = perf_counter_ns()
        fluid.step()
        elapsed.append((perf_counter_ns() - start) / 1e6)
    return np.asarray(elapsed), fluid.last_projection.threads, fluid.schedule_profile


def main():
    parser = argparse.ArgumentParser(description='Measure a continuous stream of C++ physics steps')
    parser.add_argument('width', nargs='+', type=int, help='grid widths at the original 56:33 aspect ratio')
    parser.add_argument('--kernel', action='append', choices=('avx2', 'rolling'))
    parser.add_argument('--threads', type=int, action='append', help='OpenMP team size, repeat to compare')
    parser.add_argument('--schedule', action='append', choices=('dynamic', 'pinned-dynamic', 'static', 'weighted'))
    parser.add_argument('--tile-rows', type=int, default=8)
    parser.add_argument('--warmup', type=int, default=40)
    parser.add_argument('--samples', type=int, default=120)
    parser.add_argument('--fps', type=float, default=60, help='target physics steps per second')
    args = parser.parse_args()
    thread_counts = args.threads or (1,)
    if (min(args.width) < 4 or args.warmup < 0 or args.samples < 1 or not np.isfinite(args.fps) or
            args.fps <= 0 or min(thread_counts) < 1 or args.tile_rows < 1):
        parser.error('widths must be >= 4, warmup >= 0, and samples, fps, threads and tile rows positive')
    budget = 1000.0 / args.fps
    print(f'Physics budget {budget:.3f} ms, fixed 60 pressure and 15 diffusion iterations', flush=True)
    for width in args.width:
        height = round(width * 33 / 56)
        for kernel in args.kernel or ('rolling', 'avx2'):
            results = {}
            for requested in thread_counts:
                for schedule in args.schedule or ('dynamic',):
                    results[requested, schedule] = measure(width, height, kernel, args.warmup, args.samples,
                                                          requested, args.tile_rows, schedule)
            for (requested, schedule), (elapsed, actual, profile) in results.items():
                baseline = results.get((1, schedule))
                median, p95 = np.percentile(elapsed, (50, 95))
                fps = 1000.0 / elapsed.mean()
                on_budget = 100.0 * np.mean(elapsed <= budget)
                verdict = 'PASS' if p95 <= budget and fps >= args.fps else 'OVER'
                gain = f', speedup={np.median(baseline[0]) / median:.2f}x' if baseline is not None else ''
                groups = []
                for kind in sorted({w['efficiency_class'] for w in profile}, reverse=True):
                    workers = [w for w in profile if w['efficiency_class'] == kind]
                    groups.append(f'class{kind}={len(workers)}w/{sum(w["rows"] for w in workers)}rows'
                                  f'@{workers[0]["weight"]:.3f}')
                balance = ', ' + ' '.join(groups) if groups else ''
                print(f'{width}x{height} {kernel} threads={actual}/{requested}, tile_rows={args.tile_rows}: '
                      f'{schedule} median={median:.3f} ms, p95={p95:.3f} ms, mean_rate={fps:.1f} steps/s, '
                      f'on_budget={on_budget:.1f}%, {verdict}{gain}{balance}', flush=True)


if __name__ == '__main__':
    main()
