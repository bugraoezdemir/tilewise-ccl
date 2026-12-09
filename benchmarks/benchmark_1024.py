"""The README's backend benchmark: a 1024^3 uint8 mask of mixed-scale objects, labeled and
written back by each backend.

    python benchmark_1024.py make  <mask.zarr>                   # build the mask (~16 GB RAM, minutes)
    python benchmark_1024.py boxes <mask.zarr> <boxes.json>      # the crops: halves, octant, object boxes
    python benchmark_1024.py run   <mask.zarr> <work> <out.jsonl> [--backends dask,dyna] [--crops]
    python benchmark_1024.py table <out.jsonl> [...]             # Markdown tables from one or more runs

The mask (seed 0, reproducible): a 1024^3 uint8 array (0 / 255) in 64^3 chunks, the union of
- large structures: smooth noise on a 32^3 grid, interpolated up 32x, above its 94th percentile;
- medium blobs: smooth noise on a 128^3 grid, up 8x, above its 98.5th percentile;
- small blobs: smooth noise on a 256^3 grid, up 4x, above its 99.6th percentile;
- 6000 specks of 3 x 3 x 3 voxels at random places.

Each case runs in a fresh process: label_array (Phase A, the eager part) and then the write
of the labels (Phase B) into 64^3 chunks, connectivity 2, 4 threads.
- dask: mask = da.from_zarr(...) > 0, tile 64^3 (the storage chunk), labels.to_zarr on
  dask's threaded scheduler with 4 workers;
- dyna: mask = io.read(...) > 0, tile 128^3, dyna_zarr's io.write with max_threads=4.
Recorded: label_array's time, the write's time, the peak RSS of the process, the objects
found. With --crops, each target in boxes.json is written alone as well (labels[box]).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time

N = 1024
CHUNK = 64
TILES = {"dask": (64, 64, 64), "dyna": (128, 128, 128)}
WORKERS = 4
CONNECTIVITY = 2


def _field(n, sigma, seed):
    import numpy as np
    from scipy import ndimage as ndi
    f = ndi.gaussian_filter(np.random.default_rng(seed).standard_normal((n, n, n)).astype(np.float32),
                            sigma, mode="wrap")
    return f


def _plane(low, z, factor):
    """Plane z of `low` interpolated up by `factor` (linear, cell-centred)."""
    import numpy as np
    from scipy import ndimage as ndi
    n = low.shape[0]
    zf = (z + 0.5) / factor - 0.5
    z0 = int(np.clip(np.floor(zf), 0, n - 1))
    z1 = min(z0 + 1, n - 1)
    w = float(np.clip(zf - z0, 0.0, 1.0))
    p = (1 - w) * low[z0] + w * low[z1]
    return ndi.zoom(p, factor, order=1, grid_mode=True, mode="nearest")


def make(path):
    import numpy as np
    import zarr
    layers = []
    for n, sigma, q, seed in ((32, 2.0, 94.0, 1), (128, 1.5, 98.5, 2), (256, 1.0, 99.6, 3)):
        n = n * N // 1024
        low = _field(n, sigma, seed)
        layers.append((low, N // n, float(np.percentile(low, q))))
    rng = np.random.default_rng(4)
    specks = rng.integers(1, N - 2, size=(6000 * N ** 3 // 1024 ** 3, 3))
    z = zarr.create_array(path, shape=(N, N, N), chunks=(CHUNK,) * 3, dtype="uint8", overwrite=True)
    for z0 in range(0, N, CHUNK):
        slab = np.zeros((CHUNK, N, N), dtype=bool)
        for k in range(CHUNK):
            for low, factor, thr in layers:
                slab[k] |= _plane(low, z0 + k, factor) > thr
        for cz, cy, cx in specks[(specks[:, 0] >= z0 - 1) & (specks[:, 0] < z0 + CHUNK + 1)]:
            lo, hi = max(cz - 1 - z0, 0), min(cz + 2 - z0, CHUNK)
            if lo < hi:
                slab[lo:hi, cy - 1:cy + 2, cx - 1:cx + 2] = True
        z[z0:z0 + CHUNK] = slab.astype(np.uint8) * 255
        print(f"  planes {z0}-{z0 + CHUNK - 1}", flush=True)
    print(f"mask written to {path}")


def boxes(path, out):
    """The crops of the README's second table, from scipy's labels of the whole mask."""
    import numpy as np
    import zarr
    from scipy import ndimage as ndi
    m = zarr.open_array(path, mode="r")[...] > 0
    lab, n = ndi.label(m, ndi.generate_binary_structure(3, CONNECTIVITY))
    sizes = np.bincount(lab.ravel())[1:]
    objs = ndi.find_objects(lab)
    big = int(np.argmax(sizes))
    order = np.argsort(sizes)
    med = int(order[len(order) // 2])
    box = lambda s: [[int(a.start), int(a.stop)] for a in s]
    targets = {
        "full volume": [[0, N]] * 3,
        "one half": [[0, N // 2], [0, N], [0, N]],
        "one octant": [[0, N // 2]] * 3,
        "largest object's bbox": box(objs[big]),
        "a median-sized object": box(objs[med]),
    }
    info = {"objects": int(n), "largest_voxels": int(sizes[big]), "largest_bbox": box(objs[big]),
            "median_voxels": int(sizes[med]), "foreground": float(m.mean()), "targets": targets}
    json.dump(info, open(out, "w"), indent=1)
    print(json.dumps({k: v for k, v in info.items() if k != "targets"}))


CHILD = r'''
import json, os, shutil, sys, time
backend, src, out, box = sys.argv[1], sys.argv[2], sys.argv[3], json.loads(sys.argv[4])
tile = tuple(json.loads(sys.argv[5]))
workers, conn = int(sys.argv[6]), int(sys.argv[7])
sl = tuple(slice(a, b) for a, b in box)
from tilewise_ccl import label_array
if backend == "dask":
    import dask, dask.array as da
    mask = da.from_zarr(src) > 0
    t0 = time.perf_counter()
    labels, d = label_array(mask, tile_shape=tile, connectivity=conn, max_threads=workers,
                            diagnostics=True, backend="dask")
    t1 = time.perf_counter()
    with dask.config.set(scheduler="threads", num_workers=workers):
        labels[sl].to_zarr(out, overwrite=True)
else:
    from dyna_zarr import io
    mask = io.read(src) > 0
    t0 = time.perf_counter()
    labels, d = label_array(mask, tile_shape=tile, connectivity=conn, max_threads=workers,
                            diagnostics=True, backend="dyna")
    t1 = time.perf_counter()
    io.write(labels[sl], out, chunks=(64, 64, 64), max_threads=workers, overwrite=True)
t2 = time.perf_counter()
try:
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
except ImportError:  # Windows: psutil if present, else not measured
    try:
        import psutil
        peak = psutil.Process().memory_info().peak_wset / 2 ** 20
    except ImportError:
        peak = float("nan")
shutil.rmtree(out, ignore_errors=True)
print(json.dumps({"phase_a_s": t1 - t0, "write_s": t2 - t1, "total_s": t2 - t0, "peak_mib": peak,
                  "objects": int(d["n_final_objects"])}))
'''


def _versions():
    import importlib.metadata as m
    out = {}
    for p in ("tilewise-ccl", "dyna-zarr", "dyna-zarr-core", "dask", "zarr", "numpy", "scipy"):
        try:
            out[p] = m.version(p)
        except m.PackageNotFoundError:
            out[p] = None
    return out


def run(src, work, out, backends, crops, repeats, label):
    os.makedirs(work, exist_ok=True)
    targets = {"full volume": [[0, N]] * 3}
    if crops:
        targets = json.load(open(os.path.join(work, "boxes.json")))["targets"]
    env = {"label": label, "host": os.uname().nodename if hasattr(os, "uname") else "",
           "versions": _versions(), "workers": WORKERS, "connectivity": CONNECTIVITY}
    print(env, flush=True)
    with open(out, "a") as f:
        for name, box in targets.items():
            for backend in backends:
                runs = []
                for _ in range(repeats):
                    p = subprocess.run([sys.executable, "-I", "-c", CHILD, backend, src,
                                        os.path.join(work, f"labels_{backend}.zarr"), json.dumps(box),
                                        json.dumps(TILES[backend]), str(WORKERS), str(CONNECTIVITY)],
                                       capture_output=True, text=True)
                    if p.returncode:
                        print(p.stderr[-3000:], flush=True)
                        break
                    runs.append(json.loads(p.stdout.strip().splitlines()[-1]))
                if not runs:
                    continue
                best = min(runs, key=lambda r: r["total_s"])
                r = {**env, "target": name, "box": box, "size": N, "backend": backend,
                     "tile": TILES[backend], **best,
                     "total_all_s": [x["total_s"] for x in runs]}
                f.write(json.dumps(r) + "\n"); f.flush()
                print({k: r[k] for k in ("label", "target", "backend", "phase_a_s", "write_s", "total_s",
                                         "peak_mib", "objects")}, flush=True)


def table(paths):
    rows = [json.loads(l) for p in paths for l in open(p)]
    labels = list(dict.fromkeys(r["label"] for r in rows))
    L = ["| run | backend | tile | Phase A | Phase B (write) | total | peak RSS | objects |",
         "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["target"] == "full volume":
            L.append(f"| {r['label']} | `{r['backend']}` | {r['tile'][0]}³ | {r['phase_a_s']:.1f} s | "
                     f"{r['write_s']:.1f} s | {r['total_s']:.1f} s | {r['peak_mib']:.0f} MiB | "
                     f"{r['objects']:,} |")
    targets = list(dict.fromkeys(r["target"] for r in rows))
    if len(targets) > 1:
        for lab in labels:
            got = {(r["target"], r["backend"]): r for r in rows if r["label"] == lab}
            L += ["", f"Crops, {lab}:", "",
                  "| target | % of volume | `dask` write | `dyna` write | peak RSS dask / dyna |",
                  "|---|---|---|---|---|"]
            for t in targets:
                d, y = got.get((t, "dask")), got.get((t, "dyna"))
                r = d or y
                if r is None:
                    continue
                n = 1
                for a, b in r.get("box", [[0, 1]]):
                    n *= b - a
                pct = 100 * n / r.get("size", N) ** 3 if "box" in r else float("nan")
                w = lambda x: f"{x['write_s']:.2f} s" if x else "-"
                m = lambda x: f"{x['peak_mib']:.0f}" if x else "-"
                L.append(f"| {t} | {pct:.3g}% | {w(d)} | {w(y)} | {m(d)} / {m(y)} MiB |")
    vers = {r["label"]: r["versions"] for r in rows}
    L += [""] + [f"- {k}: " + ", ".join(f"{p} {v}" for p, v in v_.items() if v) for k, v_ in vers.items()]
    print("\n".join(L))


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("make"); a.add_argument("mask")
    a = sub.add_parser("boxes"); a.add_argument("mask"); a.add_argument("out")
    a = sub.add_parser("run"); a.add_argument("mask"); a.add_argument("work"); a.add_argument("out")
    a.add_argument("--backends", default="dask,dyna"); a.add_argument("--crops", action="store_true")
    a.add_argument("--repeats", type=int, default=2); a.add_argument("--label", default="")
    a = sub.add_parser("table"); a.add_argument("runs", nargs="+")
    ap.add_argument("--size", type=int, default=1024, help="edge length (1024 for the README)")
    a = ap.parse_args()
    global N
    N = a.size
    if a.cmd == "make":
        t0 = time.perf_counter(); make(a.mask); print(f"{time.perf_counter() - t0:.0f} s")
    elif a.cmd == "boxes":
        boxes(a.mask, a.out)
    elif a.cmd == "run":
        run(a.mask, a.work, a.out, a.backends.split(","), a.crops, a.repeats, a.label)
    else:
        table(a.runs)


if __name__ == "__main__":
    main()
