#!/usr/bin/env python3
"""Export a COLMAP reconstruction to a binary .ply, optionally Sim(3)-aligned to a
reference reconstruction so the two overlay in the same coordinate frame.

SfM reconstructions are only defined up to a 7-DOF gauge (rotation, translation,
scale), so two reconstructions of the same scene generally differ by a similarity
transform -- e.g. the LingBot-seeded model comes out ~2.9x smaller than the COLMAP
baseline. Aligning first is what makes an overlay comparison meaningful.

Usage:
  export_ply.py <rec_dir> <out.ply> [--align_to <ref_rec_dir>] [--max_points N]

Defaults to ALL points (no subsampling).
"""
import argparse
from pathlib import Path

import numpy as np
import pycolmap

ap = argparse.ArgumentParser()
ap.add_argument("rec_dir", type=Path)
ap.add_argument("out", type=Path)
ap.add_argument("--align_to", type=Path, default=None,
                help="reference reconstruction to Sim(3)-align onto")
ap.add_argument("--max_points", type=int, default=0,
                help="0 = keep every point (default)")
args = ap.parse_args()

rec = pycolmap.Reconstruction(args.rec_dir)
print(f"{args.rec_dir}: {rec.num_points3D()} points, "
      f"mean reproj {rec.compute_mean_reprojection_error():.4f} px")

if args.align_to is not None:
    ref = pycolmap.Reconstruction(args.align_to)
    sim3 = pycolmap.align_reconstructions_via_proj_centers(
        rec, ref, max_proj_center_error=1e9)
    if sim3 is None:
        raise SystemExit("alignment failed -- no shared frames?")
    rec.transform(sim3)
    print(f"  aligned to {args.align_to}: scale x{sim3.scale:.4f}")

xyz = np.array([p.xyz for p in rec.points3D.values()], dtype=np.float32)
rgb = np.array([p.color for p in rec.points3D.values()], dtype=np.uint8)

if args.max_points and xyz.shape[0] > args.max_points:
    idx = np.random.default_rng(0).choice(xyz.shape[0], args.max_points, replace=False)
    xyz, rgb = xyz[idx], rgb[idx]
    print(f"  subsampled to {xyz.shape[0]}")

# binary little-endian ply: far smaller and faster to load than ascii
verts = np.empty(xyz.shape[0], dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                      ("red", "u1"), ("green", "u1"), ("blue", "u1")])
verts["x"], verts["y"], verts["z"] = xyz.T
verts["red"], verts["green"], verts["blue"] = rgb.T

header = (
    "ply\n"
    "format binary_little_endian 1.0\n"
    f"element vertex {xyz.shape[0]}\n"
    "property float x\nproperty float y\nproperty float z\n"
    "property uchar red\nproperty uchar green\nproperty uchar blue\n"
    "end_header\n"
).encode("ascii")

args.out.parent.mkdir(parents=True, exist_ok=True)
with open(args.out, "wb") as fh:
    fh.write(header)
    fh.write(verts.tobytes())
print(f"saved {args.out}: {xyz.shape[0]} pts")
