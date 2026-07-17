# Accelerating panoramic SfM with LingBot pose priors

COLMAP's incremental mapper solves for camera poses it doesn't know. LingBot-Map
predicts those poses in one forward pass. This feeds LingBot's poses into COLMAP as
a starting point, so mapping only has to triangulate and polish instead of
bootstrapping from scratch.

**Result: mapping drops from 71s to 15s (4.7x) with better quality** — 209,235 points
at 0.749 px vs the baseline's 182,971 at 0.900 px, on 120 panoramas / RTX 3070 (8 GB).

## The pipeline

    360 panoramas -> render 12 flat views each -> extract features -> match -> MAP -> sparse/0
                                                                                 ^
                                                             only this stage changes

The first three stages are identical either way and take ~194s. Mapping is the only
thing LingBot touches.

## Setup

Two environments, because the two halves have incompatible dependencies. Neither is
included in this repo (weights and venvs are too large for git) — set them up once:

- **`lbenv/`** — a venv with PyTorch + [`lingbot_map`](https://github.com/) installed,
  plus a `weights/lingbot-map.pt` checkpoint. Runs pose prediction.
- **`colmap-pano:local`** — build from the included `Dockerfile.pano`:
  ```bash
  docker build -t colmap-pano:local -f Dockerfile.pano .
  ```
  Runs COLMAP 4.1 + pycolmap.

You also need input frames: a folder of equirectangular panoramas (`--input_image_path`
below) and the same frames as forward-facing crops for LingBot to consume
(`--image_folder` in step 1).

## Running it

All commands run from the repo root.

### 1. Predict poses (~22s, peak 5.4 GB VRAM)

```bash
./lbenv/bin/python scripts/run_lingbot.py \
  --image_folder realvid/forward_frames \
  --model_path weights/lingbot-map.pt \
  --out out/forward_lingbot.npz
```

Writes world-to-camera poses for all 120 frames. `out/forward_lingbot.npz` is already
committed, so you can skip this and go straight to step 3.

### 2. Baseline — stock COLMAP (~267s total, 71s mapping)

```bash
sg docker -c 'docker run --rm --gpus all -u $(id -u):$(id -g) \
  -v '"$PWD"':/work -v "$HOME"/.cache:/.cache \
  -w /work --entrypoint python3 colmap-pano:local \
  scripts/panorama_sfm_min.py \
    --input_image_path realvid/pano_frames \
    --output_path bench_pano/cmp_baseline \
    --matcher sequential --ba_backend caspar'
```

### 3. Hybrid — LingBot-seeded (~209s total, 15s mapping)

Identical, plus `--lingbot_npz`:

```bash
sg docker -c 'docker run --rm --gpus all -u $(id -u):$(id -g) \
  -v '"$PWD"':/work -v "$HOME"/.cache:/.cache \
  -w /work --entrypoint python3 colmap-pano:local \
  scripts/panorama_sfm_min.py \
    --input_image_path realvid/pano_frames \
    --output_path bench_pano/cmp_hybrid \
    --matcher sequential --ba_backend caspar \
    --lingbot_npz out/forward_lingbot.npz'
```

Both write a standard COLMAP model to `<output_path>/sparse/0/`, ready for a 3DGS
trainer.

Two flags that will bite you if dropped: `-v "$HOME"/.cache:/.cache` (COLMAP aborts
if it can't write there) and `--entrypoint python3` (the image's entrypoint is already
`python3`, so a bare command gets read as a filename).

### 4. Export point clouds for viewing

```bash
sg docker -c 'docker run --rm -u $(id -u):$(id -g) -v '"$PWD"':/work -w /work \
  --entrypoint python3 colmap-pano:local \
  scripts/export_ply.py bench_pano/cmp_baseline/sparse/0 out/cmp_baseline.ply'

sg docker -c 'docker run --rm -u $(id -u):$(id -g) -v '"$PWD"':/work -w /work \
  --entrypoint python3 colmap-pano:local \
  scripts/export_ply.py bench_pano/cmp_hybrid/sparse/0 out/cmp_hybrid_aligned.ply \
    --align_to bench_pano/cmp_baseline/sparse/0'
```

`--align_to` matters. SfM reconstructions are only defined up to a 7-DOF gauge
(rotation, translation, scale) — the hybrid comes out ~2.9x smaller than the baseline,
and neither is "wrong". Without aligning, the two clouds won't overlay at all.

## Results

Both runs: same input, same `sequential` matcher, same CASPAR bundle-adjustment
backend. The only variable is the mapping strategy.

|                              | Baseline | LingBot hybrid |
| ---------------------------- | -------- | -------------- |
| Render + extract + match     | 196s     | 194s           |
| **Mapping**                  | **71.2s**| **15.0s**      |
| Total wall clock             | 267.4s   | 208.8s         |
| Points                       | 182,971  | 209,235        |
| Mean reprojection error      | 0.900 px | 0.749 px       |
| Registered frames            | 120/120  | 120/120        |

Mapping is 4.7x faster. End-to-end is only 1.28x, because once you use sequential
matching, mapping is just 27% of total runtime — feature extraction and matching now
dominate and are untouched. Counting LingBot's 22.3s inference against the hybrid,
mapping-plus-inference is 37.3s vs 71.2s, still ~1.9x.

## Files

| File | What it is |
| ---- | ---------- |
| `scripts/panorama_sfm_min.py` | The contribution. Derived from COLMAP's panorama SfM example, +126/-7 lines. |
| `scripts/run_lingbot.py` | Pose prediction -> `.npz`. |
| `scripts/export_ply.py` | PLY export with optional Sim(3) alignment. |
| `Dockerfile.pano` | Builds the `colmap-pano:local` image the commands above run in. |

`panorama_sfm_min.py` is one file with two modes: without `--lingbot_npz` it is stock
COLMAP, with it the seeded path. Same rendering, same matching, same BA settings —
so the comparison above is honest rather than two different programs.

## How the seeding works

Four steps replace `incremental_mapping`:

1. **Seed** — attach each LingBot pose to its frame's `rig_from_world`, mark registered.
2. **Triangulate** — poses known, so every matched keypoint pair is two rays; intersect them.
3. **Bundle adjust** — jointly refine poses and points to minimize reprojection error.
4. **Filter + BA again** — drop bad points, re-refine. Takes ~1.3 px down to ~0.75 px.

Three things are load-bearing and non-obvious:

**Pose convention.** COLMAP projects with `pixel = Project(R * X_world + t)`, so it
needs **world-to-camera**. LingBot's decoder returns **camera-to-world** despite its
docstring saying otherwise. `run_lingbot.py` inverts before saving. Getting this wrong
places every camera at a rotated, negated position — rays stop intersecting and
triangulation throws away nearly everything. This was the original cause of a
"185k points -> 2.7k survivors" collapse.

**Rig reference frame.** LingBot sees the panorama's forward view, so its pose is
`pano_from_world`. COLMAP wants `rig_from_world`, and the rig's origin is virtual
camera 0 — which is the forward view *only* when the render type's first pitch is 0.
Under the default `overlapping`, pitches are `(-35, 0, 35)`, so camera 0 aims 35° down.
The code composes `ref_from_pano` to convert. Skipping this silently costs ~78% of
your points.

**Gauge freedom.** A reconstruction has 7 DOF no measurement constrains: rotate, shift,
or scale the whole scene and every pixel prediction is identical. The error surface is
flat along those directions, so an unconstrained global BA wanders off to ~1e150 px.
`config.fix_gauge(TWO_CAMS_FROM_WORLD)` pins two cameras and makes it well-posed.
`pycolmap.bundle_adjustment()` sets no gauge, which is why the adjuster is built by hand.

## Notes

- Numbers above are for the default `--pano_render_type overlapping` (4 yaws x 3
  pitches = 12 cameras, 1440 images, 120 poses). `non-overlapping` gives 4 cameras /
  480 images and different absolute counts.
- `--matcher sequential` disables loop detection: it costs a vocab-tree download and
  only pays off when the trajectory revisits places. A forward walk never does.
- Cameras render as `PINHOLE` rather than `SIMPLE_PINHOLE` because CASPAR (the GPU
  bundle adjuster) accepts only PINHOLE. `fx` and `fy` get the same focal and are never
  refined, so it is the same camera.
- All 12 rig cameras share one center, so the rig contributes no parallax. All depth
  comes from the camera moving between frames.

## Credits

- `scripts/panorama_sfm_min.py` is derived from COLMAP's 360° panorama SfM example,
  BSD-3-Clause. See https://github.com/colmap/colmap.
- Pose prediction uses [LingBot-Map](https://github.com/) (Apache-2.0). The model is
  vendored separately and not included in this repo.
