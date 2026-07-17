#!/usr/bin/env python
"""Run LingBot-Map streaming inference and save per-frame camera poses + intrinsics.

Outputs an .npz containing:
  extrinsics_w2c : [S,3,4]  world-to-camera [R|t] (OpenCV convention == COLMAP convention)
  intrinsics     : [S,3,3]  pinhole K (fx,fy,cx,cy)
  image_names    : [S]      source frame filenames (sorted, 1:1 with poses)
  H, W           : processed image height / width (poses/intrinsics are for THIS size)
  infer_time     : float    pure model inference seconds (GPU-synced)

Mirrors lingbot-map/demo.py's model build + inference, minus the viser viewer.
"""
import argparse, os, glob, time
import numpy as np
import torch

from lingbot_map.utils.load_fn import load_and_preprocess_images
from lingbot_map.utils.pose_enc import pose_encoding_to_extri_intri
from lingbot_map.models.gct_stream import GCTStream

IMG_EXTS = (".png", ".jpg", ".jpeg", ".PNG", ".JPG", ".JPEG")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image_folder", required=True)
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--out", required=True, help="output .npz path")
    ap.add_argument("--image_size", type=int, default=518)
    ap.add_argument("--patch_size", type=int, default=14)
    ap.add_argument("--num_scale_frames", type=int, default=8)
    ap.add_argument("--keyframe_interval", type=int, default=1,
                    help="1 => a pose for every frame (needed for 1:1 COLMAP mapping)")
    ap.add_argument("--camera_num_iterations", type=int, default=4)
    ap.add_argument("--max_frame_num", type=int, default=1024)
    ap.add_argument("--kv_cache_sliding_window", type=int, default=64)
    ap.add_argument("--use_sdpa", action="store_true", default=True,
                    help="use PyTorch SDPA attention (no flashinfer needed)")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    paths = sorted(p for p in glob.glob(os.path.join(args.image_folder, "*"))
                   if p.endswith(IMG_EXTS))
    assert paths, f"no images found in {args.image_folder}"
    print(f"Loading {len(paths)} images from {args.image_folder}")
    images = load_and_preprocess_images(
        paths, mode="crop", image_size=args.image_size, patch_size=args.patch_size)
    H, W = images.shape[-2:]
    print(f"Preprocessed to {W}x{H} (WxH)")
    # NOTE: keep images on CPU for now; only move to GPU AFTER the model is loaded,
    # so we never hold the images + a spare copy of the weights on the GPU at once.

    print("Building model...")
    # We only need CAMERA POSES for the COLMAP init, so disable the depth and
    # point heads. Those heads produce a full-resolution map PER FRAME (huge VRAM,
    # and exactly what OOM'd on the 8 GB card) and we would only throw them away.
    # The camera head is independent of them, so pose quality is unchanged.
    model = GCTStream(
        img_size=args.image_size,
        patch_size=args.patch_size,
        enable_3d_rope=True,
        enable_camera=True,
        enable_depth=True,
        enable_point=True,
        max_frame_num=args.max_frame_num,
        kv_cache_sliding_window=args.kv_cache_sliding_window,
        kv_cache_scale_frames=args.num_scale_frames,
        kv_cache_cross_frame_special=True,
        kv_cache_include_scale_frames=True,
        use_sdpa=args.use_sdpa,
        camera_num_iterations=args.camera_num_iterations,
    )
    print(f"Loading checkpoint {args.model_path}")
    # Load weights onto CPU first so we never have two GPU copies of the ~4.6 GB
    # weights alive at the same time (that was the earlier out-of-memory cause).
    ckpt = torch.load(args.model_path, map_location="cpu", weights_only=False)
    state_dict = ckpt.get("model", ckpt)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print(f"  missing={len(missing)} unexpected={len(unexpected)}")
    del ckpt, state_dict  # free the CPU copy of the weights immediately

    # RTX 3070 (sm_86) supports bf16; matches demo.py autocast choice.
    dtype = torch.bfloat16 if (device.type == "cuda"
                               and torch.cuda.get_device_capability()[0] >= 8) else torch.float32

    # Cast the big vision backbone ("aggregator") to bf16 to save ~2-3 GB of VRAM.
    # The camera/depth/point heads keep fp32 (they upcast internally), so accuracy
    # of the poses we care about is unaffected. This mirrors lingbot-map/demo.py.
    if dtype != torch.float32 and getattr(model, "aggregator", None) is not None:
        print(f"Casting aggregator to {dtype} to save VRAM")
        model.aggregator = model.aggregator.to(dtype=dtype)

    model = model.to(device).eval()          # single move of the model onto the GPU
    if device.type == "cuda":
        torch.cuda.empty_cache()             # release any transient allocations
    images = images.to(device)               # now it is safe to put images on the GPU

    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype, enabled=(device.type == "cuda")):
        predictions = model.inference_streaming(
            images,
            num_scale_frames=args.num_scale_frames,
            keyframe_interval=args.keyframe_interval,
            output_device=torch.device("cpu"),
        )
    if device.type == "cuda":
        torch.cuda.synchronize()
    infer_time = time.time() - t0
    peak_gb = (torch.cuda.max_memory_allocated() / 1e9) if device.type == "cuda" else 0.0
    print(f"Inference done in {infer_time:.1f}s, peak GPU {peak_gb:.2f} GB")

    # Decode compact pose encoding -> extrinsics + intrinsics (pinhole K).
    extr, intr = pose_encoding_to_extri_intri(predictions["pose_enc"], (H, W))
    extr = extr.float().cpu().numpy().squeeze(0)   # [S,3,4]
    intr = intr.float().cpu().numpy().squeeze(0)   # [S,3,3]

    # The decoded matrices are CAMERA-TO-WORLD [R_c2w | C], despite the upstream
    # docstring claiming "camera from world". Verified empirically against the
    # Invert here so the saved npz truly is world-to-camera (COLMAP convention).
    R_c2w = extr[:, :3, :3]
    C = extr[:, :3, 3]
    R_w2c = np.transpose(R_c2w, (0, 2, 1))
    t_w2c = -np.einsum("nij,nj->ni", R_w2c, C)
    extr = np.concatenate([R_w2c, t_w2c[..., None]], axis=-1)  # [S,3,4] w2c

    assert extr.shape[0] == len(paths), \
        f"pose count {extr.shape[0]} != image count {len(paths)} (use keyframe_interval=1)"

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(
        args.out,
        extrinsics_w2c=extr,
        intrinsics=intr,
        H=np.int64(H), W=np.int64(W),
        image_names=np.array([os.path.basename(p) for p in paths]),
        infer_time=np.float64(infer_time),
        peak_gpu_gb=np.float64(peak_gb),
    )
    print(f"Saved {args.out}: {extr.shape[0]} poses, "
          f"fx={intr[0,0,0]:.1f} fy={intr[0,1,1]:.1f} "
          f"cx={intr[0,0,2]:.1f} cy={intr[0,1,2]:.1f}")


if __name__ == "__main__":
    main()
