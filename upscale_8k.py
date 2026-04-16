#!/usr/bin/env python3
"""
4K → 8K Upscaler using Real-ESRGAN
Supports: Images (PNG, JPG, WEBP, BMP, TIFF) and Videos (MP4, MKV, MOV, AVI)
Runs fully offline after the first-time model download.

Requirements:
    pip install realesrgan basicsr opencv-python-headless tqdm torch torchvision

For video support, also install ffmpeg:
    macOS:   brew install ffmpeg
    Ubuntu:  sudo apt install ffmpeg
    Windows: https://ffmpeg.org/download.html
"""
import sys
import types
from torchvision.transforms.functional import rgb_to_grayscale
_ft_module = types.ModuleType("torchvision.transforms.functional_tensor")
_ft_module.rgb_to_grayscale = rgb_to_grayscale
sys.modules["torchvision.transforms.functional_tensor"] = _ft_module

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Model setup
# ---------------------------------------------------------------------------

MODEL_URLS = {
    "RealESRGAN_x4plus": (
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
        4,
        23,   # num_block
    ),
    "RealESRGAN_x4plus_anime_6B": (
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth",
        4,
        6,    # num_block (smaller, faster, best for anime/illustration)
    ),
    "RealESRNet_x4plus": (
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.1/RealESRNet_x4plus.pth",
        4,
        23,
    ),
}

DEFAULT_MODEL = "RealESRGAN_x4plus"

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff", ".tif"}
VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".m4v", ".wmv"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def check_ffmpeg() -> bool:
    """Return True if ffmpeg is available in PATH."""
    return shutil.which("ffmpeg") is not None


def get_video_info(video_path: str) -> dict:
    """Extract fps, width, height, has_audio via ffprobe."""
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height,avg_frame_rate,nb_frames",
        "-of", "default=noprint_wrappers=1",
        video_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    info = {}
    for line in result.stdout.strip().splitlines():
        key, _, value = line.partition("=")
        info[key.strip()] = value.strip()

    # Parse fps (may be a fraction like "30000/1001")
    fps_raw = info.get("avg_frame_rate", "30/1")
    try:
        num, den = fps_raw.split("/")
        fps = float(num) / float(den)
    except Exception:
        fps = 30.0

    # Check for audio stream
    audio_cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "a:0",
        "-show_entries", "stream=codec_type",
        "-of", "default=noprint_wrappers=1",
        video_path,
    ]
    audio_result = subprocess.run(audio_cmd, capture_output=True, text=True)
    has_audio = "codec_type=audio" in audio_result.stdout

    return {
        "width": int(info.get("width", 3840)),
        "height": int(info.get("height", 2160)),
        "fps": fps,
        "nb_frames": int(info.get("nb_frames", 0)) if info.get("nb_frames", "N/A") != "N/A" else 0,
        "has_audio": has_audio,
    }


def build_upsampler(model_name: str, weights_dir: str, tile: int, half: bool):
    """
    Build and return a RealESRGANer instance.
    Model weights are downloaded on first use and cached in `weights_dir`.
    """
    try:
        from basicsr.archs.rrdbnet_arch import RRDBNet
        from realesrgan import RealESRGANer
    except ImportError as exc:
        print(
            f"\n[ERROR] Missing dependency: {exc}\n"
            "Install with:  pip install realesrgan basicsr\n"
        )
        sys.exit(1)

    url, scale, num_block = MODEL_URLS[model_name]
    os.makedirs(weights_dir, exist_ok=True)
    model_path = os.path.join(weights_dir, f"{model_name}.pth")

    # Download weights once if not present
    if not os.path.isfile(model_path):
        print(f"[INFO] Downloading model weights to {model_path} ...")
        import urllib.request
        urllib.request.urlretrieve(url, model_path)
        print("[INFO] Download complete. Model will be used offline from now on.")

    model = RRDBNet(
        num_in_ch=3,
        num_out_ch=3,
        num_feat=64,
        num_block=num_block,
        num_grow_ch=32,
        scale=scale,
    )

    # Use half-precision on CUDA for speed; force full precision on CPU/MPS
    device = (
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    use_half = half and device == "cuda"

    print(f"[INFO] Using device: {device}  |  half-precision: {use_half}")
    if device == "cpu":
        print("[WARN] CPU mode is slow for large images. Expect long processing times.")

    upsampler = RealESRGANer(
        scale=scale,
        model_path=model_path,
        model=model,
        tile=tile,
        tile_pad=10,
        pre_pad=0,
        half=use_half,
        device=device,
    )
    return upsampler, scale


# ---------------------------------------------------------------------------
# Image upscaling
# ---------------------------------------------------------------------------

def upscale_image(
    input_path: str,
    output_path: str,
    upsampler,
    outscale: float = 2.0,
) -> None:
    """Upscale a single image and write the result."""
    img = cv2.imread(input_path, cv2.IMREAD_UNCHANGED)
    if img is None:
        print(f"[WARN] Could not read image: {input_path}  — skipping.")
        return

    # Real-ESRGAN works in BGR (cv2 default); pass directly
    try:
        output, _ = upsampler.enhance(img, outscale=outscale)
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            print(
                "\n[ERROR] GPU out of memory. Try increasing --tile (e.g. --tile 512) "
                "or running with --no-half.\n"
            )
        raise

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    cv2.imwrite(output_path, output)
    print(f"[OK] {input_path}  →  {output_path}")


def upscale_image_batch(
    inputs: list[str],
    output_dir: str,
    upsampler,
    outscale: float,
    suffix: str,
) -> None:
    for path in tqdm(inputs, desc="Upscaling images", unit="img"):
        stem = Path(path).stem
        ext = Path(path).suffix.lower()
        # Always save as PNG to preserve full 8K quality
        out_name = f"{stem}{suffix}.png"
        out_path = os.path.join(output_dir, out_name)
        upscale_image(path, out_path, upsampler, outscale)


# ---------------------------------------------------------------------------
# Video upscaling
# ---------------------------------------------------------------------------

def upscale_video(
    input_path: str,
    output_path: str,
    upsampler,
    outscale: float,
    fps_override: float | None,
    codec: str,
    crf: int,
) -> None:
    """
    Upscale a video by:
      1. Extracting all frames via ffmpeg (lossless PNG)
      2. Upscaling each frame with Real-ESRGAN
      3. Re-encoding to video with the original audio track preserved
    """
    if not check_ffmpeg():
        print(
            "\n[ERROR] ffmpeg not found in PATH. Install it to process videos.\n"
            "  macOS:   brew install ffmpeg\n"
            "  Ubuntu:  sudo apt install ffmpeg\n"
            "  Windows: https://ffmpeg.org/download.html\n"
        )
        sys.exit(1)

    info = get_video_info(input_path)
    fps = fps_override if fps_override else info["fps"]
    print(
        f"[INFO] Video: {info['width']}x{info['height']} @ {fps:.3f} fps  "
        f"|  audio: {info['has_audio']}"
    )

    with tempfile.TemporaryDirectory(prefix="esrgan_frames_") as tmp_dir:
        raw_dir = os.path.join(tmp_dir, "raw")
        up_dir = os.path.join(tmp_dir, "upscaled")
        os.makedirs(raw_dir)
        os.makedirs(up_dir)

        # Step 1 — Extract frames (lossless)
        print("[1/3] Extracting frames …")
        extract_cmd = [
            "ffmpeg", "-i", input_path,
            "-qscale:v", "1", "-qmin", "1", "-qmax", "1",
            "-vsync", "0",
            os.path.join(raw_dir, "frame%08d.png"),
        ]
        subprocess.run(extract_cmd, check=True, capture_output=True)
        frames = sorted(Path(raw_dir).glob("frame*.png"))
        print(f"[INFO] Extracted {len(frames)} frames.")

        # Step 2 — Upscale each frame
        print("[2/3] Upscaling frames …")
        for frame_path in tqdm(frames, desc="Frames", unit="frame"):
            out_frame = os.path.join(up_dir, frame_path.name)
            img = cv2.imread(str(frame_path), cv2.IMREAD_UNCHANGED)
            if img is None:
                continue
            output, _ = upsampler.enhance(img, outscale=outscale)
            cv2.imwrite(out_frame, output)

        # Step 3 — Re-encode video
        print("[3/3] Re-encoding video …")
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

        encode_cmd = [
            "ffmpeg", "-y",
            "-framerate", str(fps),
            "-i", os.path.join(up_dir, "frame%08d.png"),
        ]

        if info["has_audio"]:
            encode_cmd += ["-i", input_path, "-map", "0:v", "-map", "1:a"]
        
        encode_cmd += [
            "-c:v", codec,
            "-crf", str(crf),
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
        ]

        if info["has_audio"]:
            encode_cmd += ["-c:a", "aac", "-b:a", "320k"]

        encode_cmd.append(output_path)
        subprocess.run(encode_cmd, check=True)

    print(f"[OK] Video saved → {output_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Upscale 4K images/videos to 8K using Real-ESRGAN (fully offline).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Upscale a single image
  python upscale_8k.py input.png

  # Upscale a video
  python upscale_8k.py input.mp4

  # Upscale all images in a folder
  python upscale_8k.py ./my_images/ --output ./upscaled/

  # Use the anime model (faster, sharper on drawn content)
  python upscale_8k.py input.png --model RealESRGAN_x4plus_anime_6B

  # Custom scale (e.g. exactly 2× for 4K→8K when source is already 4K)
  python upscale_8k.py input.png --scale 2

  # Reduce tile size if you run out of VRAM
  python upscale_8k.py input.png --tile 512
        """,
    )
    parser.add_argument("input", help="Input file or folder path")
    parser.add_argument(
        "-o", "--output",
        default=None,
        help="Output file or folder (default: auto-named next to input)",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        choices=list(MODEL_URLS.keys()),
        help=f"Model to use (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=2.0,
        help=(
            "Output scale factor relative to input (default: 2.0). "
            "For true 4K→8K use 2. The AI model always runs at 4× internally; "
            "the output is then resized to the requested scale."
        ),
    )
    parser.add_argument(
        "--tile",
        type=int,
        default=400,
        help=(
            "Tile size for processing (default: 400). "
            "Lower values use less VRAM but are slower. Use 0 to disable tiling."
        ),
    )
    parser.add_argument(
        "--no-half",
        action="store_true",
        help="Disable half-precision (FP16). Use if you get NaN artifacts on some GPUs.",
    )
    parser.add_argument(
        "--suffix",
        default="_8K",
        help='Suffix appended to output filenames (default: "_8K")',
    )
    parser.add_argument(
        "--weights-dir",
        default=os.path.join(os.path.expanduser("~"), ".cache", "realesrgan"),
        help="Directory to store downloaded model weights (default: ~/.cache/realesrgan)",
    )
    # Video-specific
    parser.add_argument(
        "--fps",
        type=float,
        default=None,
        help="Override output video FPS (default: match source)",
    )
    parser.add_argument(
        "--codec",
        default="libx265",
        choices=["libx264", "libx265", "libvpx-vp9"],
        help="Video codec for output (default: libx265 / HEVC for best 8K compression)",
    )
    parser.add_argument(
        "--crf",
        type=int,
        default=18,
        help="Video quality (CRF). Lower = better quality, larger file. Default: 18",
    )
    return parser.parse_args()


def resolve_output(input_path: str, output_arg: str | None, suffix: str, is_video: bool) -> str:
    """Determine output path when not explicitly set."""
    if output_arg:
        return output_arg
    p = Path(input_path)
    ext = ".mp4" if is_video else ".png"
    return str(p.parent / f"{p.stem}{suffix}{ext}")


def collect_inputs(path: str) -> tuple[list[str], list[str]]:
    """Return (image_paths, video_paths) from a file or directory."""
    p = Path(path)
    if p.is_file():
        ext = p.suffix.lower()
        if ext in IMAGE_EXTS:
            return [str(p)], []
        elif ext in VIDEO_EXTS:
            return [], [str(p)]
        else:
            print(f"[WARN] Unsupported extension '{ext}'. Skipping.")
            return [], []
    elif p.is_dir():
        images, videos = [], []
        for f in sorted(p.iterdir()):
            ext = f.suffix.lower()
            if ext in IMAGE_EXTS:
                images.append(str(f))
            elif ext in VIDEO_EXTS:
                videos.append(str(f))
        return images, videos
    else:
        print(f"[ERROR] Path not found: {path}")
        sys.exit(1)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    images, videos = collect_inputs(args.input)
    total = len(images) + len(videos)

    if total == 0:
        print("[ERROR] No supported image or video files found.")
        sys.exit(1)

    print(f"[INFO] Found {len(images)} image(s) and {len(videos)} video(s) to process.")

    # Build model once (shared for all inputs)
    upsampler, model_scale = build_upsampler(
        model_name=args.model,
        weights_dir=args.weights_dir,
        tile=args.tile,
        half=not args.no_half,
    )

    # --- Images ---
    if images:
        if Path(args.input).is_dir():
            out_dir = args.output or os.path.join(args.input, f"upscaled{args.suffix}")
        else:
            out_dir = args.output or str(Path(args.input).parent)
        upscale_image_batch(images, out_dir, upsampler, args.scale, args.suffix)

    # --- Videos ---
    for vid in videos:
        if Path(args.input).is_dir():
            out_dir = args.output or os.path.join(args.input, f"upscaled{args.suffix}")
            os.makedirs(out_dir, exist_ok=True)
            stem = Path(vid).stem
            out_path = os.path.join(out_dir, f"{stem}{args.suffix}.mp4")
        else:
            out_path = resolve_output(vid, args.output, args.suffix, is_video=True)

        print(f"\n[VIDEO] Processing: {vid}")
        upscale_video(
            input_path=vid,
            output_path=out_path,
            upsampler=upsampler,
            outscale=args.scale,
            fps_override=args.fps,
            codec=args.codec,
            crf=args.crf,
        )

    print("\n✅  All done!")


if __name__ == "__main__":
    main()