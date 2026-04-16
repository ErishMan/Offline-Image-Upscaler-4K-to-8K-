
### Model Options

| Model | Best For | Speed |
|---|---|---|
| `RealESRGAN_x4plus` | Real-world photos (default) | Medium |
| `RealESRGAN_x4plus_anime_6B` | Anime, illustrations, drawn art | Fast |
| `RealESRNet_x4plus` | Smoother output, less sharpening | Medium |

```bash
python upscale_8k.py art.png --model RealESRGAN_x4plus_anime_6B
```

---

## Platform-Specific Tips

### macOS (Apple Silicon)

- The script automatically uses **MPS** (Metal GPU acceleration) — you will see `[INFO] Using device: mps`
- Apple Silicon's unified memory allows larger tile sizes than a dedicated GPU:
  ```bash
  python upscale_8k.py photo.jpg --tile 768
  ```
- Input images dragged from Finder are natively supported as JPEG
- **HEIC files** (from Photos app) require an extra step — see [HEIC Support](#heic-support-macos) below

### Windows (NVIDIA GPU)

- Ensure you installed the CUDA version of PyTorch for maximum speed
- You will see `[INFO] Using device: cuda  |  half-precision: True`
- If you get VRAM out-of-memory errors, reduce the tile size:
  ```cmd
  python upscale_8k.py photo.jpg --tile 256
  ```

### Linux

- Works with both NVIDIA (CUDA) and AMD (ROCm) GPUs if PyTorch is installed with the correct backend
- For CPU-only servers, expect long processing times for 4K content

---

## HEIC Support (macOS)

Images exported directly from the Apple Photos app may be in HEIC format. To add HEIC support:

**1. Install pillow-heif**
```bash
pip install pillow-heif
```

**2. Add to the top of `upscale_8k.py`** (after the torchvision patch):
```python
from pillow_heif import register_heif_opener
register_heif_opener()
```

**3. Add HEIC extensions to the supported list** in `upscale_8k.py`:
```python
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff", ".tif", ".heic", ".heif"}
```

**4. Update the imread fallback** inside the `upscale_image()` function:
```python
from PIL import Image
img = cv2.imread(input_path, cv2.IMREAD_UNCHANGED)
if img is None:
    pil_img = Image.open(input_path).convert("RGB")
    img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
```

---

## Output Format

- **Images** are always saved as **PNG** regardless of input format, to avoid re-compression quality loss
- **Videos** are saved as **MP4** using H.265 (HEVC) by default for best 8K compression
- Output files are named with a `_8K` suffix by default (e.g. `photo_8K.png`)

---

## Troubleshooting

| Error | Cause | Fix |
|---|---|---|
| `No module named 'torchvision.transforms.functional_tensor'` | torchvision 0.17+ incompatibility with basicsr | Add the shim patch to the top of the script (see above) |
| `PytorchStreamReader failed reading zip archive` | Corrupted model weights file | Delete and re-download the `.pth` file manually with curl |
| `RuntimeError: out of memory` | VRAM exhausted processing large frame | Reduce `--tile` to 256 or lower |
| `zsh: command not found: wget` | wget not installed on macOS | Use `curl -L` instead (built into macOS) |
| `ffmpeg: command not found` | ffmpeg not installed or not in PATH | macOS: `brew install ffmpeg` / Windows: add ffmpeg `bin/` to PATH |
| Video output has no audio | Source video had no audio stream | Expected behaviour — not an error |

---

## License

This project uses [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) by Xintao Wang, licensed under the BSD 3-Clause License.
### Model Options

| Model | Best For | Speed |
|---|---|---|
| `RealESRGAN_x4plus` | Real-world photos (default) | Medium |
| `RealESRGAN_x4plus_anime_6B` | Anime, illustrations, drawn art | Fast |
| `RealESRNet_x4plus` | Smoother output, less sharpening | Medium |

```bash
python upscale_8k.py art.png --model RealESRGAN_x4plus_anime_6B
```

---

## Platform-Specific Tips

### macOS (Apple Silicon)

- The script automatically uses **MPS** (Metal GPU acceleration) — you will see `[INFO] Using device: mps`
- Apple Silicon's unified memory allows larger tile sizes than a dedicated GPU:
  ```bash
  python upscale_8k.py photo.jpg --tile 768
  ```
- Input images dragged from Finder are natively supported as JPEG
- **HEIC files** (from Photos app) require an extra step — see [HEIC Support](#heic-support-macos) below

### Windows (NVIDIA GPU)

- Ensure you installed the CUDA version of PyTorch for maximum speed
- You will see `[INFO] Using device: cuda  |  half-precision: True`
- If you get VRAM out-of-memory errors, reduce the tile size:
  ```cmd
  python upscale_8k.py photo.jpg --tile 256
  ```

### Linux

- Works with both NVIDIA (CUDA) and AMD (ROCm) GPUs if PyTorch is installed with the correct backend
- For CPU-only servers, expect long processing times for 4K content

---

## HEIC Support (macOS)

Images exported directly from the Apple Photos app may be in HEIC format. To add HEIC support:

**1. Install pillow-heif**
```bash
pip install pillow-heif
```

**2. Add to the top of `upscale_8k.py`** (after the torchvision patch):
```python
from pillow_heif import register_heif_opener
register_heif_opener()
```

**3. Add HEIC extensions to the supported list** in `upscale_8k.py`:
```python
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff", ".tif", ".heic", ".heif"}
```

**4. Update the imread fallback** inside the `upscale_image()` function:
```python
from PIL import Image
img = cv2.imread(input_path, cv2.IMREAD_UNCHANGED)
if img is None:
    pil_img = Image.open(input_path).convert("RGB")
    img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
```

---

## Output Format

- **Images** are always saved as **PNG** regardless of input format, to avoid re-compression quality loss
- **Videos** are saved as **MP4** using H.265 (HEVC) by default for best 8K compression
- Output files are named with a `_8K` suffix by default (e.g. `photo_8K.png`)

---

## Troubleshooting

| Error | Cause | Fix |
|---|---|---|
| `No module named 'torchvision.transforms.functional_tensor'` | torchvision 0.17+ incompatibility with basicsr | Add the shim patch to the top of the script (see above) |
| `PytorchStreamReader failed reading zip archive` | Corrupted model weights file | Delete and re-download the `.pth` file manually with curl |
| `RuntimeError: out of memory` | VRAM exhausted processing large frame | Reduce `--tile` to 256 or lower |
| `zsh: command not found: wget` | wget not installed on macOS | Use `curl -L` instead (built into macOS) |
| `ffmpeg: command not found` | ffmpeg not installed or not in PATH | macOS: `brew install ffmpeg` / Windows: add ffmpeg `bin/` to PATH |
| Video output has no audio | Source video had no audio stream | Expected behaviour — not an error |

---

## License

This project uses [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) by Xintao Wang, licensed under the BSD 3-Clause License.