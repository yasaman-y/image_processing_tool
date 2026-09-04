# Image Editor

Python tools for common image edits: resize, inspect size, remove background, and upscale. Notebooks show how to run each step; reusable functions live in `utils.py`.

## Project layout

```
edite_image_phoshopi/
├── data/
│   ├── raw/          # original images (input)
│   └── edited/       # processed images (output)
├── utils.py          # resize, size check, background removal
├── resize_image.ipynb
├── scale_up.ipynb
├── requirements.txt
└── README.md
```

Put source images in `data/raw/` and write results to `data/edited/`.

## Setup

```bash
python3 -m venv my_safe_env
source my_safe_env/bin/activate
pip install -r requirements.txt
```

Then open the notebooks in Jupyter or VS Code / Cursor.

## Usage

### Check image size

```python
from utils import image_size

image_size("data/raw/your_image.png")
```

### Resize (Pillow)

High-quality resize with optional aspect-ratio lock:

```python
from utils import resize_image

resize_image(
    "data/raw/your_image.png",
    "data/edited/output_resized.png",
    new_width=800,
)
```

Pass both `new_width` and `new_height` to fit inside a box. Set `keep_aspect_ratio=False` to stretch to exact dimensions.

### Resize (OpenCV)

Same options, and it keeps an alpha channel when present:

```python
from utils import resize_image_cv2

resize_image_cv2(
    "data/raw/your_image.png",
    "data/edited/output_resized.png",
    new_width=1000,
)
```

### Remove background

```python
from utils import remove_background

remove_background(
    "data/raw/your_image.png",
    "data/edited/no_bg.png",
)
```

### Extract audio from a video

This requires the `ffmpeg` command-line program:

```python
from utils import extract_audio_from_video

audio_path = extract_audio_from_video(
    "data/raw/video.mp4",
    "data/edited/video_audio.mp3",
)
```

If the video's audio ends early, the function adds silence so the extracted
audio covers the video's full duration. If the output path is omitted, it
creates an MP3 beside the video. Pass `overwrite=True` to replace an existing
output file.

### Change video resolution

Resize a video to a target height while preserving its aspect ratio and audio:

```python
from utils import change_video_resolution

change_video_resolution(
    "data/raw/video.mp4",
    "data/edited/video_720p.mp4",
    resolution=720,
)
```

Use any positive height, such as `1080`, `720`, or `480`. Pass
`overwrite=True` to replace an existing output video.

### Create a contact sheet

Read every image in a folder and arrange them in natural filename order
(``image2.png`` before ``image10.png``):

```python
from utils import images_to_contact_sheet

images_to_contact_sheet(
    "data/raw",
    "data/edited/contact_sheet.png",
    columns=4,
    thumbnail_size=(256, 256),
    spacing=10,
)
```

For tighter spacing, image borders, and a number in the top-left corner of
each image:

```python
from utils import images_to_numbered_contact_sheet

images_to_numbered_contact_sheet(
    "data/raw",
    "data/edited/numbered_contact_sheet.png",
    columns=4,
    thumbnail_size=(256, 256),
)
```

### Notebooks

| Notebook | What it does |
| --- | --- |
| `resize_image.ipynb` | Inspect size and resize with Pillow or OpenCV |
| `scale_up.ipynb` | Remove background, then upscale (Lanczos + sharpen). Optional Real-ESRGAN cell |

Point notebook paths at files under `data/raw/` and `data/edited/`.

## Dependencies

Core packages: Pillow, OpenCV, NumPy, rembg (background removal; uses onnxruntime).

The first cell of `scale_up.ipynb` uses Real-ESRGAN (`realesrgan`, `basicsr`) and a weights file `RealESRGAN_x4plus.pth`. Those are optional and not listed in `requirements.txt`.

Emoji  1024×1024   128×128
Nav icon  1024×1024  256×256
Logo  1024×1024  512×512
