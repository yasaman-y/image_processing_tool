from PIL import Image
import cv2
import numpy as np
import os






# ==========================================
# RESIZE WITH PILLOW
# ==========================================
def resize_image(input_path, output_path, new_width=None, new_height=None, keep_aspect_ratio=True):
    """
    Resize an image to specific width and height.
    
    Args:
        input_path (str): Path to input image.
        output_path (str): Path to save resized image.
        new_width (int, optional): Target width in pixels.
        new_height (int, optional): Target height in pixels.
        keep_aspect_ratio (bool): If True, maintains aspect ratio based on the provided dimension.
    """
    
    # Check if file exists
    if not os.path.exists(input_path):
        print(f"Error: File '{input_path}' not found.")
        return

    # Open the image
    img = Image.open(input_path)
    original_width, original_height = img.size
    print(f"Original size: {original_width} x {original_height}")

    # Determine new dimensions
    if keep_aspect_ratio:
        if new_width and not new_height:
            # Calculate height based on width
            ratio = new_width / original_width
            new_height = int(original_height * ratio)
        elif new_height and not new_width:
            # Calculate width based on height
            ratio = new_height / original_height
            new_width = int(original_width * ratio)
        elif new_width and new_height:
            # If both are given, we maintain aspect by fitting inside the box
            # Calculate which dimension fits first
            width_ratio = new_width / original_width
            height_ratio = new_height / original_height
            scale = min(width_ratio, height_ratio)
            new_width = int(original_width * scale)
            new_height = int(original_height * scale)
    else:
        # Force resize to exact dimensions (may stretch)
        if not new_width: new_width = original_width
        if not new_height: new_height = original_height

    print(f"Resizing to: {new_width} x {new_height}")

    # Perform the resize
    # Resampling.LANCZOS gives the highest quality for downscaling
    resized_img = img.resize((new_width, new_height), Image.Resampling.LANCZOS)

    # Save the result
    resized_img.save(output_path)
    print(f"✅ Saved successfully to: {output_path}")




# ==========================================
# RESIZE WITH OPENCV
# ==========================================

def resize_image_cv2(input_path, output_path, new_width=None, new_height=None, keep_aspect_ratio=True):
    if not os.path.exists(input_path):
        print(f"Error: File '{input_path}' not found.")
        return

    # Load image with alpha channel (transparency) if it exists
    img = cv2.imread(input_path, cv2.IMREAD_UNCHANGED)
    if img is None:
        print("Error: Could not read image.")
        return

    original_height, original_width = img.shape[:2]
    print(f"Original size: {original_width} x {original_height}")

    # Calculate new dimensions
    if keep_aspect_ratio:
        if new_width and not new_height:
            ratio = new_width / original_width
            new_height = int(original_height * ratio)
        elif new_height and not new_width:
            ratio = new_height / original_height
            new_width = int(original_width * ratio)
        elif new_width and new_height:
            width_ratio = new_width / original_width
            height_ratio = new_height / original_height
            scale = min(width_ratio, height_ratio)
            new_width = int(original_width * scale)
            new_height = int(original_height * scale)
    else:
        if not new_width: new_width = original_width
        if not new_height: new_height = original_height

    print(f"Resizing to: {new_width} x {new_height}")

    # Resize using INTER_CUBIC (high quality for downscaling)
    resized_img = cv2.resize(img, (new_width, new_height), interpolation=cv2.INTER_CUBIC)

    # Save the image
    cv2.imwrite(output_path, resized_img)
    print(f"✅ Saved successfully to: {output_path}")

# ==========================================
# GET SIZE OF IMAGE
# ==========================================

def image_size(input_path):
    """
    Check the size of an image.
    
    Args:
        input_path (str): Path to input image.
    """
    img = Image.open(input_path)
    print(f"Width: {img.width}, Height: {img.height}")
    return img.width, img.height


def file_size_kb(input_path):
    """Return file size in kilobytes."""
    return os.path.getsize(input_path) / 1024.0


# ==========================================
# EXTRACT VIDEO FRAMES
# ==========================================

def video_to_frames(video_path, output_dir=None, frame_interval=1, image_format="jpg"):
    """Extract frames from a video and save them as image files.

    Args:
        video_path (str): Path to the input video.
        output_dir (str, optional): Directory for extracted frames. Defaults to
            a ``<video_name>_frames`` directory beside the video.
        frame_interval (int): Save one image every N video frames.
                                frame_interval=1 → 30 images/second
                                frame_interval=2 → 15 images/second
                                frame_interval=10 → 3 images/second
                                frame_interval=30 → 1 image/second
                                frame_interval=60 → 1 image every 2 seconds
        image_format (str): Output image format, such as ``jpg`` or ``png``.

    Returns:
        list[str]: Paths of the generated frame images.

    Raises:
        FileNotFoundError: If the input video does not exist.
        ValueError: If an argument is invalid or the video cannot be opened.
        OSError: If OpenCV cannot save a frame.
    """
    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"Video file '{video_path}' not found.")
    if not isinstance(frame_interval, int) or isinstance(frame_interval, bool) or frame_interval < 1:
        raise ValueError("frame_interval must be a positive integer.")

    image_format = image_format.lower().lstrip(".")
    if image_format not in {"jpg", "jpeg", "png", "webp"}:
        raise ValueError("image_format must be jpg, jpeg, png, or webp.")

    if output_dir is None:
        video_dir = os.path.dirname(os.path.abspath(video_path))
        video_name = os.path.splitext(os.path.basename(video_path))[0]
        output_dir = os.path.join(video_dir, f"{video_name}_frames")

    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"Could not open video '{video_path}'.")

    os.makedirs(output_dir, exist_ok=True)
    frame_paths = []
    frame_number = 0

    try:
        while True:
            success, frame = capture.read()
            if not success:
                break

            if frame_number % frame_interval == 0:
                filename = f"frame_{frame_number:06d}.{image_format}"
                frame_path = os.path.join(output_dir, filename)
                if not cv2.imwrite(frame_path, frame):
                    raise OSError(f"Could not save frame to '{frame_path}'.")
                frame_paths.append(frame_path)

            frame_number += 1
    finally:
        capture.release()

    return frame_paths


# ==========================================
# COMPRESS FOR WEB (smaller MB, faster site)
# ==========================================
# Nav icons on a responsive site: keep the FILE size fixed.
# CSS still scales them (40–78px). 256px is sharp on retina.
NAV_ICON_SIZE = 256


def compress_image(
    input_path,
    output_path,
    max_side=NAV_ICON_SIZE,
    quality=80,
    square=True,
):
    """
    Resize to a fixed max size and compress so pages load faster.

    - max_side=256 is the recommended size for header/nav icons.
    - Transparency is kept.
    - Use a .webp output for the smallest files, or .png to keep PNG.

    Args:
        input_path (str): Path to the original image.
        output_path (str): Where to save the compressed image.
        max_side (int): Longest side in pixels (width and height if square=True).
        quality (int): 1–95 for WebP/JPEG. Ignored for PNG.
        square (bool): If True, pad with transparency to an exact square.
    """
    if not os.path.exists(input_path):
        print(f"Error: File '{input_path}' not found.")
        return False

    img = Image.open(input_path)
    img.load()
    original_kb = file_size_kb(input_path)
    print(f"Original: {img.width} x {img.height}, {original_kb:.1f} KB")

    has_alpha = img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info)
    img = img.convert("RGBA") if has_alpha else img.convert("RGB")

    img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)

    if square:
        canvas_mode = "RGBA" if has_alpha else "RGB"
        fill = (0, 0, 0, 0) if has_alpha else (255, 255, 255)
        canvas = Image.new(canvas_mode, (max_side, max_side), fill)
        offset = ((max_side - img.width) // 2, (max_side - img.height) // 2)
        canvas.paste(img, offset, img if has_alpha else None)
        img = canvas

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    ext = os.path.splitext(output_path)[1].lower()

    save_kwargs = {}
    if ext in (".jpg", ".jpeg"):
        if img.mode == "RGBA":
            background = Image.new("RGB", img.size, (255, 255, 255))
            background.paste(img, mask=img.split()[-1])
            img = background
        else:
            img = img.convert("RGB")
        save_kwargs = {"format": "JPEG", "quality": quality, "optimize": True, "progressive": True}
    elif ext == ".webp":
        save_kwargs = {"format": "WEBP", "quality": quality, "method": 6}
    else:
        save_kwargs = {"format": "PNG", "optimize": True, "compress_level": 9}

    img.save(output_path, **save_kwargs)

    new_kb = file_size_kb(output_path)
    saved = max(original_kb - new_kb, 0)
    print(
        f"Compressed: {img.width} x {img.height}, {new_kb:.1f} KB "
        f"(-{saved:.1f} KB). Saved to {output_path}"
    )
    return True



# ==========================================
# REMOVE BACKGROUND
# ==========================================

def remove_background(input_path, output_path):
    print("Stage 1: Removing background...")
    try:
        from rembg import remove

        input_image = Image.open(input_path)
        output_image = remove(input_image)
        output_image.save(output_path, "PNG")
        print(f"Background removed. Saved to {output_path}")
        return True
    except ImportError:
        print("Error: rembg is required for background removal. Install it with 'pip install rembg'.")
        return False
    except Exception as e:
        print(f"Error removing background: {e}")
        return False
