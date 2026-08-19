from PIL import Image
import cv2
import numpy as np
import os
from rembg import remove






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
        input_image = Image.open(input_path)
        output_image = remove(input_image)
        output_image.save(output_path, "PNG")
        print(f"Background removed. Saved to {output_path}")
        return True
    except Exception as e:
        print(f"Error removing background: {e}")
        return False
