from PIL import Image, ImageDraw, ImageEnhance, ImageFont, ImageOps
import cv2
import numpy as np
import os
import re
import shutil
import subprocess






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
# EXTRACT AUDIO FROM VIDEO
# ==========================================

def extract_audio_from_video(video_path, output_path=None, overwrite=False):
    """Extract a video's full audio timeline with FFmpeg.

    The output codec is selected by FFmpeg from the output extension. Common
    choices include ``.mp3``, ``.wav``, ``.m4a``, ``.aac``, and ``.flac``. If
    the source audio ends before the video, silence is appended so the output
    covers the video's complete duration.

    Args:
        video_path (str or os.PathLike): Path to the source video.
        output_path (str or os.PathLike, optional): Destination audio path.
            Defaults to ``<video_name>.mp3`` beside the source video.
        overwrite (bool): Replace an existing output file when True.

    Returns:
        str: Path to the extracted audio file.

    Raises:
        FileNotFoundError: If the video or FFmpeg tools cannot be found.
        FileExistsError: If the destination exists and overwrite is False.
        ValueError: If output_path has no file extension.
        RuntimeError: If FFmpeg cannot extract the audio track.
    """
    video_path = os.fspath(video_path)
    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"Video file '{video_path}' not found.")

    if output_path is None:
        video_dir = os.path.dirname(os.path.abspath(video_path))
        video_name = os.path.splitext(os.path.basename(video_path))[0]
        output_path = os.path.join(video_dir, f"{video_name}.mp3")
    else:
        output_path = os.fspath(output_path)

    if not os.path.splitext(output_path)[1]:
        raise ValueError("output_path must include an audio file extension.")
    if os.path.abspath(video_path) == os.path.abspath(output_path):
        raise ValueError("output_path must be different from video_path.")
    if os.path.exists(output_path) and not overwrite:
        raise FileExistsError(
            f"Output file '{output_path}' already exists. Set overwrite=True to replace it."
        )

    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path is None:
        raise FileNotFoundError(
            "FFmpeg is required to extract audio, but it was not found on PATH."
        )

    ffprobe_path = shutil.which("ffprobe")
    if ffprobe_path is None:
        raise FileNotFoundError(
            "FFprobe is required to determine the video duration, but it was not found on PATH."
        )

    duration_result = subprocess.run(
        [
            ffprobe_path,
            "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            video_path,
        ],
        capture_output=True,
        text=True,
    )
    try:
        video_duration = float(duration_result.stdout.strip())
    except ValueError as error:
        details = duration_result.stderr.strip() or "No video duration was reported."
        raise RuntimeError(
            f"Could not determine the duration of '{video_path}': {details}"
        ) from error
    if video_duration <= 0:
        raise RuntimeError(f"Video '{video_path}' has an invalid duration.")

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    command = [
        ffmpeg_path,
        "-hide_banner",
        "-loglevel", "error",
        "-y" if overwrite else "-n",
        "-i", video_path,
        "-vn",
        "-af", "apad",
        "-t", f"{video_duration:.9f}",
        output_path,
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        error = result.stderr.strip() or "Unknown FFmpeg error."
        raise RuntimeError(f"Could not extract audio from '{video_path}': {error}")

    return output_path


# ==========================================
# CHANGE VIDEO RESOLUTION
# ==========================================

def change_video_resolution(
    video_path,
    output_path,
    resolution=720,
    overwrite=False,
    crf=23,
    preset="medium",
):
    """Resize a video while preserving its aspect ratio and audio.

    ``resolution`` is the desired video height. The output width is calculated
    automatically and rounded to an even number for codec compatibility.

    Args:
        video_path (str or os.PathLike): Path to the source video.
        output_path (str or os.PathLike): Path for the resized video.
        resolution (int): Target height, such as 1080, 720, or 480.
        overwrite (bool): Replace an existing output file when True.
        crf (int): H.264 quality from 0 (lossless) to 51 (lowest quality).
        preset (str): FFmpeg encoding-speed preset.

    Returns:
        str: Path to the resized video.
    """
    video_path = os.fspath(video_path)
    output_path = os.fspath(output_path)

    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"Video file '{video_path}' not found.")
    if not isinstance(resolution, int) or isinstance(resolution, bool) or resolution < 1:
        raise ValueError("resolution must be a positive integer.")
    if not isinstance(crf, int) or isinstance(crf, bool) or not 0 <= crf <= 51:
        raise ValueError("crf must be an integer from 0 to 51.")

    allowed_presets = {
        "ultrafast", "superfast", "veryfast", "faster", "fast", "medium",
        "slow", "slower", "veryslow",
    }
    if preset not in allowed_presets:
        raise ValueError(f"preset must be one of: {', '.join(sorted(allowed_presets))}.")
    if not os.path.splitext(output_path)[1]:
        raise ValueError("output_path must include a video file extension.")
    if os.path.abspath(video_path) == os.path.abspath(output_path):
        raise ValueError("output_path must be different from video_path.")
    if os.path.exists(output_path) and not overwrite:
        raise FileExistsError(
            f"Output file '{output_path}' already exists. Set overwrite=True to replace it."
        )

    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path is None:
        raise FileNotFoundError(
            "FFmpeg is required to resize video, but it was not found on PATH."
        )

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    command = [
        ffmpeg_path,
        "-hide_banner",
        "-loglevel", "error",
        "-y" if overwrite else "-n",
        "-i", video_path,
        "-vf", f"scale=-2:{resolution}",
        "-c:v", "libx264",
        "-crf", str(crf),
        "-preset", preset,
        "-c:a", "copy",
        output_path,
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        error = result.stderr.strip() or "Unknown FFmpeg error."
        raise RuntimeError(f"Could not resize video '{video_path}': {error}")

    return output_path


# ==========================================
# GENERATE DARKENING FRAMES
# ==========================================

def generate_darkening_frames(
    image_path,
    number_of_frames,
    output_dir=None,
    final_brightness=0.0,
    image_format="png",
):
    """Generate a smooth sequence from the original image to a darker image.

    Args:
        image_path (str): Path to the source image.
        number_of_frames (int): Total number of images to generate. The first
            frame is the original image and the last is the darkest.
        output_dir (str, optional): Directory for generated images. Defaults to
            a ``<image_name>_darkening_frames`` directory beside the image.
        final_brightness (float): Brightness of the last frame, from 0.0
            (black) to 1.0 (original brightness).
        image_format (str): Output format: png, jpg, jpeg, or webp.

    Returns:
        list[str]: Paths of the generated images in order.
    """
    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"Image file '{image_path}' not found.")
    if (
        not isinstance(number_of_frames, int)
        or isinstance(number_of_frames, bool)
        or number_of_frames < 1
    ):
        raise ValueError("number_of_frames must be a positive integer.")
    if not isinstance(final_brightness, (int, float)) or isinstance(final_brightness, bool):
        raise ValueError("final_brightness must be a number from 0.0 to 1.0.")
    if not 0.0 <= final_brightness <= 1.0:
        raise ValueError("final_brightness must be between 0.0 and 1.0.")

    image_format = image_format.lower().lstrip(".")
    if image_format not in {"jpg", "jpeg", "png", "webp"}:
        raise ValueError("image_format must be jpg, jpeg, png, or webp.")

    if output_dir is None:
        image_dir = os.path.dirname(os.path.abspath(image_path))
        image_name = os.path.splitext(os.path.basename(image_path))[0]
        output_dir = os.path.join(image_dir, f"{image_name}_darkening_frames")

    os.makedirs(output_dir, exist_ok=True)
    frame_paths = []

    with Image.open(image_path) as source_image:
        source_image.load()
        if image_format in {"jpg", "jpeg"} and source_image.mode not in {"RGB", "L"}:
            source_image = source_image.convert("RGB")

        for frame_number in range(number_of_frames):
            progress = frame_number / (number_of_frames - 1) if number_of_frames > 1 else 0.0
            smooth_progress = progress * progress * (3.0 - 2.0 * progress)
            brightness = 1.0 - smooth_progress * (1.0 - final_brightness)
            frame = ImageEnhance.Brightness(source_image).enhance(brightness)

            filename = f"darkening_frame_{frame_number:06d}.{image_format}"
            frame_path = os.path.join(output_dir, filename)
            frame.save(frame_path)
            frame_paths.append(frame_path)

    return frame_paths


# ==========================================
# CREATE VIDEO FROM FRAMES
# ==========================================

def frames_to_video(frames, output_path, fps=30, codec="mp4v"):
    """Create a video from image frames.

    Args:
        frames (str or iterable[str]): A directory containing image frames, or
            an ordered iterable of frame paths. Directory frames are sorted by
            filename.
        output_path (str): Path of the video to create, such as ``output.mp4``.
        fps (float): Number of frames shown per second.
        codec (str): Four-character OpenCV video codec. ``mp4v`` works well
            with MP4 output.

    Returns:
        str: Path to the generated video.
    """
    if not isinstance(fps, (int, float)) or isinstance(fps, bool) or fps <= 0:
        raise ValueError("fps must be a positive number.")
    if not isinstance(codec, str) or len(codec) != 4:
        raise ValueError("codec must contain exactly four characters.")

    if isinstance(frames, (str, os.PathLike)):
        frames_path = os.fspath(frames)
        if not os.path.isdir(frames_path):
            raise NotADirectoryError(f"Frames directory '{frames_path}' not found.")
        supported_extensions = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
        frame_paths = sorted(
            os.path.join(frames_path, filename)
            for filename in os.listdir(frames_path)
            if filename.lower().endswith(supported_extensions)
        )
    else:
        frame_paths = [os.fspath(path) for path in frames]

    if not frame_paths:
        raise ValueError("No image frames were provided.")

    first_frame = cv2.imread(frame_paths[0], cv2.IMREAD_COLOR)
    if first_frame is None:
        raise ValueError(f"Could not read frame '{frame_paths[0]}'.")

    height, width = first_frame.shape[:2]
    output_dir = os.path.dirname(os.path.abspath(output_path))
    os.makedirs(output_dir, exist_ok=True)

    writer = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*codec),
        float(fps),
        (width, height),
    )
    if not writer.isOpened():
        writer.release()
        raise OSError(f"Could not create video '{output_path}' with codec '{codec}'.")

    try:
        for frame_path in frame_paths:
            frame = cv2.imread(frame_path, cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError(f"Could not read frame '{frame_path}'.")
            if frame.shape[:2] != (height, width):
                raise ValueError(
                    f"Frame '{frame_path}' has size {frame.shape[1]}x{frame.shape[0]}; "
                    f"expected {width}x{height}."
                )
            writer.write(frame)
    finally:
        writer.release()

    return output_path


# ==========================================
# CREATE CONTACT SHEET FROM A FOLDER
# ==========================================

def images_to_contact_sheet(
    input_dir,
    output_path,
    columns=4,
    thumbnail_size=(256, 256),
    spacing=10,
    background=(255, 255, 255),
):
    """Arrange all images in a folder into a naturally ordered contact sheet.

    Filenames are sorted naturally, so ``image2.png`` appears before
    ``image10.png``. Images keep their aspect ratio and are centered in cells.

    Args:
        input_dir (str): Directory containing the source images.
        output_path (str): Path where the contact sheet will be saved.
        columns (int): Number of images in each row.
        thumbnail_size (tuple[int, int]): Maximum width and height of each image.
        spacing (int): Space around and between cells, in pixels.
        background (tuple[int, int, int]): RGB background color.

    Returns:
        str: Path to the generated contact sheet.
    """
    input_dir = os.fspath(input_dir)
    output_path = os.fspath(output_path)

    if not os.path.isdir(input_dir):
        raise NotADirectoryError(f"Image directory '{input_dir}' not found.")
    if not isinstance(columns, int) or isinstance(columns, bool) or columns < 1:
        raise ValueError("columns must be a positive integer.")
    if (
        not isinstance(thumbnail_size, (tuple, list))
        or len(thumbnail_size) != 2
        or any(not isinstance(value, int) or isinstance(value, bool) or value < 1
               for value in thumbnail_size)
    ):
        raise ValueError("thumbnail_size must contain two positive integers.")
    if not isinstance(spacing, int) or isinstance(spacing, bool) or spacing < 0:
        raise ValueError("spacing must be a non-negative integer.")

    supported_extensions = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

    def natural_sort_key(filename):
        return [
            int(part) if part.isdigit() else part.casefold()
            for part in re.split(r"(\d+)", filename)
        ]

    output_absolute = os.path.abspath(output_path)
    image_paths = sorted(
        (
            os.path.join(input_dir, filename)
            for filename in os.listdir(input_dir)
            if os.path.isfile(os.path.join(input_dir, filename))
            and os.path.splitext(filename)[1].lower() in supported_extensions
            and os.path.abspath(os.path.join(input_dir, filename)) != output_absolute
        ),
        key=lambda path: natural_sort_key(os.path.basename(path)),
    )
    if not image_paths:
        raise ValueError(f"No supported images found in '{input_dir}'.")

    cell_width, cell_height = thumbnail_size
    rows = (len(image_paths) + columns - 1) // columns
    sheet_width = columns * cell_width + (columns + 1) * spacing
    sheet_height = rows * cell_height + (rows + 1) * spacing
    sheet = Image.new("RGB", (sheet_width, sheet_height), background)

    for index, image_path in enumerate(image_paths):
        try:
            with Image.open(image_path) as source:
                source.load()
                image = source.convert("RGBA")
        except (OSError, ValueError) as error:
            raise ValueError(f"Could not read image '{image_path}'.") from error

        image.thumbnail((cell_width, cell_height), Image.Resampling.LANCZOS)
        row, column = divmod(index, columns)
        x = spacing + column * (cell_width + spacing) + (cell_width - image.width) // 2
        y = spacing + row * (cell_height + spacing) + (cell_height - image.height) // 2
        sheet.paste(image, (x, y), image)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    sheet.save(output_path)
    return output_path


def images_to_numbered_contact_sheet(
    input_dir,
    output_path,
    columns=4,
    thumbnail_size=(256, 256),
    spacing=2,
    background=(255, 255, 255),
    border_color=(40, 40, 40),
    border_width=2,
    font_size=14,
):
    """Create a contact sheet with borders and numbered image thumbnails.

    Numbers start at 1 and appear in the top-left corner of each image. Source
    images are arranged in natural filename order.

    Args:
        input_dir (str): Directory containing the source images.
        output_path (str): Path where the contact sheet will be saved.
        columns (int): Number of images in each row.
        thumbnail_size (tuple[int, int]): Maximum image width and height. Each
            image keeps its full aspect ratio and is never cropped.
        spacing (int): Gap around and between image cells, in pixels.
        background (tuple[int, int, int]): RGB sheet background color.
        border_color (tuple[int, int, int]): RGB image border color.
        border_width (int): Image border thickness, in pixels.
        font_size (int): Size of the number label.

    Returns:
        str: Path to the generated contact sheet.
    """
    if not isinstance(border_width, int) or isinstance(border_width, bool) or border_width < 1:
        raise ValueError("border_width must be a positive integer.")
    if not isinstance(font_size, int) or isinstance(font_size, bool) or font_size < 1:
        raise ValueError("font_size must be a positive integer.")
    if not os.path.isdir(input_dir):
        raise NotADirectoryError(f"Image directory '{input_dir}' not found.")
    if not isinstance(columns, int) or isinstance(columns, bool) or columns < 1:
        raise ValueError("columns must be a positive integer.")
    if (
        not isinstance(thumbnail_size, (tuple, list))
        or len(thumbnail_size) != 2
        or any(not isinstance(value, int) or isinstance(value, bool) or value < 1
               for value in thumbnail_size)
    ):
        raise ValueError("thumbnail_size must contain two positive integers.")
    if not isinstance(spacing, int) or isinstance(spacing, bool) or spacing < 0:
        raise ValueError("spacing must be a non-negative integer.")

    supported_extensions = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

    def natural_sort_key(filename):
        return [
            int(part) if part.isdigit() else part.casefold()
            for part in re.split(r"(\d+)", filename)
        ]

    input_dir = os.fspath(input_dir)
    output_absolute = os.path.abspath(output_path)
    image_paths = sorted(
        (
            os.path.join(input_dir, filename)
            for filename in os.listdir(input_dir)
            if os.path.isfile(os.path.join(input_dir, filename))
            and os.path.splitext(filename)[1].lower() in supported_extensions
            and os.path.abspath(os.path.join(input_dir, filename)) != output_absolute
        ),
        key=lambda path: natural_sort_key(os.path.basename(path)),
    )
    if not image_paths:
        raise ValueError(f"No supported images found in '{input_dir}'.")

    try:
        font = ImageFont.load_default(size=font_size)
    except TypeError:
        font = ImageFont.load_default()

    prepared_images = []
    for image_path in image_paths:
        with Image.open(image_path) as source:
            source.load()
            source = ImageOps.exif_transpose(source).convert("RGBA")
            contained = ImageOps.contain(
                source,
                tuple(thumbnail_size),
                method=Image.Resampling.LANCZOS,
            )
            image = Image.new("RGB", contained.size, background)
            image.paste(contained, (0, 0), contained)
            prepared_images.append(image)

    image_rows = [
        prepared_images[start:start + columns]
        for start in range(0, len(prepared_images), columns)
    ]
    row_widths = [
        sum(image.width for image in row) + (len(row) + 1) * spacing
        for row in image_rows
    ]
    row_heights = [max(image.height for image in row) for row in image_rows]
    sheet_width = max(row_widths)
    sheet_height = sum(row_heights) + (len(image_rows) + 1) * spacing
    sheet = Image.new("RGB", (sheet_width, sheet_height), background)
    draw = ImageDraw.Draw(sheet)

    index = 0
    y = spacing
    for row, row_height in zip(image_rows, row_heights):
        x = spacing
        for image in row:
            sheet.paste(image, (x, y))

            draw.rectangle(
                (x, y, x + image.width - 1, y + image.height - 1),
                outline=border_color,
                width=border_width,
            )

            label = str(index + 1)
            label_box = draw.textbbox((0, 0), label, font=font)
            label_width = label_box[2] - label_box[0]
            label_height = label_box[3] - label_box[1]
            label_x = x + border_width + 3
            label_y = y + border_width + 2
            draw.rectangle(
                (label_x - 2, label_y - 1, label_x + label_width + 2,
                 label_y + label_height + 2),
                fill=(255, 255, 255),
            )
            draw.text((label_x, label_y), label, font=font, fill=(0, 0, 0))

            x += image.width + spacing
            index += 1
        y += row_height + spacing

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    sheet.save(output_path)
    return output_path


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
