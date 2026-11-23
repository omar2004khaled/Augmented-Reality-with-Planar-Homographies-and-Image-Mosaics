from pathlib import Path
import re

import cv2
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "inputs"
OUTPUT_DIR = ROOT / "outputs" / "part1" / "1.4_crop"
AR_VIDEO = INPUTS / "ar_source.mov"
CORNER_FILE = ROOT / "outputs" / "part1" / "1.3_book_corners" / "section1_3_book_corners.txt"
OUTPUT_VIDEO = OUTPUT_DIR / "ar_source_cropped.mp4"
OUTPUT_PREVIEW = OUTPUT_DIR / "section1_4_crop_preview.png"
OUTPUT_FRAME = OUTPUT_DIR / "section1_4_first_cropped_frame.png"
OUTPUT_INFO = OUTPUT_DIR / "section1_4_crop_info.txt"


def load_corners(path: Path) -> np.ndarray:
    text = path.read_text(encoding="utf-8")
    found = re.findall(
        r"(?:top-left|top-right|bottom-right|bottom-left):\s*\(([\d.+-]+),\s*([\d.+-]+)\)",
        text,
    )
    if len(found) != 4:
        raise ValueError(f"Expected four mapped corners in {path}. Run section 1.3 first.")
    return np.asarray(found, dtype=np.float64)


def cover_aspect_ratio(corners: np.ndarray) -> float:
    # Corners ordered top-left, top-right, bottom-right, bottom-left.
    top = np.linalg.norm(corners[1] - corners[0])
    bottom = np.linalg.norm(corners[2] - corners[3])
    left = np.linalg.norm(corners[3] - corners[0])
    right = np.linalg.norm(corners[2] - corners[1])
    return ((top + bottom) / 2.0) / ((left + right) / 2.0)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    corners = load_corners(CORNER_FILE)
    aspect = cover_aspect_ratio(corners)

    capture = cv2.VideoCapture(str(AR_VIDEO))
    if not capture.isOpened():
        raise OSError(f"Could not open AR source video: {AR_VIDEO}")
    fps = capture.get(cv2.CAP_PROP_FPS)
    source_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    source_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if fps <= 0 or source_width <= 0 or source_height <= 0:
        capture.release()
        raise ValueError("Could not read valid AR source video dimensions or frame rate.")

    # Keep full frame height and crop equal margins from the left and right.
    crop_width = min(source_width, int(round(source_height * aspect)))
    crop_width -= crop_width % 2  # codecs commonly require even dimensions
    x0 = (source_width - crop_width) // 2
    x1 = x0 + crop_width
    output_size = (crop_width, source_height)
    writer = cv2.VideoWriter(
        str(OUTPUT_VIDEO), cv2.VideoWriter_fourcc(*"mp4v"), fps, output_size
    )
    if not writer.isOpened():
        capture.release()
        raise OSError(f"Could not create cropped video: {OUTPUT_VIDEO}")

    first_frame = None
    frame_count = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if frame.shape[1] != source_width or frame.shape[0] != source_height:
            raise ValueError("Video frame dimensions changed during decoding.")
        crop = frame[:, x0:x1]
        if first_frame is None:
            first_frame = (frame.copy(), crop.copy())
        writer.write(crop)
        frame_count += 1

    capture.release()
    writer.release()
    if frame_count == 0 or first_frame is None:
        raise ValueError("No frames were read from the AR source video.")

    original, cropped = first_frame
    cv2.imwrite(str(OUTPUT_FRAME), cropped)
    original_rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
    cropped_rgb = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    axes[0].imshow(original_rgb)
    axes[0].axvspan(0, x0, color="gold", alpha=0.38, label="Removed sides")
    axes[0].axvspan(x1, source_width, color="gold", alpha=0.38)
    axes[0].axvline(x0, color="yellow", linewidth=2)
    axes[0].axvline(x1 - 1, color="yellow", linewidth=2)
    axes[0].set_title(f"Original frame ({source_width} × {source_height})")
    axes[0].legend(loc="lower right")
    axes[0].axis("off")
    axes[1].imshow(cropped_rgb)
    axes[1].set_title(f"Centered crop ({crop_width} × {source_height})")
    axes[1].axis("off")
    fig.suptitle(f"Section 1.4 — Center crop to cover ratio {aspect:.3f}")
    fig.savefig(OUTPUT_PREVIEW, dpi=180, bbox_inches="tight")
    plt.close(fig)

    with OUTPUT_INFO.open("w", encoding="utf-8") as f:
        f.write("Section 1.4 center-crop settings\n")
        f.write(f"Estimated cover aspect ratio: {aspect:.6f}\n")
        f.write(f"Source video size: {source_width}x{source_height}\n")
        f.write(f"Crop rectangle: x=[{x0}, {x1}), y=[0, {source_height})\n")
        f.write(f"Cropped frame size: {crop_width}x{source_height}\n")
        f.write(f"Frame rate: {fps:.6f} fps\n")
        f.write(f"Frames written: {frame_count}\n")
        f.write(f"Duration: {frame_count / fps:.3f} seconds\n")

    print(f"Estimated cover aspect ratio: {aspect:.4f}")
    print(f"Center crop x=[{x0}:{x1}], y=[0:{source_height}]")
    print(f"Cropped frames: {crop_width}x{source_height} at {fps:.3f} fps")
    print(f"Frames written: {frame_count} ({frame_count / fps:.2f} seconds)")
    print(f"Saved cropped video: {OUTPUT_VIDEO}")
    print(f"Saved crop preview: {OUTPUT_PREVIEW}")
    print(f"Saved first cropped frame: {OUTPUT_FRAME}")
    print(f"Saved crop settings: {OUTPUT_INFO}")


if __name__ == "__main__":
    main()
