from pathlib import Path
import re

import cv2
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "inputs"
OUTPUT_DIR = ROOT / "outputs" / "part1" / "1.3_book_corners"
BOOK_IMAGE = INPUTS / "cv_cover.jpg"
BOOK_VIDEO = INPUTS / "book.mov"
HOMOGRAPHY_FILE = ROOT / "outputs" / "part1" / "1.2_homography" / "section1_2_homography.txt"
OUTPUT_IMAGE = OUTPUT_DIR / "section1_3_book_corners.png"
OUTPUT_POINTS = OUTPUT_DIR / "section1_3_book_corners.txt"


def load_homography(path: Path) -> np.ndarray:
    text = path.read_text(encoding="utf-8")
    match = re.search(r"H\s*=\s*\n(\[\[.*?\]\])", text, flags=re.DOTALL)
    if match is None:
        raise ValueError(f"Could not parse H from {path}. Run section 1.2 first.")
    values = np.fromstring(match.group(1).replace("[", " ").replace("]", " "), sep=" ")
    if values.size != 9:
        raise ValueError(f"Expected 9 homography values in {path}, found {values.size}.")
    return values.reshape(3, 3)


def read_first_frame(path: Path) -> np.ndarray:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise OSError(f"Could not open video: {path}")
    ok, frame = capture.read()
    capture.release()
    if not ok or frame is None:
        raise ValueError(f"Could not read the first frame of: {path}")
    return frame


def map_points(H: np.ndarray, points: np.ndarray) -> np.ndarray:
    homogeneous = np.column_stack((points, np.ones(len(points))))
    mapped = (H @ homogeneous.T).T
    if np.any(np.isclose(mapped[:, 2], 0.0)):
        raise ValueError("A corner mapped to an invalid homogeneous scale of zero.")
    return mapped[:, :2] / mapped[:, 2:3]


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    book = cv2.imread(str(BOOK_IMAGE), cv2.IMREAD_COLOR)
    if book is None:
        raise OSError(f"Could not read book image: {BOOK_IMAGE}")
    frame = read_first_frame(BOOK_VIDEO)
    H = load_homography(HOMOGRAPHY_FILE)

    height, width = book.shape[:2]
    # Clockwise order: top-left, top-right, bottom-right, bottom-left.
    cover_corners = np.float64(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]]
    )
    frame_corners = map_points(H, cover_corners)

    with OUTPUT_POINTS.open("w", encoding="utf-8") as f:
        f.write("Book-cover corners mapped into the first frame of book.mov\n")
        f.write("Order: top-left, top-right, bottom-right, bottom-left\n")
        f.write("Coordinates are (x, y) pixels in the 640x480 video frame.\n\n")
        for name, (x, y) in zip(
            ("top-left", "top-right", "bottom-right", "bottom-left"), frame_corners
        ):
            f.write(f"{name}: ({x:.2f}, {y:.2f})\n")

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    closed_polygon = np.vstack((frame_corners, frame_corners[0]))
    fig, ax = plt.subplots(figsize=(10, 7), constrained_layout=True)
    ax.imshow(frame_rgb)
    ax.plot(closed_polygon[:, 0], closed_polygon[:, 1], color="yellow", linewidth=2.5)
    for index, (x, y) in enumerate(frame_corners, start=1):
        ax.scatter(x, y, s=65, c="red", edgecolors="white", linewidths=0.8, zorder=3)
        ax.annotate(
            f"{index} ({x:.1f}, {y:.1f})",
            (x, y),
            xytext=(7, -15),
            textcoords="offset points",
            color="white",
            fontsize=9,
            bbox={"facecolor": "black", "alpha": 0.65, "pad": 2},
        )
    ax.set_title("Section 1.3 — Book corners projected into video frame")
    ax.axis("off")
    fig.savefig(OUTPUT_IMAGE, dpi=180, bbox_inches="tight")
    plt.close(fig)

    print("Mapped book corners (x, y) in first video frame:")
    for name, point in zip(
        ("top-left", "top-right", "bottom-right", "bottom-left"), frame_corners
    ):
        print(f"  {name}: ({point[0]:.2f}, {point[1]:.2f})")
    print(f"Saved corner overlay: {OUTPUT_IMAGE}")
    print(f"Saved coordinates: {OUTPUT_POINTS}")


if __name__ == "__main__":
    main()
