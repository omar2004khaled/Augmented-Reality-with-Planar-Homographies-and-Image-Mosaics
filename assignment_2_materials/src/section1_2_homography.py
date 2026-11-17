"""Section 1.2: estimate and verify a planar homography.

Run from this directory with:
    python section1_2_homography.py

The homography is estimated from the 50 strongest SIFT correspondences that
pass the ratio test. It solves the assignment's 2n-by-8 linear least-squares
system with H[2, 2] fixed to 1.
"""

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "inputs"
OUTPUT_DIR = ROOT / "outputs" / "part1" / "1.2_homography"
BOOK_IMAGE = INPUTS / "cv_cover.jpg"
BOOK_VIDEO = INPUTS / "book.mov"
OUTPUT_IMAGE = OUTPUT_DIR / "section1_2_homography_verification.png"
OUTPUT_MATRIX = OUTPUT_DIR / "section1_2_homography.txt"
RATIO_THRESHOLD = 0.75
NUM_MATCHES = 50


def first_video_frame(video_path: Path) -> np.ndarray:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise OSError(f"Could not open video: {video_path}")
    ok, frame = capture.read()
    capture.release()
    if not ok or frame is None:
        raise ValueError(f"Could not read the first frame of: {video_path}")
    return frame


def estimate_homography(src_points: np.ndarray, dst_points: np.ndarray) -> np.ndarray:
    """Estimate H such that dst ~ H @ src using linear least squares.

    Points are Nx2 arrays in pixel coordinates. At least four pairs are
    required, and the returned matrix is normalized so H[2, 2] == 1.
    """
    src = np.asarray(src_points, dtype=np.float64)
    dst = np.asarray(dst_points, dtype=np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2:
        raise ValueError("src_points and dst_points must both have shape (N, 2).")
    if len(src) < 4:
        raise ValueError("At least four point correspondences are required.")

    # For each (x, y) -> (u, v), solve:
    # u = h11*x + h12*y + h13 - h31*u*x - h32*u*y
    # v = h21*x + h22*y + h23 - h31*v*x - h32*v*y
    x, y = src[:, 0], src[:, 1]
    u, v = dst[:, 0], dst[:, 1]
    A = np.zeros((2 * len(src), 8), dtype=np.float64)
    b = np.empty(2 * len(src), dtype=np.float64)
    A[0::2] = np.column_stack((x, y, np.ones_like(x), np.zeros_like(x),
                               np.zeros_like(x), np.zeros_like(x), -u * x, -u * y))
    A[1::2] = np.column_stack((np.zeros_like(x), np.zeros_like(x), np.zeros_like(x),
                               x, y, np.ones_like(x), -v * x, -v * y))
    b[0::2] = u
    b[1::2] = v

    if np.linalg.matrix_rank(A) < 8:
        raise ValueError("Correspondences do not constrain a unique homography.")
    params, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    H = np.append(params, 1.0).reshape(3, 3)
    return H


def project_points(H: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Map Nx2 image points with H, dividing by the homogeneous scale."""
    points = np.asarray(points, dtype=np.float64)
    homogeneous = np.column_stack((points, np.ones(len(points))))
    mapped = (H @ homogeneous.T).T
    if np.any(np.isclose(mapped[:, 2], 0.0)):
        raise ValueError("A point mapped to an invalid homogeneous scale of zero.")
    return mapped[:, :2] / mapped[:, 2:3]


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    book = cv2.imread(str(BOOK_IMAGE), cv2.IMREAD_COLOR)
    if book is None:
        raise OSError(f"Could not read book image: {BOOK_IMAGE}")
    frame = first_video_frame(BOOK_VIDEO)

    sift = cv2.SIFT_create()
    kp_book, desc_book = sift.detectAndCompute(cv2.cvtColor(book, cv2.COLOR_BGR2GRAY), None)
    kp_frame, desc_frame = sift.detectAndCompute(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), None)
    if desc_book is None or desc_frame is None:
        raise ValueError("SIFT could not find descriptors in one of the images.")

    matcher = cv2.BFMatcher(cv2.NORM_L2)
    pairs = matcher.knnMatch(desc_book, desc_frame, k=2)
    good = [m for pair in pairs if len(pair) == 2
            for m, n in [pair] if m.distance < RATIO_THRESHOLD * n.distance]
    selected = sorted(good, key=lambda m: m.distance)[:NUM_MATCHES]
    if len(selected) < 4:
        raise ValueError(f"Only {len(selected)} usable matches found; at least four are needed.")

    src = np.float64([kp_book[m.queryIdx].pt for m in selected])
    dst = np.float64([kp_frame[m.trainIdx].pt for m in selected])
    H = estimate_homography(src, dst)
    predicted = project_points(H, src)
    errors = np.linalg.norm(predicted - dst, axis=1)

    h, w = book.shape[:2]
    corners = np.float64([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    projected_corners = project_points(H, corners)

    with OUTPUT_MATRIX.open("w", encoding="utf-8") as f:
        f.write("Homography mapping cv_cover.jpg to first frame of book.mov\n")
        f.write("H =\n")
        f.write(np.array2string(H, precision=8, suppress_small=False))
        f.write(f"\n\nCorrespondences used: {len(selected)}\n")
        f.write(f"Mean reprojection error: {errors.mean():.3f} pixels\n")
        f.write(f"Median reprojection error: {np.median(errors):.3f} pixels\n")

    # Show source sample points and their projected locations over the target
    # video frame. The projected quadrilateral marks the estimated cover area.
    book_rgb = cv2.cvtColor(book, cv2.COLOR_BGR2RGB)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), constrained_layout=True)
    axes[0].imshow(book_rgb)
    axes[0].scatter(src[:, 0], src[:, 1], s=12, c="cyan", edgecolors="black", linewidths=0.25)
    axes[0].plot(*np.vstack((corners, corners[0])).T, color="yellow", linewidth=2)
    axes[0].set_title("Source: cover points")
    axes[0].axis("off")

    axes[1].imshow(frame_rgb)
    axes[1].scatter(dst[:, 0], dst[:, 1], s=17, c="red", marker="x", label="Matched points")
    axes[1].scatter(predicted[:, 0], predicted[:, 1], s=12, marker="o",
                    facecolors="none", edgecolors="lime", label="H-mapped points")
    axes[1].plot(*np.vstack((projected_corners, projected_corners[0])).T,
                 color="yellow", linewidth=2, label="Mapped cover boundary")
    axes[1].set_title("Destination: first video frame")
    axes[1].axis("off")
    axes[1].legend(loc="lower right", fontsize=8, framealpha=0.9)
    fig.suptitle("Section 1.2 — Homography verification", fontsize=14)
    fig.savefig(OUTPUT_IMAGE, dpi=180, bbox_inches="tight")
    plt.close(fig)

    print("Homography H (cover -> first video frame):")
    print(H)
    print(f"Correspondences used: {len(selected)}")
    print(f"Mean reprojection error: {errors.mean():.3f} px")
    print(f"Median reprojection error: {np.median(errors):.3f} px")
    print(f"Saved verification figure: {OUTPUT_IMAGE}")
    print(f"Saved matrix and error summary: {OUTPUT_MATRIX}")


if __name__ == "__main__":
    main()
