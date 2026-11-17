"""Sections 1.5 and 1.6: overlay a cropped movie frame on the moving book.

Run from this directory with:
    python section1_5_1_6_ar_overlay.py

For each output time, this script matches SIFT features from cv_cover.jpg to
the corresponding book.mov frame, estimates a RANSAC homography, and warps the
matching ar_source_cropped.mp4 frame onto the tracked cover quadrilateral.
The first output frame is also saved separately for Section 1.5.
"""

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "inputs"
OUTPUT_DIR = ROOT / "outputs" / "part1" / "1.5_1.6_ar_overlay"
BOOK_IMAGE = INPUTS / "cv_cover.jpg"
BOOK_VIDEO = INPUTS / "book.mov"
CROPPED_AR_VIDEO = ROOT / "outputs" / "part1" / "1.4_crop" / "ar_source_cropped.mp4"
OUTPUT_VIDEO = OUTPUT_DIR / "ar_on_book.mp4"
OUTPUT_FIRST_FRAME = OUTPUT_DIR / "section1_5_first_frame_overlay.png"
OUTPUT_CONTACT_SHEET = OUTPUT_DIR / "section1_6_ar_video_samples.png"
OUTPUT_REPORT = OUTPUT_DIR / "section1_5_1_6_tracking_report.txt"

RATIO_THRESHOLD = 0.75
RANSAC_REPROJECTION_THRESHOLD = 4.0
MINIMUM_INLIERS = 8
SAMPLE_TIMES = (0.0, 5.0, 10.0, 15.0, 20.0)


def read_reference():
    image = cv2.imread(str(BOOK_IMAGE), cv2.IMREAD_COLOR)
    if image is None:
        raise OSError(f"Could not read reference cover: {BOOK_IMAGE}")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    keypoints, descriptors = cv2.SIFT_create().detectAndCompute(gray, None)
    if descriptors is None:
        raise ValueError("SIFT could not find features on the reference cover.")
    return image, keypoints, descriptors


def frame_homography(reference_keypoints, reference_descriptors, frame, sift, matcher):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    frame_keypoints, frame_descriptors = sift.detectAndCompute(gray, None)
    if frame_descriptors is None:
        return None, 0, 0

    candidates = matcher.knnMatch(reference_descriptors, frame_descriptors, k=2)
    good = [first for pair in candidates if len(pair) == 2
            for first, second in [pair]
            if first.distance < RATIO_THRESHOLD * second.distance]
    if len(good) < MINIMUM_INLIERS:
        return None, len(good), 0

    src = np.float32([reference_keypoints[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([frame_keypoints[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, inlier_mask = cv2.findHomography(
        src, dst, cv2.RANSAC, RANSAC_REPROJECTION_THRESHOLD
    )
    inliers = int(inlier_mask.sum()) if inlier_mask is not None else 0
    if H is None or inliers < MINIMUM_INLIERS:
        return None, len(good), inliers
    return H, len(good), inliers


def project_cover_corners(H, cover_shape):
    height, width = cover_shape[:2]
    corners = np.float32(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]]
    ).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(corners, H).reshape(-1, 2)


def composite_cover(book_frame, ar_frame, corners):
    frame_h, frame_w = book_frame.shape[:2]
    ar_h, ar_w = ar_frame.shape[:2]
    source_corners = np.float32(
        [[0, 0], [ar_w - 1, 0], [ar_w - 1, ar_h - 1], [0, ar_h - 1]]
    )
    destination_corners = np.float32(corners)
    transform = cv2.getPerspectiveTransform(source_corners, destination_corners)
    warped = cv2.warpPerspective(ar_frame, transform, (frame_w, frame_h))
    mask = np.zeros((frame_h, frame_w), dtype=np.uint8)
    polygon = np.round(destination_corners).astype(np.int32)
    cv2.fillConvexPoly(mask, polygon, 255)
    result = book_frame.copy()
    result[mask > 0] = warped[mask > 0]
    return result


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cover, cover_keypoints, cover_descriptors = read_reference()
    cover_h, cover_w = cover.shape[:2]
    sift = cv2.SIFT_create()
    matcher = cv2.BFMatcher(cv2.NORM_L2)

    book_cap = cv2.VideoCapture(str(BOOK_VIDEO))
    ar_cap = cv2.VideoCapture(str(CROPPED_AR_VIDEO))
    if not book_cap.isOpened():
        raise OSError(f"Could not open book video: {BOOK_VIDEO}")
    if not ar_cap.isOpened():
        book_cap.release()
        raise OSError(f"Could not open cropped AR video: {CROPPED_AR_VIDEO}. Run section 1.4 first.")

    book_fps = book_cap.get(cv2.CAP_PROP_FPS)
    ar_fps = ar_cap.get(cv2.CAP_PROP_FPS)
    book_count = int(book_cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ar_count = int(ar_cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_w = int(book_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(book_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ar_w = int(ar_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    ar_h = int(ar_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if min(book_fps, ar_fps, book_count, ar_count, frame_w, frame_h, ar_w, ar_h) <= 0:
        book_cap.release()
        ar_cap.release()
        raise ValueError("Could not read valid video dimensions, rates, or frame counts.")

    writer = cv2.VideoWriter(
        str(OUTPUT_VIDEO), cv2.VideoWriter_fourcc(*"mp4v"), ar_fps, (frame_w, frame_h)
    )
    if not writer.isOpened():
        book_cap.release()
        ar_cap.release()
        raise OSError(f"Could not create output video: {OUTPUT_VIDEO}")

    # Nearest-time sampling keeps the AR video timing while selecting the
    # corresponding frame from the differently rated book video.
    book_index = -1
    current_book_frame = None
    previous_H = None
    output_count = 0
    failed_tracks = 0
    track_log = []
    samples = {}
    sample_indices = {
        int(round(t * ar_fps)): t for t in SAMPLE_TIMES
        if int(round(t * ar_fps)) < ar_count
    }
    first_overlay = None

    for ar_index in range(ar_count):
        ok_ar, ar_frame = ar_cap.read()
        if not ok_ar:
            break
        target_book_index = min(
            int(round(ar_index * book_fps / ar_fps)), book_count - 1
        )
        while book_index < target_book_index:
            ok_book, current_book_frame = book_cap.read()
            if not ok_book:
                break
            book_index += 1
        if current_book_frame is None:
            raise ValueError(f"Could not obtain book frame for output frame {ar_index}.")

        H, good_count, inliers = frame_homography(
            cover_keypoints, cover_descriptors, current_book_frame, sift, matcher
        )
        used_fallback = False
        if H is None:
            failed_tracks += 1
            if previous_H is None:
                # The first frame should match; fail loudly instead of making
                # an arbitrary overlay if it does not.
                raise ValueError("Could not locate the cover in the first book frame.")
            H = previous_H
            used_fallback = True
        else:
            previous_H = H

        corners = project_cover_corners(H, cover.shape)
        overlay = composite_cover(current_book_frame, ar_frame, corners)
        writer.write(overlay)
        if first_overlay is None:
            first_overlay = overlay.copy()
        if ar_index in sample_indices:
            samples[sample_indices[ar_index]] = overlay.copy()

        track_log.append(
            (ar_index, target_book_index, good_count, inliers, used_fallback,
             corners.copy())
        )
        output_count += 1

    book_cap.release()
    ar_cap.release()
    writer.release()
    if output_count == 0 or first_overlay is None:
        raise ValueError("No AR output frames were generated.")

    cv2.imwrite(str(OUTPUT_FIRST_FRAME), first_overlay)
    # A contact sheet gives a quick visual review of the moving-cover tracking.
    ordered_samples = [(t, samples[t]) for t in sorted(samples)]
    columns = 3
    rows = int(np.ceil(len(ordered_samples) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(13, 4.2 * rows), squeeze=False)
    for ax, (time_s, sample) in zip(axes.flat, ordered_samples):
        ax.imshow(cv2.cvtColor(sample, cv2.COLOR_BGR2RGB))
        ax.set_title(f"t = {time_s:.0f} s")
        ax.axis("off")
    for ax in axes.flat[len(ordered_samples):]:
        ax.axis("off")
    fig.suptitle("Section 1.6 — AR overlay through the book video", fontsize=14)
    fig.tight_layout()
    fig.savefig(OUTPUT_CONTACT_SHEET, dpi=160, bbox_inches="tight")
    plt.close(fig)

    with OUTPUT_REPORT.open("w", encoding="utf-8") as f:
        f.write("Sections 1.5 and 1.6 AR overlay summary\n")
        f.write(f"Output frames: {output_count}\n")
        f.write(f"Output rate: {ar_fps:.3f} fps\n")
        f.write(f"Output duration: {output_count / ar_fps:.3f} seconds\n")
        f.write(f"Book source: {frame_w}x{frame_h} at {book_fps:.3f} fps ({book_count} frames)\n")
        f.write(f"Cropped AR source: {ar_w}x{ar_h} at {ar_fps:.3f} fps ({ar_count} frames)\n")
        f.write(f"Frames using previous homography fallback: {failed_tracks}\n\n")
        f.write("Per-frame tracking: output_index book_index ratio_matches ransac_inliers fallback\n")
        for ar_index, target_book_index, good_count, inliers, fallback, _ in track_log:
            f.write(f"{ar_index} {target_book_index} {good_count} {inliers} {int(fallback)}\n")

    first_corners = track_log[0][-1]
    print(f"Output frames: {output_count} at {ar_fps:.3f} fps")
    print(f"Output duration: {output_count / ar_fps:.2f} seconds")
    print(f"Frames using previous-H fallback: {failed_tracks}")
    print("First frame mapped cover corners:")
    for name, (x, y) in zip(
        ("top-left", "top-right", "bottom-right", "bottom-left"), first_corners
    ):
        print(f"  {name}: ({x:.1f}, {y:.1f})")
    print(f"Saved Section 1.5 first-frame overlay: {OUTPUT_FIRST_FRAME}")
    print(f"Saved Section 1.6 AR video: {OUTPUT_VIDEO}")
    print(f"Saved tracking contact sheet: {OUTPUT_CONTACT_SHEET}")
    print(f"Saved tracking report: {OUTPUT_REPORT}")


if __name__ == "__main__":
    main()
