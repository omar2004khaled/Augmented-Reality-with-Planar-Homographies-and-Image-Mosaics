"""Section 1.1: detect and visualize book-to-video correspondences.

Run from this directory with:
    python section1_1_correspondences.py

The script uses SIFT descriptors and a brute-force 2-NN matcher, applies
Lowe's ratio test, then draws the 50 strongest surviving matches.
"""

from pathlib import Path

import cv2


ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "inputs"
OUTPUT_DIR = ROOT / "outputs" / "part1" / "1.1_correspondences"
BOOK_IMAGE = INPUTS / "cv_cover.jpg"
BOOK_VIDEO = INPUTS / "book.mov"
OUTPUT_IMAGE = OUTPUT_DIR / "section1_1_matches.png"
RATIO_THRESHOLD = 0.75
NUM_MATCHES_TO_DRAW = 50


def first_video_frame(video_path: Path):
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise OSError(f"Could not open video: {video_path}")
    ok, frame = capture.read()
    capture.release()
    if not ok or frame is None:
        raise ValueError(f"Could not read the first frame of: {video_path}")
    return frame


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    book = cv2.imread(str(BOOK_IMAGE), cv2.IMREAD_COLOR)
    if book is None:
        raise OSError(f"Could not read book image: {BOOK_IMAGE}")
    frame = first_video_frame(BOOK_VIDEO)

    sift = cv2.SIFT_create()
    keypoints_book, descriptors_book = sift.detectAndCompute(
        cv2.cvtColor(book, cv2.COLOR_BGR2GRAY), None
    )
    keypoints_frame, descriptors_frame = sift.detectAndCompute(
        cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), None
    )
    if descriptors_book is None or descriptors_frame is None:
        raise ValueError("SIFT could not find descriptors in one of the images.")

    matcher = cv2.BFMatcher(cv2.NORM_L2)
    neighbors = matcher.knnMatch(descriptors_book, descriptors_frame, k=2)
    good_matches = [
        first
        for pair in neighbors
        if len(pair) == 2
        for first, second in [pair]
        if first.distance < RATIO_THRESHOLD * second.distance
    ]
    selected = sorted(good_matches, key=lambda match: match.distance)[
        :NUM_MATCHES_TO_DRAW
    ]
    if len(selected) < NUM_MATCHES_TO_DRAW:
        raise ValueError(
            f"Only {len(selected)} matches passed the ratio test; "
            f"{NUM_MATCHES_TO_DRAW} are required. Try adjusting the ratio threshold."
        )

    visualization = cv2.drawMatches(
        book,
        keypoints_book,
        frame,
        keypoints_frame,
        selected,
        None,
        matchColor=(40, 220, 40),
        singlePointColor=(255, 80, 80),
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    if not cv2.imwrite(str(OUTPUT_IMAGE), visualization):
        raise OSError(f"Could not save visualization: {OUTPUT_IMAGE}")

    print(f"Book keypoints: {len(keypoints_book)}")
    print(f"First-frame keypoints: {len(keypoints_frame)}")
    print(f"Matches after ratio test (< {RATIO_THRESHOLD}): {len(good_matches)}")
    print(f"Displayed matches: {len(selected)}")
    print(f"Saved: {OUTPUT_IMAGE}")


if __name__ == "__main__":
    main()
