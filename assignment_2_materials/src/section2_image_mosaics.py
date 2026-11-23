from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "inputs"
OUTPUT = ROOT / "outputs" / "part2"
MATCHES = OUTPUT / "2.1_correspondences"
WARPS = OUTPUT / "2.2_warping"
MOSAICS = OUTPUT / "2.3_mosaics"
BONUS = OUTPUT / "bonus_three_image"

RATIO = 0.75
RANSAC_THRESHOLD = 4.0


def read_image(name: str) -> np.ndarray:
    path = INPUTS / name
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise OSError(f"Cannot read input image: {path}")
    return image


def sift_features(image):
    """Detect SIFT keypoints and 128-element descriptors in an image."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    """keypoints: a list of 1500 objects. keypoints[0].pt = (213.4, 87.9) is the (x, y) location"""
    """descriptors: array of shape (1500, 128), one row per keypoint"""
    return cv2.SIFT_create().detectAndCompute(gray, None)


def match_homography(source, destination):
    """Return H mapping source pixels to destination pixels, plus diagnostics."""
    kp_s, desc_s = sift_features(source)
    kp_d, desc_d = sift_features(destination)
    if desc_s is None or desc_d is None:
        raise ValueError("No SIFT descriptors found in one of the images.")
    """"for every source descriptor, compare against all destination descriptors using Euclidean (L2) distance and keep the 2 nearest """
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(desc_s, desc_d, k=2)
    good = [m for pair in pairs if len(pair) == 2
            for m, n in [pair] if m.distance < RATIO * n.distance]
    if len(good) < 4:
        raise ValueError(f"Only {len(good)} ratio-test matches found; at least 4 are needed.")
    p_s = np.float32([kp_s[m.queryIdx].pt for m in good])
    p_d = np.float32([kp_d[m.trainIdx].pt for m in good])
    H, inlier_mask = cv2.findHomography(
        p_s, p_d, cv2.RANSAC, RANSAC_THRESHOLD, maxIters=5000, confidence=0.995
    )
    if H is None or inlier_mask is None:
        raise ValueError("RANSAC could not estimate a homography.")
    inliers = inlier_mask.ravel().astype(bool)
    if inliers.sum() < 4:
        raise ValueError("Fewer than four RANSAC inliers found.")
    return H, kp_s, kp_d, good, inliers


def save_matches(source, destination, kp_s, kp_d, matches, inliers, path):
    kept = [m for m, flag in zip(matches, inliers) if flag]
    kept = sorted(kept, key=lambda m: m.distance)[:60]  # only RANSAC inliers 60 best (smallest distance)
    vis = cv2.drawMatches(
        source, kp_s, destination, kp_d, kept, None,
        matchColor=(40, 220, 40),
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    cv2.imwrite(str(path), vis)


def project_corners(H, image):
    h, w = image.shape[:2]
    corners = np.float64([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    points = (H @ np.column_stack((corners, np.ones(4))).T).T
    return points[:, :2] / points[:, 2:3]


def inverse_bilinear_warp(image, source_to_output, output_shape):
    """Inverse-map every output pixel and sample the source bilinearly."""
    out_h, out_w = output_shape
    src_h, src_w = image.shape[:2]
    inverse = np.linalg.inv(source_to_output)
    xx, yy = np.meshgrid(np.arange(out_w, dtype=np.float64),
                         np.arange(out_h, dtype=np.float64))
    den = inverse[2, 0] * xx + inverse[2, 1] * yy + inverse[2, 2] # third homogeneous coordinate w'
    safe = np.abs(den) > 1e-12
    sx = np.zeros_like(xx)
    sy = np.zeros_like(yy)
    sx[safe] = (inverse[0, 0] * xx[safe] + inverse[0, 1] * yy[safe]
                + inverse[0, 2]) / den[safe]
    sy[safe] = (inverse[1, 0] * xx[safe] + inverse[1, 1] * yy[safe]
                + inverse[1, 2]) / den[safe]
    valid = (safe & (sx >= 0) & (sy >= 0) & (sx <= src_w - 1) & (sy <= src_h - 1))

    x0 = np.floor(np.clip(sx, 0, src_w - 1)).astype(np.int32) # floor to get the top-left pixel index
    y0 = np.floor(np.clip(sy, 0, src_h - 1)).astype(np.int32)
    x1, y1 = np.minimum(x0 + 1, src_w - 1), np.minimum(y0 + 1, src_h - 1) # ceil to get the bottom-right pixel index
    dx, dy = (sx - x0).astype(np.float32), (sy - y0).astype(np.float32)
    src = image.astype(np.float32)
    if image.ndim == 3:
        dx, dy = dx[..., None], dy[..., None]
    top = src[y0, x0] * (1 - dx) + src[y0, x1] * dx
    bottom = src[y1, x0] * (1 - dx) + src[y1, x1] * dx
    warped = top * (1 - dy) + bottom * dy
    warped[~valid] = 0 # blacks out everything outside the source.
    return warped, valid


def stitch(base, moving, H_moving_to_base, base_mask=None):
    """Put the moving image in base coordinates, preserving black no-data pixels."""
    bh, bw = base.shape[:2]
    mh, mw = moving.shape[:2]
    if base_mask is None:
        base_mask = np.ones((bh, bw), dtype=bool)
    if not np.any(base_mask):
        raise ValueError("Base panorama has no valid pixels.")

    base_corners = np.float64([[0, 0], [bw - 1, 0], [bw - 1, bh - 1], [0, bh - 1]])
    moving_corners = project_corners(H_moving_to_base, moving)
    all_corners = np.vstack((base_corners, moving_corners))
    min_x, min_y = np.floor(all_corners.min(axis=0)).astype(int)
    max_x, max_y = np.ceil(all_corners.max(axis=0)).astype(int)
    out_w, out_h = max_x - min_x + 1, max_y - min_y + 1
    translation = np.array([[1, 0, -min_x], [0, 1, -min_y], [0, 0, 1]], dtype=float)

    out_shape = (out_h, out_w) if base.ndim == 2 else (out_h, out_w, base.shape[2]) # rows, cols, channels
    canvas = np.zeros(out_shape, dtype=np.float32) # empty black canvas
    base_valid = np.zeros((out_h, out_w), dtype=bool)
    ox, oy = -min_x, -min_y  # Paste the base at its shifted position
    canvas[oy:oy + bh, ox:ox + bw] = base.astype(np.float32) # rows 5..84, cols 0..99
    base_valid[oy:oy + bh, ox:ox + bw] = base_mask

    warped, moving_valid = inverse_bilinear_warp(
        moving, translation @ H_moving_to_base, (out_h, out_w)
    )
    # Copy moving pixels only where the base has no data, so the base wins in the overlap
    moving_only = moving_valid & ~base_valid
    canvas[moving_only] = warped[moving_only]
    valid = base_valid | moving_valid
    return np.clip(canvas, 0, 255).astype(np.uint8), valid, warped


def save_preview(named_images, path, title):
    fig, axes = plt.subplots(1, len(named_images), figsize=(7 * len(named_images), 5), squeeze=False)
    for ax, (label, image) in zip(axes[0], named_images):
        ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        ax.set_title(label)
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def process_pair(base, moving, name, match_path, warped_path, mosaic_path, matrix_path):
    H, kp_m, kp_b, matches, inliers = match_homography(moving, base)
    save_matches(moving, base, kp_m, kp_b, matches, inliers, match_path)
    mosaic, mask, warped = stitch(base, moving, H)
    cv2.imwrite(str(warped_path), np.clip(warped, 0, 255).astype(np.uint8))
    cv2.imwrite(str(mosaic_path), mosaic)
    matrix_path.write_text(
        f"Homography mapping moving image to base image: {name}\n"
        + np.array2string(H, precision=9) + "\n", encoding="utf-8"
    )
    return mosaic, mask, H, len(matches), int(inliers.sum())


def main():
    for directory in (MATCHES, WARPS, MOSAICS, BONUS):
        directory.mkdir(parents=True, exist_ok=True)

    # map boat_2 into boat_1 coordinates.
    boat1 = read_image("boat_1.jpg")
    boat2 = read_image("boat_2.jpg")
    boat, _, H_boat, n_boat, i_boat = process_pair(
        boat1, boat2, "boat_2 -> boat_1",
        MATCHES / "boat_pair_matches.png",
        WARPS / "boat_2_warped_to_1.png",
        MOSAICS / "boat_panorama.png",
        MOSAICS / "boat_2_to_1_homography.txt",
    )
    save_preview([("Boat 1", boat1), ("Boat 2", boat2), ("Panorama", boat)],
                 MOSAICS / "boat_panorama_preview.png", "Provided boat image panorama")

    #  map pano_image2 into pano_image1 coordinates.
    campus1 = read_image("pano_image1.jpg")
    campus2 = read_image("pano_image2.jpg")
    campus, _, H_campus, n_campus, i_campus = process_pair(
        campus1, campus2, "pano_image2 -> pano_image1",
        MATCHES / "campus_pair_matches.png",
        WARPS / "campus_image2_warped.png",
        MOSAICS / "campus_panorama.png",
        MOSAICS / "campus_image2_to_image1_homography.txt",
    )
    save_preview([("Input 1", campus1), ("Input 2", campus2), ("Panorama", campus)],
                 MOSAICS / "campus_panorama_preview.png", "Provided campus image mosaic")

    # Bonus sequence: stitch 21+22, then estimate image 23 against that mosaic.
    image21 = read_image("shanghai-21.png")
    image22 = read_image("shanghai-22.png")
    image23 = read_image("shanghai-23.png")
    pair, pair_mask, H_22, n_22, i_22 = process_pair(
        image21, image22, "shanghai-22 -> shanghai-21",
        BONUS / "shanghai_21_22_matches.png",
        WARPS / "shanghai_22_warped_to_21.png",
        BONUS / "shanghai_21_22_mosaic.png",
        BONUS / "shanghai_22_to_21_homography.txt",
    )
    H_23, kp23, kppair, matches23, inliers23 = match_homography(image23, pair)
    save_matches(image23, pair, kp23, kppair, matches23, inliers23,
                 BONUS / "shanghai_23_to_pair_mosaic_matches.png")
    final, _, warped23 = stitch(pair, image23, H_23, base_mask=pair_mask)
    cv2.imwrite(str(WARPS / "shanghai_23_warped_to_pair.png"),
                np.clip(warped23, 0, 255).astype(np.uint8))
    cv2.imwrite(str(BONUS / "shanghai_three_image_panorama.png"), final)
    (BONUS / "shanghai_23_to_pair_homography.txt").write_text(
        "Homography mapping shanghai-23 to stitched shanghai-21+22 mosaic\n"
        + np.array2string(H_23, precision=9) + "\n", encoding="utf-8"
    )
    save_preview([("Image 21", image21), ("Image 22", image22),
                  ("Image 23", image23), ("Three-image panorama", final)],
                 BONUS / "shanghai_panorama_preview.png", "Bonus: Shanghai three-image mosaic")

    summary = (
        "Part 2 image mosaic summary\n"
        "============================\n"
        "Features: SIFT; BFMatcher L2; KNN k=2; ratio threshold 0.75.\n"
        "Homography: RANSAC with 4-pixel reprojection threshold.\n"
        "Warp: inverse mapping with bilinear interpolation.\n"
        "Composite: base view kept in overlaps; moving view fills uncovered areas.\n\n"
        f"Boat pair: {n_boat} ratio matches, {i_boat} RANSAC inliers.\n"
        f"Campus example: {n_campus} ratio matches, {i_campus} RANSAC inliers.\n"
        f"Shanghai 21+22: {n_22} ratio matches, {i_22} RANSAC inliers.\n"
        f"Shanghai pair mosaic+23: {len(matches23)} ratio matches, {int(inliers23.sum())} RANSAC inliers.\n\n"
        f"Boat H (boat_2 -> boat_1):\n{np.array2string(H_boat, precision=8)}\n\n"
        f"Campus H (image2 -> image1):\n{np.array2string(H_campus, precision=8)}\n\n"
        f"Shanghai H (22 -> 21):\n{np.array2string(H_22, precision=8)}\n\n"
        f"Shanghai H (23 -> stitched pair):\n{np.array2string(H_23, precision=8)}\n"
    )
    (OUTPUT / "part2_run_summary.txt").write_text(summary, encoding="utf-8")
    print("Part 2 mosaics created.")
    print(f"Boat pair: {n_boat} matches, {i_boat} inliers")
    print(f"Campus example: {n_campus} matches, {i_campus} inliers")
    print(f"Shanghai 21+22: {n_22} matches, {i_22} inliers")
    print(f"Shanghai pair+23: {len(matches23)} matches, {int(inliers23.sum())} inliers")
    print(f"Boat panorama: {MOSAICS / 'boat_panorama.png'}")
    print(f"Bonus panorama: {BONUS / 'shanghai_three_image_panorama.png'}")


if __name__ == "__main__":
    main()
