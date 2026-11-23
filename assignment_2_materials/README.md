# Computer Vision Assignment 2

This folder keeps the supplied materials, runnable scripts, and generated work in separate places.

## Folder layout

```text
assignment_2_materials/
├── inputs/                 Original report, videos, and images
├── src/                    Python scripts, named by assignment section
├── outputs/
│   ├── part1/               Results for augmented reality (Sections 1.1-1.6)
│   └── part2/               Results for image mosaics (Part 2)
├── tmp/visual_review/       Scratch review frames and rendered PDF pages
└── README.md                This guide
```

Generated results are grouped under `outputs/part1/` by section. Scripts create their output folders when needed.

## Run order

Run these commands from this folder. Sections 1.3 onward use results from the preceding section.

```powershell
python src/section1_1_correspondences.py
python src/section1_2_homography.py
python src/section1_3_book_corners.py
python src/section1_4_crop_ar_frames.py
python src/section1_5_1_6_ar_overlay.py
python src/section2_image_mosaics.py
python src/build_assignment_report.py
```

Required Python packages: OpenCV with SIFT support, NumPy, Matplotlib, Pillow, and ReportLab. The provided environment ran the computer vision scripts with OpenCV 5, NumPy, and Matplotlib; Pillow and ReportLab are needed to rebuild the PDF report.

## Part 1 outputs

| Folder | Contents |
|---|---|
| `outputs/part1/1.1_correspondences/` | 50 SIFT matches between the book cover and first video frame |
| `outputs/part1/1.2_homography/` | Estimated homography matrix, reprojection errors, and verification figure |
| `outputs/part1/1.3_book_corners/` | Projected cover corner coordinates and labeled frame overlay |
| `outputs/part1/1.4_crop/` | Cropped source video, crop preview, sample frame, and crop settings |
| `outputs/part1/1.5_1.6_ar_overlay/` | First-frame overlay, final AR video, sample frames, and tracking report |

## Part 2 outputs

Run `python src/section2_image_mosaics.py` after the dependencies above are installed. The script applies SIFT + BFMatcher KNN ratio filtering, RANSAC homographies, and a custom inverse warp with bilinear interpolation.

- `outputs/part2/2.1_correspondences/` contains the provided boat pair match visualization and the campus example matches.
- `outputs/part2/2.2_warping/` contains warped source views.
- `outputs/part2/2.3_mosaics/` contains the required boat panorama and preview, plus the campus example panorama.
- `outputs/part2/bonus_three_image/` contains the Shanghai pair, three-image panorama, match visualizations, and homographies.
- `outputs/part2/part2_run_summary.txt` records the match counts, inliers, and estimated matrices.

## Report

Run `python src/build_assignment_report.py` to create `outputs/report/Assignment_2_Implementation_Report.pdf`. The report includes the algorithm overview, implementation details, and representative results from both parts.

The source mosaic photographs are in `inputs/`. `tmp/visual_review/` contains intermediate inspection images and is not used by the scripts.
