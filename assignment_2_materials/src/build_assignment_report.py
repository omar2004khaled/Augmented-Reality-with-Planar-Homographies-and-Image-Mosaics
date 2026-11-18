"""Build the Computer Vision Assignment 2 implementation report PDF."""

from pathlib import Path

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    Image,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "report" / "Assignment_2_Implementation_Report.pdf"
ASSET_DIR = ROOT / "tmp" / "report_assets"


def make_styles():
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "ReportTitle", parent=base["Title"], fontName="Helvetica-Bold",
            fontSize=27, leading=31, textColor=colors.HexColor("#15324B"),
            alignment=TA_CENTER, spaceAfter=10,
        ),
        "subtitle": ParagraphStyle(
            "Subtitle", parent=base["Normal"], fontName="Helvetica",
            fontSize=12, leading=17, textColor=colors.HexColor("#486174"),
            alignment=TA_CENTER, spaceAfter=18,
        ),
        "h1": ParagraphStyle(
            "HeadingOne", parent=base["Heading1"], fontName="Helvetica-Bold",
            fontSize=19, leading=23, textColor=colors.HexColor("#15324B"),
            spaceBefore=2, spaceAfter=9,
        ),
        "h2": ParagraphStyle(
            "HeadingTwo", parent=base["Heading2"], fontName="Helvetica-Bold",
            fontSize=12.5, leading=15, textColor=colors.HexColor("#176B78"),
            spaceBefore=6, spaceAfter=5,
        ),
        "body": ParagraphStyle(
            "BodyTextCustom", parent=base["BodyText"], fontName="Helvetica",
            fontSize=9.3, leading=13.2, textColor=colors.HexColor("#263746"),
            alignment=TA_LEFT, spaceAfter=7,
        ),
        "small": ParagraphStyle(
            "SmallText", parent=base["BodyText"], fontName="Helvetica",
            fontSize=8, leading=10, textColor=colors.HexColor("#526474"),
            spaceAfter=4,
        ),
        "caption": ParagraphStyle(
            "Caption", parent=base["BodyText"], fontName="Helvetica-Oblique",
            fontSize=8, leading=10, textColor=colors.HexColor("#526474"),
            alignment=TA_CENTER, spaceBefore=3, spaceAfter=7,
        ),
        "code": ParagraphStyle(
            "Code", parent=base["BodyText"], fontName="Courier",
            fontSize=8.1, leading=10.5, backColor=colors.HexColor("#F1F5F7"),
            borderColor=colors.HexColor("#D7E0E5"), borderWidth=0.5,
            borderPadding=7, spaceBefore=4, spaceAfter=7,
        ),
    }


def add_image(path: str, max_width: float, max_height: float) -> Image:
    full = ROOT / path
    if not full.exists():
        raise FileNotFoundError(full)
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    with PILImage.open(full) as im:
        width, height = im.size
    scale = min(max_width / width, max_height / height)
    draw_width, draw_height = width * scale, height * scale
    pixel_scale = min(1.0, (draw_width / 72 * 150) / width,
                      (draw_height / 72 * 150) / height)
    asset_name = path.replace("/", "_").replace("\\", "_") + ".jpg"
    asset_path = ASSET_DIR / asset_name
    with PILImage.open(full) as im:
        im = im.convert("RGB")
        if pixel_scale < 1.0:
            im = im.resize((max(1, int(width * pixel_scale)),
                            max(1, int(height * pixel_scale))), PILImage.Resampling.LANCZOS)
        im.save(asset_path, "JPEG", quality=91, optimize=True)
    return Image(str(asset_path), width=draw_width, height=draw_height)


def P(text: str, style):
    return Paragraph(text, style)


def header_footer(canvas, doc):
    canvas.saveState()
    width, height = A4
    if doc.page > 1:
        canvas.setStrokeColor(colors.HexColor("#D7E0E5"))
        canvas.setLineWidth(0.6)
        canvas.line(doc.leftMargin, height - 0.43 * inch, width - doc.rightMargin,
                    height - 0.43 * inch)
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#617485"))
        canvas.drawString(doc.leftMargin, height - 0.32 * inch,
                          "Computer Vision | Assignment 2")
        canvas.drawRightString(width - doc.rightMargin, 0.35 * inch,
                               f"Page {doc.page}")
    canvas.restoreState()


def build():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    styles = make_styles()
    width, height = A4
    doc = BaseDocTemplate(
        str(OUT), pagesize=A4, leftMargin=0.68 * inch, rightMargin=0.68 * inch,
        topMargin=0.63 * inch, bottomMargin=0.62 * inch,
        title="Computer Vision Assignment 2 Implementation Report",
        author="Computer Vision Assignment 2",
    )
    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height,
                  leftPadding=0, rightPadding=0, topPadding=0.10 * inch,
                  bottomPadding=0)
    doc.addPageTemplates([PageTemplate(id="report", frames=[frame], onPage=header_footer)])
    story = []

    # Cover page
    story += [Spacer(1, 0.58 * inch),
              P("ALEXANDRIA UNIVERSITY &nbsp;|&nbsp; FACULTY OF ENGINEERING", styles["small"]),
              Spacer(1, 0.22 * inch),
              P("Computer Vision<br/>Assignment 2", styles["title"]),
              P("Implementation Report: Planar Homographies, Augmented Reality, and Image Mosaics",
                styles["subtitle"]),
              P("This report documents the implementation of the assignment workflow: SIFT feature matching, homography estimation, book-cover tracking, video cropping and overlay, and image mosaic construction. It summarizes the supplied examples, generated outputs, and the main implementation choices.", styles["body"]),
              Spacer(1, 0.12 * inch),
              add_image("outputs/part1/1.5_1.6_ar_overlay/section1_5_first_frame_overlay.png",
                        6.6 * inch, 4.9 * inch),
              P("Figure 1. First AR composite: the cropped movie frame replaces the cover in the first book-video frame.", styles["caption"]),
              Spacer(1, 0.04 * inch),
              P("Completed sections: 1.1-1.6, 2.1-2.3, and the three-image stitching bonus.", styles["small"]),
              PageBreak()]

    # Correspondences and homography
    story += [P("1. Feature Correspondences and Homography", styles["h1"]),
              P("The book-cover image and the first frame of <i>book.mov</i> are converted to grayscale for feature extraction. SIFT keypoints and 128-dimensional descriptors are computed in both views. A brute-force L2 matcher returns the two nearest candidates for each descriptor; a match is retained when its best distance is below 0.75 times the second-best distance. The 50 retained matches with the smallest descriptor distances are visualized and used for the initial homography estimate.", styles["body"]),
              add_image("outputs/part1/1.1_correspondences/section1_1_matches.png",
                        6.6 * inch, 2.75 * inch),
              P("Figure 2. Fifty ratio-tested SIFT correspondences between the reference cover and the first video frame.", styles["caption"]),
              P("Homography estimation", styles["h2"]),
              P("For each correspondence (x, y) maps to (u, v), the implementation forms two rows of a linear system. The unknown vector contains the eight free entries of H, with H(3,3) fixed to 1. The least-squares solution is computed with NumPy. Applying H to homogeneous points and dividing by the third coordinate returns image coordinates in the second view.", styles["body"]),
              P("H = [[h11, h12, h13], [h21, h22, h23], [h31, h32, 1]]", styles["code"]),
              P("The estimate from 50 matches has a 0.268 pixel mean reprojection error and a 0.245 pixel median on those same matched points. The figure compares observed matched locations with homography-projected locations and shows the mapped cover boundary.", styles["body"]),
              add_image("outputs/part1/1.2_homography/section1_2_homography_verification.png",
                        6.6 * inch, 3.25 * inch),
              P("Figure 3. Homography verification and projected cover quadrilateral.", styles["caption"]),
              PageBreak()]

    # Corners and cropping
    story += [P("2. Projecting Corners and Cropping Movie Frames", styles["h1"]),
              P("The four corners of the reference cover are mapped with the estimated homography. The resulting quadrilateral gives the cover position and perspective in the first book frame. These first-frame coordinates are then used to estimate the target cover aspect ratio for the crop step.", styles["body"]),
              P("Projected first-frame corners (x, y pixels)", styles["h2"]),
              P("Top-left (119.53, 77.45) &nbsp; | &nbsp; Top-right (402.20, 61.64)<br/>Bottom-right (417.52, 429.11) &nbsp; | &nbsp; Bottom-left (124.85, 433.46)", styles["code"]),
              P("The mean projected width-to-height ratio is 0.7955. Each 640 × 360 AR source frame is center-cropped horizontally to x = [177, 463), producing a 286 × 360 frame. Cropping is applied to all 511 frames; the source frame’s top and bottom letterbox bands are retained.", styles["body"])]
    corner_img = add_image("outputs/part1/1.3_book_corners/section1_3_book_corners.png",
                           3.18 * inch, 3.0 * inch)
    crop_img = add_image("outputs/part1/1.4_crop/section1_4_crop_preview.png",
                         3.18 * inch, 3.0 * inch)
    two_figs = Table([[corner_img, crop_img],
                      [P("Figure 4. Projected book-cover corners.", styles["caption"]),
                       P("Figure 5. Center crop to the estimated cover ratio.", styles["caption"])]],
                     colWidths=[3.25 * inch, 3.25 * inch])
    two_figs.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 2),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2),
        ("TOPPADDING", (0, 0), (-1, -1), 1),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1),
    ]))
    story += [two_figs,
              Spacer(1, 0.10 * inch),
              P("Code: <i>section1_3_book_corners.py</i> reads the homography from Section 1.2 and writes both corner coordinates and an annotated overlay. <i>section1_4_crop_ar_frames.py</i> derives the ratio from the projected quadrilateral and writes the cropped source video.", styles["small"]),
              PageBreak()]

    # AR generation
    story += [P("3. Augmented Reality Video", styles["h1"]),
              P("For every output timestamp, SIFT features from the reference cover are matched directly to the corresponding frame of the book video. RANSAC estimates a cover-to-frame homography using a 4-pixel reprojection threshold. The homography projects the four cover corners; a perspective transform maps the current cropped AR frame into that quadrilateral. The transformed frame replaces pixels inside the projected cover polygon.", styles["body"]),
              P("The book video is sampled at the AR source times so the output follows the 25 fps cropped source while tracking against the 30 fps book video. All 511 output frames were tracked successfully; no previous-homography fallback was needed. The generated video is 640 × 480, 25 fps, and 20.44 seconds long.", styles["body"]),
              add_image("outputs/part1/1.5_1.6_ar_overlay/section1_6_ar_video_samples.png",
                        6.6 * inch, 3.65 * inch),
              P("Figure 6. Representative output frames at 0, 5, 10, 15, and 20 seconds. The overlay follows the book as its position and scale change.", styles["caption"]),
              P("The full video is saved as <i>ar_on_book.mp4</i>. The first-frame result is saved separately for Section 1.5. Because the provided movie source contains letterboxing and the crop step preserves full frame height, the black bands remain visible on the inserted cover.", styles["body"]),
              PageBreak()]

    # Campus mosaic
    story += [P("4. Two-Image Mosaic", styles["h1"]),
              P("For each image pair, SIFT descriptors are matched with BFMatcher using L2 distance, KNN k = 2, and the same 0.75 ratio test. RANSAC estimates a homography from the moving image to the base image and rejects inconsistent matches. For the provided campus images, 1,091 matches passed the ratio test and 1,037 were RANSAC inliers.", styles["body"]),
              P("The mosaic canvas is sized from the transformed image corners. A custom inverse warp maps each canvas pixel back to the source image; bilinear interpolation combines the four neighboring source samples. The base view is kept where both views have pixels, and the warped view fills uncovered regions. Pixels with no image data remain black.", styles["body"]),
              add_image("outputs/part2/2.1_correspondences/campus_pair_matches.png",
                        6.6 * inch, 2.45 * inch),
              P("Figure 7. RANSAC inlier correspondences for the campus pair.", styles["caption"]),
              add_image("outputs/part2/2.3_mosaics/campus_panorama_preview.png",
                        6.6 * inch, 1.65 * inch),
              P("Figure 8. The two supplied views and the resulting campus panorama.", styles["caption"]),
              P("The result demonstrates image registration and canvas construction. Projective warping leaves black regions outside the transformed image footprint; the assignment’s simple overlay leaves a visible seam where the views differ in exposure or contain parallax.", styles["small"]),
              PageBreak()]

    # Bonus
    story += [P("5. Three-Image Shanghai Bonus", styles["h1"]),
              P("The bonus follows the requested order: first stitch shanghai-21 and shanghai-22, then find matches between that two-image mosaic and shanghai-23. The first pair produced 311 ratio-test matches and 285 RANSAC inliers. The second registration produced 437 ratio-test matches and 395 inliers. Both transformations use the same SIFT, KNN ratio, RANSAC, and inverse-bilinear-warp pipeline as the campus example.", styles["body"]),
              add_image("outputs/part2/bonus_three_image/shanghai_three_image_panorama.png",
                        6.6 * inch, 4.05 * inch),
              P("Figure 9. Panorama assembled from the three supplied Shanghai skyline images.", styles["caption"]),
              P("The pair mosaic, 23-to-pair matches, warped views, homography matrices, and a preview of all inputs are stored alongside the final panorama under <i>outputs/part2/bonus_three_image/</i>.", styles["body"]),
              P("Implementation files", styles["h2"]),
              P("The runnable source is organized under <i>src/</i>: one script per AR section, <i>section2_image_mosaics.py</i> for Part 2, and this report builder. Generated evidence is grouped under <i>outputs/part1/</i>, <i>outputs/part2/</i>, and <i>outputs/report/</i>. The README lists the run order and dependencies.", styles["body"]),
              P("Conclusion", styles["h2"]),
              P("The completed pipeline covers feature matching, homography estimation, point projection, AR video overlay, inverse image warping, and two- and three-view panorama construction. The report and saved visualizations document representative intermediate steps and final results.", styles["body"]),
              Spacer(1, 0.10 * inch),
              P("Primary result files: ar_on_book.mp4, campus_panorama.png, and shanghai_three_image_panorama.png.", styles["small"])]

    doc.build(story)
    print(f"Created report: {OUT}")


if __name__ == "__main__":
    build()
