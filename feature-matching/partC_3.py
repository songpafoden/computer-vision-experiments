import cv2
import numpy as np
import csv
import os
import sys
from pathlib import Path

# Paths and parameters
OUTPUT_DIR = 'output'
# Input images: two command-line arguments, or the bundled sample pair by default
IMG1_PATH, IMG2_PATH = sys.argv[1:3] if len(sys.argv) > 2 else ('image/box.png', 'image/box_in_scene.png')
TOPN = 50              # number of matches to visualize
RATIO = 0.75           # Lowe's ratio threshold
CSV_OUT = os.path.join(OUTPUT_DIR, "PartC3_summary.csv")

WINDOW_TITLE_SIFT = "Matches (SIFT)"
WINDOW_TITLE_ORB  = "Matches (ORB)"

# Create directory if not exists
def ensure_dir(path: str):
    Path(path).mkdir(parents=True, exist_ok=True)

def must_exist(path: str):
    ap = os.path.abspath(path)
    if not os.path.exists(path):
        print(f"[ERROR] Not found: {path}")
        print(f"        Absolute: {ap}")
        
        # Show nearby files to help debugging
        d = os.path.dirname(ap) or "."
        print(f"[INFO] Listing of {d}:")
        try:
            for name in sorted(os.listdir(d)):
                print("  -", name)
        except Exception as e:
            print("[WARN] Could not list directory:", e)
        sys.exit(1)

#  Read image safely or exit
def safe_read(path: str):
    img = cv2.imread(path)
    if img is None:
        print(f"[ERROR] Failed to read image bytes: {path}")
        sys.exit(1)
    return img

# Display result in a resizable window
def show_image(win_title: str, img):
    cv2.namedWindow(win_title, cv2.WINDOW_NORMAL)
    h, w = img.shape[:2]
    tw = min(1600, max(800, w))
    th = int(h * (tw / w))
    cv2.resizeWindow(win_title, tw, th)
    cv2.imshow(win_title, img)
    cv2.waitKey(1)
    print(f"[INFO] {win_title}: Press any key to close")
    cv2.waitKey(0)
    cv2.destroyWindow(win_title)

# Draw matches and save result image
def draw_and_save_matches(img1, kp1, img2, kp2, matches, out_path):
    vis = cv2.drawMatches(
        img1, kp1, img2, kp2, matches, None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )
    cv2.imwrite(out_path, vis)
    print(f"[OK] Saved: {out_path}")
    return vis

# Run SIFT or ORB, match keypoints, apply ratio test, return info dict
def run_method(img1, img2, g1, g2, method="sift"):
    if method == "sift":
        det = cv2.SIFT_create(nfeatures=500)
        norm = cv2.NORM_L2
        vis_name = os.path.join(OUTPUT_DIR, "PartC3_match_sift_topN.png")
        method_name = "SIFT"
        win_title = WINDOW_TITLE_SIFT
    else:
        det = cv2.ORB_create(nfeatures=500, scaleFactor=1.2, nlevels=8)
        norm = cv2.NORM_HAMMING
        vis_name = os.path.join(OUTPUT_DIR, "PartC3_match_orb_topN.png")
        method_name = "ORB"
        win_title = WINDOW_TITLE_ORB

    # Detect keypoints & compute descriptors
    kp1, des1 = det.detectAndCompute(g1, None)
    kp2, des2 = det.detectAndCompute(g2, None)

    raw_matches = 0
    kept = 0
    top_matches = []

    # If descriptors exist, apply BFMatcher + ratio test
    if des1 is None or des2 is None or len(des1) < 2 or len(des2) < 2:
        print(f"[WARN] {method_name}: Not enough descriptors")
    else:
        bf = cv2.BFMatcher(norm)
        knn = bf.knnMatch(des1, des2, k=2)
        raw_matches = len(knn)

        good = []
        for pair in knn:
            if len(pair) < 2:
                continue
            m, n = pair
            # Lowe's ratio test
            if m.distance < RATIO * n.distance:
                good.append(m)
        kept = len(good)

        # Keep top N best matches (smallest distance)
        good.sort(key=lambda x: x.distance)
        top_matches = good[:TOPN]

    # Draw and save match visualization
    vis_img = draw_and_save_matches(img1, kp1, img2, kp2, top_matches, vis_name)

    return {
        "method": method_name,
        "kps_img1": len(kp1),
        "kps_img2": len(kp2),
        "raw_matches": raw_matches,
        "after_ratio": kept,
        "saved_image": vis_name,
        "vis_img": vis_img,
        "win_title": win_title
    }

def main():
    print("[INFO] CWD:", os.getcwd())
    ensure_dir(OUTPUT_DIR)

    # Load both images
    must_exist(IMG1_PATH)
    must_exist(IMG2_PATH)
    img1 = safe_read(IMG1_PATH)
    img2 = safe_read(IMG2_PATH)
    g1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    # Run SIFT + ORB
    rows = [
        run_method(img1, img2, g1, g2, "sift"),
        run_method(img1, img2, g1, g2, "orb")
    ]

    # Print summary
    print("\n=== C-3 Summary ===")
    print(f"{'Method':<6} | {'kps(A)':>7} | {'kps(B)':>7} | {'raw':>6} | {'after %.2f' % RATIO:>10}")
    print("-"*50)
    for r in rows:
        print(f"{r['method']:<6} | {r['kps_img1']:>7} | {r['kps_img2']:>7} | "
              f"{r['raw_matches']:>6} | {r['after_ratio']:>10}")

    print("\nSaved images:")
    for r in rows:
        print(" -", r["saved_image"])

    # Show match visualizations
    try:
        show_image(rows[0]["win_title"], rows[0]["vis_img"])
        show_image(rows[1]["win_title"], rows[1]["vis_img"])
    except Exception as e:
        print(f"[WARN] Could not show window: {e}")
        print("[INFO] Images saved instead:", OUTPUT_DIR)

    # Save summary CSV
    with open(CSV_OUT, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["Method", "Keypoints(A)", "Keypoints(B)", "Raw matches", f"After ratio {RATIO}"])
        for r in rows:
            wr.writerow([r["method"], r["kps_img1"], r["kps_img2"], r["raw_matches"], r["after_ratio"]])

    print(f"[OK] Saved table: {CSV_OUT}")

if __name__ == "__main__":
    main()
