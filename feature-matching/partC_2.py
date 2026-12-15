import cv2
import numpy as np
import os
import sys

# Output directory setup
OUTPUT_DIR = 'output'
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)
    print(f"Created output directory: {OUTPUT_DIR}")

# Input images: two command-line arguments, or the bundled sample pair by default
IMAGE_PATH_1, IMAGE_PATH_2 = sys.argv[1:3] if len(sys.argv) > 2 else ('image/box.png', 'image/box_in_scene.png')

# Helper function to join paths for saving output files
def get_output_path(filename):
    return os.path.join(OUTPUT_DIR, filename)

# Load two images
img1 = cv2.imread(IMAGE_PATH_1) 
img2 = cv2.imread(IMAGE_PATH_2)
assert img1 is not None and img2 is not None, f"Image not found: {IMAGE_PATH_1} or {IMAGE_PATH_2}"

gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

# SIFT descriptors (float, use L2)
sift = cv2.SIFT_create(nfeatures=500)
kp1_s, des1_s = sift.detectAndCompute(gray1, None)
kp2_s, des2_s = sift.detectAndCompute(gray2, None)
print("\n--- SIFT Matching (Part C-2) ---")
print(f"SIFT keypoints: img1={len(kp1_s)}, img2={len(kp2_s)}")

bf_s = cv2.BFMatcher(cv2.NORM_L2)
matches_s = bf_s.knnMatch(des1_s, des2_s, k=2)

# ORB descriptors (binary, use Hamming)
orb = cv2.ORB_create(nfeatures=500, scaleFactor=1.2, nlevels=8)
kp1_o, des1_o = orb.detectAndCompute(gray1, None)
kp2_o, des2_o = orb.detectAndCompute(gray2, None)
print("\n--- ORB Matching (Part C-2) ---")
print(f"ORB  keypoints: img1={len(kp1_o)}, img2={len(kp2_o)}")

bf_o = cv2.BFMatcher(cv2.NORM_HAMMING)
# Check for valid ORB descriptors before matching
if des1_o is not None and des2_o is not None and len(des1_o) > 0 and len(des2_o) > 0:
    matches_o = bf_o.knnMatch(des1_o, des2_o, k=2)
else:
    matches_o = []
    print("Warning: ORB descriptors are empty, skipping ORB matching process.")

# Lowe's ratio test: try two thresholds
ratios = [0.70, 0.80]
topN = 50  # Number of top matches for visualization

for r in ratios:
    # SIFT
    good_s = []
    # Ensure matches_s is valid before iterating
    if len(matches_s) > 0 and len(matches_s[0]) == 2:
        for m, n in matches_s:
            if m.distance < r * n.distance:
                good_s.append(m)
    print(f"[SIFT] ratio={r:.2f} -> accepted={len(good_s)}")

    good_s = sorted(good_s, key=lambda x: x.distance)
    vis_s = cv2.drawMatches(
        img1, kp1_s, img2, kp2_s, good_s[:topN], None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )
    cv2.imwrite(get_output_path(f"PartC2_match_sift_ratio_{int(r*100)}.png"), vis_s)

    # ORB
    good_o = []
    # Ensure matches_o is valid before iterating
    if len(matches_o) > 0 and len(matches_o[0]) == 2:
        for m, n in matches_o:
            if m.distance < r * n.distance:
                good_o.append(m)
    print(f"[ORB ] ratio={r:.2f} -> accepted={len(good_o)}")

    good_o = sorted(good_o, key=lambda x: x.distance)
    vis_o = cv2.drawMatches(
        img1, kp1_o, img2, kp2_o, good_o[:topN], None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )
    cv2.imwrite(get_output_path(f"PartC2_match_orb_ratio_{int(r*100)}.png"), vis_o)

print("\nSaved: PartC2_match_[sift/orb]_ratio_[70/80].png files in 'output' folder.")

# Display results (Optional) - Displaying the last ratio (r=0.80) results
cv2.imshow('SIFT Matches (Ratio 0.80)', vis_s)
cv2.imshow('ORB Matches (Ratio 0.80)', vis_o)
cv2.waitKey(0)
cv2.destroyAllWindows()