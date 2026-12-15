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
OUTPUT_SIFT_MATCH_PATH = os.path.join(OUTPUT_DIR, 'PartC1_match_sift.png')
OUTPUT_ORB_MATCH_PATH = os.path.join(OUTPUT_DIR, 'PartC1_match_orb.png')

# Load Images
img1 = cv2.imread(IMAGE_PATH_1)
img2 = cv2.imread(IMAGE_PATH_2)

if img1 is None or img2 is None:
    print(f"Error: One or both images not found at the specified paths:")
    print(f"  Img1: {IMAGE_PATH_1}, Img2: {IMAGE_PATH_2}")
    exit()

# Prepare Grayscale Images
gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

# SIFT keypoints & descriptors
sift = cv2.SIFT_create(nfeatures=500)
kp1, des1 = sift.detectAndCompute(gray1, None)
kp2, des2 = sift.detectAndCompute(gray2, None)
print("\n--- SIFT Matching ---")
print(f"SIFT keypoints: img1={len(kp1)}, img2={len(kp2)}")

# BFMatcher (L2 distance)
bf = cv2.BFMatcher(cv2.NORM_L2)
matches = bf.knnMatch(des1, des2, k=2)

# Lowe's ratio test 
ratio = 0.75
good_matches = []
# Ensure matches array is valid before iterating
if len(matches) > 0 and len(matches[0]) == 2: 
    for m, n in matches:
        if m.distance < ratio * n.distance:
            good_matches.append(m)
print(f"SIFT matches after ratio test: {len(good_matches)}")

# Sort & visualize top-N
good_matches = sorted(good_matches, key=lambda x: x.distance)
topN = 50
img_match_sift = cv2.drawMatches(
    img1, kp1, img2, kp2, good_matches[:topN], None,
    flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
)

# SIFT Result Saving (Modified path)
cv2.imwrite(OUTPUT_SIFT_MATCH_PATH, img_match_sift)
print(f"Saved: {OUTPUT_SIFT_MATCH_PATH}")

# ORB keypoints & descriptors
orb = cv2.ORB_create(nfeatures=500, scaleFactor=1.2, nlevels=8)
kp1_o, des1_o = orb.detectAndCompute(gray1, None)
kp2_o, des2_o = orb.detectAndCompute(gray2, None)
print("\n--- ORB Matching ---")
print(f"ORB keypoints: img1={len(kp1_o)}, img2={len(kp2_o)}")

# BFMatcher (Hamming distance)
bf_o = cv2.BFMatcher(cv2.NORM_HAMMING)

# Check for valid descriptors before matching (preventing crash if no features found)
if des1_o is not None and des2_o is not None and len(des1_o) > 0 and len(des2_o) > 0:
    matches_o = bf_o.knnMatch(des1_o, des2_o, k=2)
else:
    matches_o = []
    print("Warning: ORB descriptors are empty, cannot perform matching.")
    
# Lowe's ratio test
ratio = 0.75
good_matches_o = []

# Ensure matches array is valid before iterating
if len(matches_o) > 0 and len(matches_o[0]) == 2:
    for m, n in matches_o:
        if m.distance < ratio * n.distance:
            good_matches_o.append(m)
print(f"ORB matches after ratio test: {len(good_matches_o)}")

# Sort & visualize top-N
good_matches_o = sorted(good_matches_o, key=lambda x: x.distance)
topN = 50
img_match_orb = cv2.drawMatches(
    img1, kp1_o, img2, kp2_o, good_matches_o[:topN], None,
    flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
)

# ORB Result Saving (Modified path)
cv2.imwrite(OUTPUT_ORB_MATCH_PATH, img_match_orb)
print(f"Saved: {OUTPUT_ORB_MATCH_PATH}")


# Display results (Optional)
cv2.imshow('SIFT Matches (Top 50)', img_match_sift)
cv2.imshow('ORB Matches (Top 50)', img_match_orb)
cv2.waitKey(0)
cv2.destroyAllWindows()