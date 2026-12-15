import cv2
import numpy as np
import os
import sys

# Output directory setup
OUTPUT_DIR = 'output'
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)
    print(f"Created output directory: {OUTPUT_DIR}")

IMAGE_PATH = sys.argv[1] if len(sys.argv) > 1 else 'image/box.png'
OUTPUT_ORB_PATH = os.path.join(OUTPUT_DIR, 'PartB2_ORB_Keypoints_Result.png')

# Load Image
img = cv2.imread(IMAGE_PATH)

if img is None:
    print(f"Error: Image not found at {IMAGE_PATH}. Please check the path.")
    exit()

# ORB requires a grayscale image
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) 

orb = cv2.ORB_create(nfeatures=500, scaleFactor=1.2, nlevels=8)

# Detect keypoints and compute descriptors
keypoints, descriptors = orb.detectAndCompute(gray, None)

print("=" * 40)
print("ORB Keypoint Detection Report (Part B-2)")
print("=" * 40)

# Number of detected keypoints
print(f"1. Detected keypoints: {len(keypoints)}")

# Descriptor shape (N, 32)
if descriptors is not None:
    print(f"2. Descriptor shape: {descriptors.shape}") # (N, 32) for 256-bit binary
    print(f"   Descriptor type: Binary (Hamming distance)")
else:
    print("2. Descriptors could not be computed.")
    
print("-" * 40)


# Visualization
img_kp = cv2.drawKeypoints(
    img, keypoints, None,
    color=(0, 255, 0),
    flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
)

# Save Result Image
cv2.imwrite(OUTPUT_ORB_PATH, img_kp)
print(f"Part B-2 (ORB) Completed. Result saved to {OUTPUT_ORB_PATH}")

# Display results
cv2.imshow('ORB Keypoints Result (Part B-2)', img_kp)
cv2.waitKey(0)
cv2.destroyAllWindows()