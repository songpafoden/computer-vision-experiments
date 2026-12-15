import cv2
import numpy as np
import os
import sys

# Output directory setup
OUTPUT_DIR = 'output'
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)
    print(f"Created output directory: {OUTPUT_DIR}")

# Input image: first command-line argument, or 'box.png' by default
IMAGE_PATH = sys.argv[1] if len(sys.argv) > 1 else 'image/box.png'

# Output File Names (saved to the 'output' directory)
output_harris_path = os.path.join(OUTPUT_DIR, 'PartA2_Harris_Corners_Result.png')
output_shi_tomasi_path = os.path.join(OUTPUT_DIR, 'PartA2_ShiTomasi_Corners_Result.png')

img = cv2.imread(IMAGE_PATH)

if img is None:
    print(f"Error: Image not found at {IMAGE_PATH}. Please check the path.")
    exit()

# Visualization copies of the original image
img_harris = img.copy()
img_shi = img.copy()

# Convert to grayscale (float32 required for cornerHarris)
gray = np.float32(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))

# Harris corner response calculation
dst = cv2.cornerHarris(
    src=gray,
    blockSize=3,  # neighborhood window size
    ksize=3,      # Sobel kernel size
    k=0.04        # Harris detector free parameter
)

# Thresholding
threshold = 0.01 * dst.max() # Adjust this value as needed
ys, xs = np.where(dst > threshold)

# Visualization (Red circles)
for (x, y) in zip(xs, ys):
    cv2.circle(img_harris, (int(x), int(y)), 3, (0, 0, 255), 1)

gray2 = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

corners = cv2.goodFeaturesToTrack(
    image=gray2,
    maxCorners=500,      # maximum number of corners to return
    qualityLevel=0.01,   # minimum quality threshold
    minDistance=10       # minimum distance between corners
)

# Visualization (Green circles)
if corners is not None:
    for c in corners:
        x, y = map(int, c.ravel())
        cv2.circle(img_shi, (x, y), 3, (0, 255, 0), 1)

# Save Harris Result
cv2.imwrite(output_harris_path, img_harris)
print(f"[Part A-2] Harris result saved to: {output_harris_path}")

# Save Shi-Tomasi Result
cv2.imwrite(output_shi_tomasi_path, img_shi)
print(f"[Part A-2] Shi-Tomasi result saved to: {output_shi_tomasi_path}")


# Display results (Optional)
cv2.imshow('Original Image', img)
cv2.imshow('Harris Corners', img_harris)
cv2.imshow('Shi-Tomasi Corners', img_shi)

# Wait for key press and close windows
cv2.waitKey(0)
cv2.destroyAllWindows()