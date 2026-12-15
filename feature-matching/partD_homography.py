import cv2
import numpy as np
import os
import sys

# Output directory setup
OUTPUT_DIR = 'output'
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)
    print(f"Created output directory: {OUTPUT_DIR}")

# Input images (object, scene): two command-line arguments, or the bundled sample pair by default
IMG_OBJECT_PATH, IMG_SCENE_PATH = sys.argv[1:3] if len(sys.argv) > 2 else ('image/box.png', 'image/box_in_scene.png')
OUTPUT_FILE_PATH = os.path.join(OUTPUT_DIR, "PartD_recognition_result.png")

# Load images
img_object = cv2.imread(IMG_OBJECT_PATH) 
img_scene = cv2.imread(IMG_SCENE_PATH) 
assert img_object is not None and img_scene is not None, f"Check image paths! Object: {IMG_OBJECT_PATH}, Scene: {IMG_SCENE_PATH}"

print(f"\n[Part D] Loaded Object: {IMG_OBJECT_PATH}, Scene: {IMG_SCENE_PATH}")

# Grayscale
gray_obj = cv2.cvtColor(img_object, cv2.COLOR_BGR2GRAY)
gray_scn = cv2.cvtColor(img_scene, cv2.COLOR_BGR2GRAY)

# SIFT keypoints & descriptors
sift = cv2.SIFT_create(nfeatures=500)
kp_obj, des_obj = sift.detectAndCompute(gray_obj, None)
kp_scn, des_scn = sift.detectAndCompute(gray_scn, None)

print(f"Detected SIFT keypoints: Object={len(kp_obj)}, Scene={len(kp_scn)}")

# BFMatcher (L2) + KNN(k=2)
bf = cv2.BFMatcher(cv2.NORM_L2)
matches = bf.knnMatch(des_obj, des_scn, k=2)

# Lowe's ratio test (0.75)
ratio = 0.75
good = []
# Ensure matches array is valid before iterating
if len(matches) > 0 and len(matches[0]) == 2:
    for m, n in matches:
        if m.distance < ratio * n.distance:
            good.append(m)
print(f"Good matches after ratio test: {len(good)}")

# Homography estimation
if len(good) > 10:
    src_pts = np.float32([kp_obj[m.queryIdx].pt for m in good]).reshape(-1,1,2)
    dst_pts = np.float32([kp_scn[m.trainIdx].pt for m in good]).reshape(-1,1,2)

    # RANSAC to reject outliers
    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
    if H is None:
        sys.exit("Homography failed: could not estimate a transform.")
    matchesMask = mask.ravel().tolist()

    # Draw object boundary in the scene
    h, w = img_object.shape[:2]
    obj_corners = np.float32([[0,0], [w,0], [w,h], [0,h]]).reshape(-1,1,2)
    scene_corners = cv2.perspectiveTransform(obj_corners, H)

    img_out = cv2.polylines(img_scene.copy(), [np.int32(scene_corners)], True, (0,255,0), 3)
    result = cv2.drawMatches(
        img_object, kp_obj, img_out, kp_scn, good, None,
        matchColor=(0,255,0), singlePointColor=None,
        matchesMask=matchesMask, flags=2
    )

    # Save result to the output directory
    cv2.imwrite(OUTPUT_FILE_PATH, result)
    print(f" Recognition result saved to: {OUTPUT_FILE_PATH}")

    cv2.imshow("Recognition result", result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
else:
    print("Homography failed: Not enough good matches found (need > 10).")