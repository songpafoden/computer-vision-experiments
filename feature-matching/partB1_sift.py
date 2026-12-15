import cv2
import numpy as np
import os
import sys

# Output directory and file paths
OUTPUT_DIR = 'output'
IMAGE_PATH = sys.argv[1] if len(sys.argv) > 1 else 'image/box.png'
OUTPUT_SIFT_PATH = os.path.join(OUTPUT_DIR, 'PartB1_SIFT_Keypoints_Result.png')
WINDOW_TITLE = 'SIFT Keypoints Result (Part B-1)'

# Create output directory if it does not exist
def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)
        print(f"[INFO] Created output directory: {path}")

# Load image and exit if not found
def safe_open_image(path):
    
    img = cv2.imread(path)
    if img is None:
        print(f"[ERROR] Image not found at: {path}")
        sys.exit(1)
    return img

# Display the image in a resizable OpenCV window
def show_image(win_title, img):
    cv2.namedWindow(win_title, cv2.WINDOW_NORMAL)

    # Resize window to fit screen
    h, w = img.shape[:2]
    target_w = min(1400, max(600, w))
    target_h = int(h * (target_w / w))
    cv2.resizeWindow(win_title, target_w, target_h)

    cv2.imshow(win_title, img)
    cv2.waitKey(1)
    print("[INFO] Press any key on the image window to close...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# Try opening saved image file using OS default viewer
def try_open_file(path):
    try:
        if os.name == 'nt':  # Windows
            os.startfile(os.path.abspath(path))
            print(f"[INFO] Opened file: {path}")
        elif sys.platform == 'darwin':  # macOS
            os.system(f'open "{path}"')
        else:  # Linux
            os.system(f'xdg-open "{path}"')
    except Exception as e:
        print(f"[WARN] Could not auto-open file: {e}")

def main():
    ensure_dir(OUTPUT_DIR)

    # Load input image
    img = safe_open_image(IMAGE_PATH)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Create SIFT detector (limit to 500 keypoints)
    sift = cv2.SIFT_create(nfeatures=500)

    # Detect keypoints and extract descriptors
    keypoints, descriptors = sift.detectAndCompute(gray, None)

    # Print detection information
    print("=" * 40)
    print("SIFT Keypoint Detection Report (Part B-1)")
    print("=" * 40)
    print(f"1. Detected keypoints: {len(keypoints)}")
    
    if descriptors is not None:
        print(f"2. Descriptor shape: {descriptors.shape}")  # (N, 128)
    else:
        print("2. No descriptors extracted.")

    # Show top-3 keypoints based on response strength
    print("\n3. Top-3 Keypoints by Response:")
    if keypoints:
        keypoints_sorted = sorted(keypoints, key=lambda kp: kp.response, reverse=True)
        for i, kp in enumerate(keypoints_sorted[:3], start=1):
            x, y = int(kp.pt[0]), int(kp.pt[1])
            print(f"   - #{i}: Location ({x}, {y}), Scale {kp.size:.1f}")

    print("-" * 40)

    # Draw keypoints on image
    img_kp = cv2.drawKeypoints(
        img, keypoints, None,
        color=(0, 255, 0),
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
    )

    # Save result
    cv2.imwrite(OUTPUT_SIFT_PATH, img_kp)
    print(f"[OK] Result saved to: {OUTPUT_SIFT_PATH}")

    # Display or open saved image
    try:
        show_image(WINDOW_TITLE, img_kp)
    except Exception as e:
        print(f"[WARN] Could not show window: {e}")
        print("[INFO] Opening saved file instead…")
        try_open_file(OUTPUT_SIFT_PATH)

if __name__ == "__main__":
    main()
