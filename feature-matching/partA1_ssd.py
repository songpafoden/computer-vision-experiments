import cv2
import numpy as np
import os
import sys

def to_gray(img):

    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

def _ssd_shift_gray(g, w, shift):

    u, v = shift
    pad = w // 2
    
    # Padding the image for window/shift margin
    gpad = cv2.copyMakeBorder(
        g, pad + abs(v), pad + abs(v), pad + abs(u), pad + abs(u),
        cv2.BORDER_REFLECT101
    )
    H, W = g.shape
    
    # Base and moved crops aligned so their start offset differs by (v,u)
    base  = gpad[pad + abs(v): pad + abs(v) + H,
                 pad + abs(u): pad + abs(u) + W]
    moved = gpad[pad + abs(v) + v: pad + abs(v) + v + H,
                 pad + abs(u) + u: pad + abs(u) + u + W]
    
    # Difference squared
    diff2 = (moved - base) ** 2
    
    # Sum over the w×w window (SSD) using boxFilter
    return cv2.boxFilter(diff2, ddepth=-1, ksize=(w, w), normalize=False)

def ssd_corner_score(img, w=7):

    assert w % 2 == 1, "w must be odd."
    g = to_gray(img).astype(np.float32)
    
    # 8 directional shift vectors
    dirs = [(1,0),(-1,0),(0,1),(0,-1),(1,1),(-1,-1),(1,-1),(-1,1)]
    
    # Compute SSD map for each direction
    stacks = [_ssd_shift_gray(g, w, d) for d in dirs]
    
    # S is the minimum SSD over all 8 directions
    S = np.minimum.reduce(stacks)
    return S

def _nms(score, radius=4, thresh=None, topk=None, border=8):

    if thresh is None:
        thresh = np.percentile(score, 99.0)
    H, W = score.shape
    
    # Mask to ignore border pixels
    mask = np.zeros_like(score, dtype=bool)
    mask[border:H-border, border:W-border] = True

    # Dilate and keep local peaks above threshold
    k = 2*radius + 1
    dil = cv2.dilate(score, np.ones((k, k), np.uint8))
    keep = (score == dil) & (score >= thresh) & mask

    ys, xs = np.where(keep)
    vals = score[ys, xs]
    
    # Select Top-K if required
    if topk is not None and len(vals) > topk:
        idx = np.argsort(-vals)[:topk] 
        ys, xs, vals = ys[idx], xs[idx], vals[idx]
        
    return ys, xs, vals

def detect_ssd_corners(img, w=7, percentile=99, topk=300, nms_radius=4):

    S = ssd_corner_score(img, w)
    
    # Set threshold based on percentile
    thr = np.percentile(S, percentile)
    
    # Apply NMS and get coordinates
    ys, xs, _ = _nms(S, radius=nms_radius, thresh=thr, topk=topk, border=w//2+1)
    
    # Convert coordinates to OpenCV KeyPoint objects
    kps = [cv2.KeyPoint(float(x), float(y), w) for (y, x) in zip(ys, xs)]
    
    # Normalize score map for visualization (0-255)
    S_vis = cv2.normalize(S, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    
    return kps, S_vis

def draw_points(img, kps, color=(0,0,255), r=3):

    # Copy the image (convert grayscale to BGR if necessary for color drawing)
    out = img.copy()
    if out.ndim == 2:
        out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
        
    for k in kps:
        x, y = int(round(k.pt[0])), int(round(k.pt[1]))
        cv2.circle(out, (x, y), r, color, -1, lineType=cv2.LINE_AA)
        
    return out

if __name__ == '__main__':
    
    # Output directory setup
    OUTPUT_DIR = 'output'
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        print(f"Created output directory: {OUTPUT_DIR}")
    
    #  File Paths Setup: Using 'box.png' for Part A-1
    IMAGE_PATH = sys.argv[1] if len(sys.argv) > 1 else 'image/box.png'
    
    # Output file names (saved to the 'output' directory)
    output_corner_image_path = os.path.join(OUTPUT_DIR, 'PartA1_SSD_Corners_Result.png')
    output_score_heatmap_path = os.path.join(OUTPUT_DIR, 'PartA1_SSD_Score_Heatmap.png')
    
    # Load Image
    img = cv2.imread(IMAGE_PATH)

    if img is None:
        print(f"Error: Image not found at '{IMAGE_PATH}'. Please check the path.")
        exit()
    else:
        print(f"\n[Part A-1] Successfully loaded image: {IMAGE_PATH}")
        print("Starting SSD Corner Detection...")
        
        # Execute SSD Corner Detection
        kps, S_vis = detect_ssd_corners(img, w=7, percentile=99, topk=300)

        print(f"Detected corners count: {len(kps)}")

        # Visualize detected corners on the image
        result_img = draw_points(img, kps, color=(0, 255, 0), r=3) # Green circles

        # Save Results to the output directory
        
        # Save Corner Detection Result Image
        cv2.imwrite(output_corner_image_path, result_img)
        print(f"Corner result image saved to: {output_corner_image_path}")
        
        # Save Score Heatmap Image
        cv2.imwrite(output_score_heatmap_path, S_vis)
        print(f"Score heatmap saved to: {output_score_heatmap_path}")

        # Display results (Optional)
        cv2.imshow('1. SSD Corner Score Heatmap (S)', S_vis)
        cv2.imshow('2. Detected SSD Corners', result_img)
        
        print("Press any key to close windows.")
        cv2.waitKey(0)
        cv2.destroyAllWindows()