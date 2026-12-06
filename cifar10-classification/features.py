import numpy as np
from skimage.feature import hog
from skimage.color import rgb2gray

# HOG feature extractor
def hog_global(img_rgb):
    # gratscale [0,1], 32x32
    g = rgb2gray(img_rgb)
    feat = hog(
        g,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        transform_sqrt=True,
        feature_vector=True,
        )
    return feat

def batch_hog(X):
    return np.vstack([hog_global(x) for x in X])

# Color histogram feature extractor
def color_hist_global(img_rgb, bins=8):
    hist_features = []
    for i in range(img_rgb.shape[2]): 
        hist, _ = np.histogram(
            img_rgb[:, :, i], 
            bins=bins, 
            range=(0.0, 1.0), 
            density=True
        )
        hist_features.append(hist)
    return np.concatenate(hist_features)

# Apply Color Histogram to a batch of images
def batch_color_hist(X, bins=8):
    return np.vstack([color_hist_global(x, bins=bins) for x in X])


# Main function: Extract and fuse all features
def extract_all_features(X_train, X_val, X_test, bins=8):
    print("Extracting HOG features...")
    # Extract HOG features
    Xtr_hog = batch_hog(X_train)
    Xval_hog = batch_hog(X_val)
    Xte_hog = batch_hog(X_test)

    print("Extracting Color Histogram features...")
    # Extract Color Histogram features
    Xtr_ch = batch_color_hist(X_train, bins=bins)
    Xval_ch = batch_color_hist(X_val, bins=bins)
    Xte_ch = batch_color_hist(X_test, bins=bins)

    # Fuse HOG and Color Histograms horizontally
    Xtr_fused = np.hstack([Xtr_hog, Xtr_ch])
    Xval_fused = np.hstack([Xval_hog, Xval_ch])
    Xte_fused = np.hstack([Xte_hog, Xte_ch])
    
    print("Feature Extraction Complete.")
    # Return features by type (HOG, Color Hist, Fused)
    return {
        'hog': (Xtr_hog, Xval_hog, Xte_hog),
        'color_hist': (Xtr_ch, Xval_ch, Xte_ch),
        'fused': (Xtr_fused, Xval_fused, Xte_fused)
    }