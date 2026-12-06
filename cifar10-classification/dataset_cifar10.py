from tensorflow.keras.datasets import cifar10
import numpy as np
from sklearn.model_selection import train_test_split

# CIFAR-10 class labels
CIFAR10_CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']

def load_and_preprocess_cifar10():
    # Load raw CIFAR-10 data
    (X_train_raw, y_train_raw), (X_test_raw, y_test_raw) = cifar10.load_data()

    # Normalize images (scale to [0, 1])
    X_train = X_train_raw.astype(np.float32) / 255.0
    X_test = X_test_raw.astype(np.float32) / 255.0

    # Split training data into training (90%) and validation (10%) sets
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train_raw, test_size=0.1, random_state=42)

    # Flatten labels from (N, 1) to (N,)
    y_train_flat = y_train.ravel()
    y_val_flat = y_val.ravel()
    y_test_flat = y_test_raw.ravel()

    # Return all data and class names
    return (X_train, X_val, X_test, X_train_raw, X_test_raw, 
            y_train_flat, y_val_flat, y_test_flat, CIFAR10_CLASSES)

if __name__ == '__main__':
    # Load and preprocess data
    data = load_and_preprocess_cifar10()
    print("CIFAR-10 Data Loading Complete.")
    print(f"X_train shape: {data[0].shape}, y_train shape: {data[5].shape}")
    print(f"X_val shape: {data[1].shape}, y_val shape: {data[6].shape}")
    print(f"X_test shape: {data[2].shape}, y_test shape: {data[7].shape}")