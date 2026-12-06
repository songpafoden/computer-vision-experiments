from sklearn.neighbors import KNeighborsClassifier
import matplotlib.pyplot as plt
import time
from collections import Counter
from dataset_cifar10 import load_and_preprocess_cifar10

# Function to visualize k-NN neighbors for one image using raw pixel data
def visualize_nearest_neighbors_raw(X_train, y_train_flat, X_val, y_val_flat, val_idx, classes, k=5):
    
    # Flatten images for k-NN input (from 4D to 2D)
    X_train_flat = X_train.reshape(X_train.shape[0], -1) 
    X_val_flat = X_val.reshape(X_val.shape[0], -1) 
    
    # Train k-NN model
    knn_viz = KNeighborsClassifier(n_neighbors=k, n_jobs=-1)
    knn_viz.fit(X_train_flat, y_train_flat)
    
    # Find k nearest neighbors for the specified image
    distances, indices = knn_viz.kneighbors(X_val_flat[val_idx].reshape(1, -1))
    
    # Setup plot (Test Image + k Neighbors)
    fig, axes = plt.subplots(1, k + 1, figsize=(2 * (k + 1), 3))
    val_img = X_val[val_idx] 
    true_label_idx = y_val_flat[val_idx]
    
    # Plot the test image
    axes[0].imshow(val_img)
    axes[0].set_title(f"Test Image\nTrue: {classes[true_label_idx]}", fontsize=9)
    axes[0].axis('off')

    # Plot each neighbor image
    neighbor_labels = y_train_flat[indices[0]]
    for i in range(k):
        neighbor_img = X_train[indices[0][i]] 
        neighbor_label_idx = neighbor_labels[i]
        
        axes[i + 1].imshow(neighbor_img)
        axes[i + 1].set_title(f"Neighbor {i+1}\nLabel: {classes[neighbor_label_idx]}", fontsize=8)
        axes[i + 1].axis('off')
        
    fig.suptitle(f"k-NN (k={k}) Neighbors based on Raw Pixels for Test Image ({val_idx})", fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.show()
    
    # Print prediction based on majority vote
    final_pred_idx = Counter(neighbor_labels).most_common(1)[0][0]
    print(f"\nTest Image Index {val_idx} Analysis (k={k}):")
    print(f"  - True Label: {classes[true_label_idx]}, k-NN Prediction: {classes[final_pred_idx]} (Majority Vote)")


# Main function to run k-NN classification and tuning
def run_knn_raw_pixels(data):
    # Unpack data
    X_train, X_val, X_test, _, _, y_train_flat, y_val_flat, y_test_flat, classes = data
    
    # Flatten all image datasets
    X_train_flat = X_train.reshape(X_train.shape[0], -1) 
    X_val_flat = X_val.reshape(X_val.shape[0], -1) 
    X_test_flat = X_test.reshape(X_test.shape[0], -1) 
    
    k_values = [1, 3, 5, 7, 9]
    accuracies_raw = {}
    
    print("\nRaw Pixels k-NN Tunning Start (k=1, 3, 5, 7, 9)")
    # Tune k using the validation set
    for k in k_values:
        start_time = time.time()
        knn = KNeighborsClassifier(n_neighbors=k, n_jobs=-1)
        knn.fit(X_train_flat, y_train_flat)
        val_accuracy = knn.score(X_val_flat, y_val_flat)
        accuracies_raw[k] = val_accuracy
        print(f"k = {k}: Validation Accuracy = {val_accuracy:.4f} (Time: {time.time() - start_time:.2f}s)")
    print("Raw Pixels k-NN Tunning End")

    # Select best k and evaluate final model on test set
    best_k = max(accuracies_raw, key=accuracies_raw.get)
    knn_final = KNeighborsClassifier(n_neighbors=best_k, n_jobs=-1)
    knn_final.fit(X_train_flat, y_train_flat)
    test_accuracy = knn_final.score(X_test_flat, y_test_flat)
    
    print(f"\n## Raw Pixels k-NN Final Results")
    print(f"Best k on Validation: {best_k}")
    print(f"Validation Accuracy @ k={best_k}: {accuracies_raw[best_k]:.4f}")
    print(f"Final Test Accuracy @ k={best_k}: {test_accuracy:.4f}")

    # Plot tuning results
    plt.figure(figsize=(8, 5))
    plt.plot(k_values, [accuracies_raw[k] for k in k_values], marker='o', linestyle='-', color='red')
    plt.title('Raw Pixels k-NN Accuracy vs. k Value (Validation Set)')
    plt.xlabel('k (Number of Neighbors)')
    plt.ylabel('Validation Accuracy')
    plt.xticks(k_values)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.show()

    # Visualize neighbors for index 10
    visualize_nearest_neighbors_raw(X_train, y_train_flat, X_val, y_val_flat, val_idx=10, classes=classes, k=5)
    
if __name__ == '__main__':
    # Load data and run k-NN
    data = load_and_preprocess_cifar10()
    run_knn_raw_pixels(data)