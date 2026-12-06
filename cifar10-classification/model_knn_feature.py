from sklearn.neighbors import KNeighborsClassifier
import time
from dataset_cifar10 import load_and_preprocess_cifar10
from features import extract_all_features

# Run k-NN classification on various extracted features (HOG, Color Hist, Fused)
def run_feature_knn(data):
    # Unpack data and extract features
    X_train, X_val, X_test, _, _, y_train_flat, y_val_flat, y_test_flat, _ = data
    feature_data = extract_all_features(X_train, X_val, X_test)
    
    # Define feature sets to compare
    feature_sets = {
        "HOG Feature": feature_data['hog'],
        "Color Hist Feature": feature_data['color_hist'],
        "Fused Feature (HOG+CH)": feature_data['fused']
    }
    
    k_value = 5
    results_knn_feature = {}

    print(f"\nFeature k-NN Comparison (k={k_value})")
    # Loop through each feature set
    for name, (X_tr, X_val, X_te) in feature_sets.items():
        start_time = time.time()
        
        # Train k-NN model
        knn = KNeighborsClassifier(n_neighbors=k_value, n_jobs=-1) 
        knn.fit(X_tr, y_train_flat)
        
        # Evaluate performance
        val_acc = knn.score(X_val, y_val_flat)
        test_acc = knn.score(X_te, y_test_flat)
        
        # Store results
        results_knn_feature[name] = {"Validation Accuracy": val_acc, "Test Accuracy": test_acc}
        
        print(f"| {name} | Val Acc: {val_acc:.4f} | Test Acc: {test_acc:.4f} | Time: {time.time() - start_time:.2f}s |")
    
    # Print comparison table
    print("\nFeature k-NN Comparison Table")
    print("| Feature | Validation Accuracy | Final Test Accuracy |")
    print("|-----------------------------------------------------|")
    for name, res in results_knn_feature.items():
        print(f"| {name} | {res['Validation Accuracy']:.4f} | {res['Test Accuracy']:.4f} |")

if __name__ == '__main__':
    # Load data and run feature-based k-NN
    data = load_and_preprocess_cifar10()
    run_feature_knn(data)