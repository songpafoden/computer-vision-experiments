from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt
import numpy as np
import time
from dataset_cifar10 import load_and_preprocess_cifar10 
from features import extract_all_features

# Function to visualize the learned weight matrix (as class templates)
def visualize_weights(W, classes, image_shape=(32, 32, 3)):
    
    fig, axes = plt.subplots(2, 5, figsize=(12, 5))
    axes = axes.ravel()

    # Loop through each class's weight vector
    for i in range(10):
        # Reshape weight vector to image shape and normalize for display
        weight_template = W[i].reshape(image_shape).copy() 
        weight_template = (weight_template - np.min(weight_template)) / (np.max(weight_template) - np.min(weight_template) + 1e-6)
        
        # Plot the weight template
        axes[i].imshow(weight_template)
        axes[i].set_title(f"{i}: {classes[i]}", fontsize=10) 
        axes[i].axis('off')

    fig.suptitle("Learned Weight Matrix (Raw Pixels + Logistic Regression)", fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.show()


# Main function to run Logistic Regression on Raw Pixels and Extracted Features
def run_logistic_regression(data):
    # Unpack data
    X_train, X_val, X_test, _, _, y_train_flat, y_val_flat, y_test_flat, classes = data
    
    print("\nRaw Pixels + Logistic Regression Start")
    # Flatten raw images
    X_train_flat = X_train.reshape(X_train.shape[0], -1) 
    X_val_flat = X_val.reshape(X_val.shape[0], -1) 
    X_test_flat = X_test.reshape(X_test.shape[0], -1) 

    # Train LR on raw pixels
    logreg_raw = LogisticRegression(C=0.1, solver='lbfgs', multi_class='multinomial', max_iter=1000, n_jobs=-1, random_state=42)
    logreg_raw.fit(X_train_flat, y_train_flat)

    # Evaluate raw pixel model
    val_accuracy_lr_raw = logreg_raw.score(X_val_flat, y_val_flat)
    test_accuracy_lr_raw = logreg_raw.score(X_test_flat, y_test_flat)

    print(f"Validation Accuracy (Raw Pixels + LR): {val_accuracy_lr_raw:.4f}")
    print(f"Final Test Accuracy (Raw Pixels + LR): {test_accuracy_lr_raw:.4f}")
    # Visualize learned weights
    visualize_weights(logreg_raw.coef_, classes)
    print("Raw Pixels + Logistic Regression End")
    
    print("\nFeature + Logistic Regression Start")
    # Extract features (HOG, Color Hist, Fused)
    feature_data = extract_all_features(X_train, X_val, X_test)
    
    feature_sets = {
        "HOG Feature": feature_data['hog'],
        "Color Hist Feature": feature_data['color_hist'],
        "Fused Feature (HOG+CH)": feature_data['fused']
    }
    
    results_lr_feature = {}
    # Loop through feature sets
    for name, (X_tr, X_val, X_te) in feature_sets.items():
        start_time = time.time()
        # Define pipeline: Scaling + Logistic Regression
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('logreg', LogisticRegression(C=1.0, solver='lbfgs', multi_class='multinomial', max_iter=1000, n_jobs=-1, random_state=42))
        ])
        
        # Train and evaluate feature model
        pipeline.fit(X_tr, y_train_flat)
        val_acc = pipeline.score(X_val, y_val_flat)
        test_acc = pipeline.score(X_te, y_test_flat)
        
        results_lr_feature[name] = {"Validation Accuracy": val_acc, "Test Accuracy": test_acc}
        print(f"| {name} | Val Acc: {val_acc:.4f} | Test Acc: {test_acc:.4f} | Time: {time.time() - start_time:.2f}s |")
    
    # Print comparison table
    print("\nFeature Logistic Regression Comparison Table")
    print("| Feature | Validation Accuracy | Final Test Accuracy |")
    print("|-----------------------------------------------------|")
    for name, res in results_lr_feature.items():
        print(f"| {name} | {res['Validation Accuracy']:.4f} | {res['Test Accuracy']:.4f} |")
    print("--- Feature + Logistic Regression End ---")

if __name__ == '__main__':
    # Load data and run all LR models
    data = load_and_preprocess_cifar10()
    run_logistic_regression(data)