import numpy as np
import matplotlib.pyplot as plt
import time 

# --- 1. CNN Core Components (Classes) ---

class Conv2D:
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding='same'):
        # Initialize conv layer parameters
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding_val = kernel_size // 2 if padding == 'same' else 0
        # Weight initialization
        limit = np.sqrt(2. / (in_channels * kernel_size * kernel_size))
        self.W = np.random.randn(out_channels, in_channels, kernel_size, kernel_size) * limit
        self.b = np.zeros(out_channels)
        self.dW = None
        self.db = None
        self.cache = None

    def forward(self, X):
        # Perform convolution (naive loops)
        N, C_in, H, W = X.shape
        K, P, S = self.kernel_size, self.padding_val, self.stride
        X_padded = np.pad(X, ((0,0), (0,0), (P,P), (P,P)), mode='constant')
        H_out = (X_padded.shape[2] - K) // S + 1
        W_out = (X_padded.shape[3] - K) // S + 1
        Y = np.zeros((N, self.out_channels, H_out, W_out))

        # Sliding window convolution
        for n in range(N):
            for c_out in range(self.out_channels):
                for h in range(H_out):
                    for w in range(W_out):
                        h_start, h_end = h * S, h * S + K
                        w_start, w_end = w * S, w * S + K
                        X_slice = X_padded[n, :, h_start:h_end, w_start:w_end]
                        Y[n, c_out, h, w] = np.sum(X_slice * self.W[c_out]) + self.b[c_out]
        
        self.cache = (X, X_padded)
        return Y

    def backward(self, dY):
        # Backprop through convolution
        X, X_padded = self.cache
        N, C_in, H, W = X.shape
        C_out, _, K, _ = self.W.shape
        S, P = self.stride, self.padding_val
        
        dX_padded = np.zeros_like(X_padded)
        self.dW = np.zeros_like(self.W)
        self.db = np.sum(dY, axis=(0, 2, 3))

        # Compute gradients
        for n in range(N):
            for c_out in range(C_out):
                for h in range(dY.shape[2]):
                    for w in range(dY.shape[3]):
                        h_start, h_end = h * S, h * S + K
                        w_start, w_end = w * S, w * S + K
                        X_slice = X_padded[n, :, h_start:h_end, w_start:w_end]
                        self.dW[c_out] += X_slice * dY[n, c_out, h, w]
                        dX_padded[n, :, h_start:h_end, w_start:w_end] += self.W[c_out] * dY[n, c_out, h, w]

        # Remove padding
        if P > 0:
            dX = dX_padded[:, :, P:-P, P:-P]
        else:
            dX = dX_padded
            
        return dX
    

class ReLU:
    # ReLU activation
    def __init__(self):
        self.cache = None
    def forward(self, X):
        self.cache = X
        return np.maximum(0, X)
    def backward(self, dY):
        X = self.cache
        dX = dY.copy()
        dX[X <= 0] = 0
        return dX


class Tanh: 
    # Tanh activation
    def __init__(self):
        self.cache = None
    def forward(self, X):
        Y = np.tanh(X)
        self.cache = Y
        return Y
    def backward(self, dY):
        Y = self.cache
        return dY * (1 - Y**2)


class MaxPool2D:
    # Max pooling layer
    def __init__(self, kernel_size=2, stride=2):
        self.kernel_size = kernel_size
        self.stride = stride
        self.cache = None

    def forward(self, X):
        # Downsample by taking max value
        N, C, H, W = X.shape
        K, S = self.kernel_size, self.stride
        H_out = (H - K) // S + 1
        W_out = (W - K) // S + 1
        Y = np.zeros((N, C, H_out, W_out))
        max_indices = np.zeros((N, C, H_out, W_out, 2), dtype=int)

        for n in range(N):
            for c in range(C):
                for h in range(H_out):
                    for w in range(W_out):
                        h_start, h_end = h * S, h * S + K
                        w_start, w_end = w * S, w * S + K
                        X_slice = X[n, c, h_start:h_end, w_start:w_end]
                        max_val = np.max(X_slice)
                        Y[n, c, h, w] = max_val
                        mask = (X_slice == max_val)
                        max_indices[n, c, h, w] = np.argwhere(mask)[0] + [h_start, w_start]

        self.cache = (X.shape, max_indices)
        return Y

    def backward(self, dY):
        # Only pass gradient to the max location
        X_shape, max_indices = self.cache
        dX = np.zeros(X_shape)

        for n in range(dY.shape[0]):
            for c in range(dY.shape[1]):
                for h in range(dY.shape[2]):
                    for w in range(dY.shape[3]):
                        max_h, max_w = max_indices[n, c, h, w]
                        dX[n, c, max_h, max_w] += dY[n, c, h, w]
                        
        return dX
    

class Flatten:
    # Flatten NCHW → (N, features)
    def __init__(self):
        self.input_shape = None
    def forward(self, X):
        self.input_shape = X.shape
        return X.reshape(X.shape[0], -1)
    def backward(self, dY):
        return dY.reshape(self.input_shape)


class Linear:
    # Fully connected layer
    def __init__(self, in_features, out_features):
        limit = np.sqrt(2. / in_features)
        self.W = np.random.randn(out_features, in_features) * limit
        self.b = np.zeros(out_features)
        self.cache = None

    def forward(self, X):
        self.cache = X
        return X @ self.W.T + self.b

    def backward(self, dY):
        X = self.cache
        self.dW = dY.T @ X
        self.db = np.sum(dY, axis=0)
        return dY @ self.W


class SoftmaxCrossEntropyLoss:
    # Softmax + cross entropy
    def __init__(self):
        self.cache = None
        
    def forward(self, logits, Y_true):
        # Compute probability
        logits_max = np.max(logits, axis=1, keepdims=True)
        exp_logits = np.exp(logits - logits_max)
        probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)

        # One-hot encoding
        if Y_true.ndim == 1:
            N, C = logits.shape
            Y_one_hot = np.zeros((N, C))
            Y_one_hot[np.arange(N), Y_true] = 1
        else:
            Y_one_hot = Y_true

        loss = -np.sum(Y_one_hot * np.log(probs + 1e-9)) / logits.shape[0]
        self.cache = (probs, Y_one_hot, logits.shape[0])
        return loss

    def backward(self):
        # Gradient of softmax+CE
        probs, Y_one_hot, N = self.cache
        return (probs - Y_one_hot) / N


class SGD:
    # Simple SGD optimizer
    def __init__(self, layers, lr=1e-2, weight_decay=1e-4):
        self.layers = [layer for layer in layers if hasattr(layer, 'W')]
        self.lr = lr
        self.weight_decay = weight_decay

    def step(self):
        # Apply gradient update
        for layer in self.layers:
            layer.W -= self.lr * (layer.dW + self.weight_decay * layer.W)
            layer.b -= self.lr * layer.db


# --- 2. Flexible Model & Training Loop ---

class SmallCNN:
    # Simple CNN architecture
    def __init__(self, c1=8, c2=16, k_size=3, num_pool=2, activation='ReLU'):
        
        Act = Tanh if activation == 'Tanh' else ReLU
        self.layers = []
        
        # Block 1
        self.layers.extend([
            Conv2D(1, c1, k_size, padding='same'), Act()
        ])
        if num_pool >= 1:
            self.layers.append(MaxPool2D(2))
        
        # Block 2
        self.layers.extend([
            Conv2D(c1, c2, k_size, padding='same'), Act()
        ])
        if num_pool == 2:
            self.layers.append(MaxPool2D(2))
        
        # Compute final size
        final_h = 28 // (2 ** num_pool)
        
        # Classifier head
        self.layers.extend([
            Flatten(),
            Linear(c2 * final_h * final_h, 64), ReLU(),
            Linear(64, 10)
        ])
        
        self.loss_fn = SoftmaxCrossEntropyLoss()
        
    def forward(self, X):
        # Forward pass through layers
        for layer in self.layers:
            X = layer.forward(X)
        return X

    def backward(self, dL):
        # Backward pass through layers
        for layer in reversed(self.layers):
            dL = layer.backward(dL)
        return dL
    
    def train_step(self, X_batch, Y_batch, optimizer):
        # One training step
        logits = self.forward(X_batch)
        loss = self.loss_fn.forward(logits, Y_batch)
        dL = self.loss_fn.backward()
        self.backward(dL)
        optimizer.step()
        preds = np.argmax(logits, axis=1)
        acc = np.mean(preds == Y_batch)
        return loss, acc


def evaluate_numpy_cnn(model, X_test, Y_test):
    # Evaluate on test set
    logits = model.forward(X_test)
    test_loss = SoftmaxCrossEntropyLoss().forward(logits, Y_test)
    preds = np.argmax(logits, axis=1)
    test_acc = np.mean(preds == Y_test)
    return test_loss, test_acc


def run_experiment(exp, X_train, Y_train, X_test, Y_test, epochs=8, batch_size=64, seed=42):
    # Run one experiment
    np.random.seed(seed)
    
    model = SmallCNN(
        c1=exp['c1'], c2=exp['c2'], k_size=exp['k_size'],
        num_pool=exp['num_pool'], activation=exp['activation']
    )
    optimizer = SGD(model.layers, lr=exp['lr'], weight_decay=exp['wd'])
    
    N = X_train.shape[0]
    history = {'train_loss':[], 'train_acc':[], 'test_loss':[], 'test_acc':[]}
    
    print(f"\n--- Running Experiment: {exp['name']} ---")
    
    for epoch in range(1, epochs+1):
        t0 = time.time()

        # Shuffle data
        perm = np.random.permutation(N)
        X_shuf, Y_shuf = X_train[perm], Y_train[perm]
        
        total_loss, total_correct = 0.0, 0
        
        # Mini-batch training
        for i in range(0, N, batch_size):
            X_b, Y_b = X_shuf[i:i+batch_size], Y_shuf[i:i+batch_size]
            loss, acc = model.train_step(X_b, Y_b, optimizer)
            total_loss += loss * X_b.shape[0]
            total_correct += int(round(acc * X_b.shape[0]))

        train_loss = total_loss / N
        train_acc = total_correct / N

        # Test evaluation
        test_loss, test_acc = evaluate_numpy_cnn(model, X_test, Y_test)

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['test_loss'].append(test_loss)
        history['test_acc'].append(test_acc)

        print(f"Epoch {epoch:02d} | "
              f"train_loss {train_loss:.4f} acc {train_acc:.3f} | "
              f"test_loss {test_loss:.4f} acc {test_acc:.3f} | "
              f"{time.time()-t0:.1f}s")

    print(f"Final Test Accuracy: {test_acc:.3f}")
    return exp['name'], history


# --- 3. Mock Data Loading (used because MNIST download blocked) ---

def load_data(n_samples=600, n_test_samples=600, seed=42):
    # Create random data (to avoid network issues)
    print("Using mock random data (no MNIST).")
    np.random.seed(seed)
    X_train = np.random.rand(n_samples, 1, 28, 28).astype(np.float32)
    Y_train = np.random.randint(0, 10, size=n_samples)
    X_test = np.random.rand(n_test_samples, 1, 28, 28).astype(np.float32)
    Y_test = np.random.randint(0, 10, size=n_test_samples)
    return X_train, Y_train, X_test, Y_test


# --- 4. Plotting ---

def plot_results(results):
    # Plot loss and accuracy curves
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    epochs = range(1, len(results[0][1]['test_loss']) + 1)
    
    axes[0].set_title("Test Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    for name, hist in results:
        axes[0].plot(epochs, hist['test_loss'], label=name)
    axes[0].legend()

    axes[1].set_title("Test Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    for name, hist in results:
        axes[1].plot(epochs, hist['test_acc'], label=name)
    axes[1].legend()
    
    plt.tight_layout()
    plt.show()


# --- 5. Main Execution ---

if __name__ == "__main__":
    EPOCHS = 8
    SEED = 42
    BATCH_SIZE = 64

    # Load mock data
    X_train, Y_train, X_test, Y_test = load_data(seed=SEED)

    # Experiment settings
    experiments = [
        {"name": "1. Baseline", "lr": 0.01, "c1": 8, "c2": 16, "k_size": 3, "num_pool": 2, "wd": 1e-4, "activation": 'ReLU'},
        {"name": "2. More Filters (16/32)", "lr": 0.01, "c1": 16, "c2": 32, "k_size": 3, "num_pool": 2, "wd": 1e-4, "activation": 'ReLU'},
        {"name": "3. Large Kernel (5)", "lr": 0.01, "c1": 8, "c2": 16, "k_size": 5, "num_pool": 2, "wd": 1e-4, "activation": 'ReLU'},
        {"name": "4. No MaxPool", "lr": 0.01, "c1": 8, "c2": 16, "k_size": 3, "num_pool": 0, "wd": 1e-4, "activation": 'ReLU'},
        {"name": "5. One MaxPool", "lr": 0.01, "c1": 8, "c2": 16, "k_size": 3, "num_pool": 1, "wd": 1e-4, "activation": 'ReLU'},
        {"name": "6. Lower LR (0.001)", "lr": 0.001, "c1": 8, "c2": 16, "k_size": 3, "num_pool": 2, "wd": 1e-4, "activation": 'ReLU'},
        {"name": "7. Strong WD", "lr": 0.01, "c1": 8, "c2": 16, "k_size": 3, "num_pool": 2, "wd": 1e-3, "activation": 'ReLU'},
        {"name": "8. No WD", "lr": 0.01, "c1": 8, "c2": 16, "k_size": 3, "num_pool": 2, "wd": 0.0, "activation": 'ReLU'},
        {"name": "9. Tanh Activation", "lr": 0.01, "c1": 8, "c2": 16, "k_size": 3, "num_pool": 2, "wd": 1e-4, "activation": 'Tanh'},
    ]

    # Run all experiments
    results = []
    for exp in experiments:
        name, history = run_experiment(exp, X_train, Y_train, X_test, Y_test,
                                       epochs=EPOCHS, batch_size=BATCH_SIZE, seed=SEED)
        results.append((name, history))

    # Plot results
    plot_results(results)
