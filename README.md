# 👁 Computer Vision Experiments

Three sets of experiments: image classification, feature matching, and a CNN written in NumPy.

## 🖼 CIFAR-10: do better features help?

Yes, but it depends on the classifier. Test accuracy:

| Input | k-NN (k = 5) | Logistic regression |
|---|---|---|
| Raw pixels | 33.95% | 39.99% |
| HOG | **49.52%** | 53.87% |
| Color histogram | 29.76% | 26.98% |
| HOG + color histogram | 40.49% | **56.26%** |

Combining features worked best for logistic regression, but HOG alone was better for k-NN. The numbers come from my course report: [one-page summary (PDF, Korean)](cifar10-classification/CIFAR10_Experiment.pdf).

Install TensorFlow (only for loading the data), NumPy, scikit-learn, scikit-image and Matplotlib. The first run downloads CIFAR-10.

```bash
cd cifar10-classification
python knn_raw.py
python model_knn_feature.py
python model_logreg.py
```

## 🔗 Feature matching

[These OpenCV scripts](feature-matching/) find corners with SSD, Harris and Shi–Tomasi, match images with SIFT and ORB, and estimate a homography. They need OpenCV and NumPy.

```bash
cd feature-matching
python partA1_ssd.py                                  # one image: partA1, partA2, partB1, partB2
python partC_1.py                                     # two images: partC_1, partC_2, partC_3, partD_homography
python partD_homography.py <object image> <scene image>   # your own images
```

Without arguments, they use the included `box.png` and `box_in_scene.png`. Results go to `output/`.

The included `PartC1_match_*.png` files were made from my own photos, which are not in this repository. Running `partC_1.py` overwrites them.

## 🧠 CNN from scratch

[The CNN code](cnn-from-scratch/) builds convolution, pooling and backpropagation in NumPy. A separate PyTorch script trains on MNIST and CIFAR-10. You need NumPy, Matplotlib, PyTorch and torchvision.

```bash
cd cnn-from-scratch
python numpy_cnn_mnist.py
python train_pytorch_cnn.py --dataset mnist      # or cifar10
```

- The NumPy script tries nine settings on **random data** shaped like MNIST, so its accuracy says nothing about real performance.
- The PyTorch script tests on the first 600 images by default. Add `--test_subset 0` to use them all.
