# 👁 Computer Vision Experiments

Three sets of experiments: image classification, feature matching, and a CNN written in NumPy.

<p align="center"><img src="images/found-box.png" width="760" alt="A cookie box on the left is found in a cluttered scene on the right. Green lines join matching points and a green frame marks the box"></p>

<p align="center"><sub>Real output of <code>partD_homography.py</code> on the two included images.</sub></p>

## 🖼 CIFAR-10: do better features help?

Yes, but it depends on the classifier.

<img src="images/cifar10-accuracy.svg" width="100%" alt="Test accuracy of k-NN and logistic regression. Raw pixels 33.95% and 39.99%, HOG 49.52% and 53.87%, color histogram 29.76% and 26.98%, HOG with color histogram 40.49% and 56.26%">

HOG describes edges and shapes, and the histogram describes colors. Combining features worked best for logistic regression, but HOG alone was better for k-NN. The numbers come from my course report: [one-page summary (PDF, Korean)](cifar10-classification/CIFAR10_Experiment.pdf).

Install TensorFlow (only for loading the data), NumPy, scikit-learn, scikit-image and Matplotlib. The first run downloads CIFAR-10.

```bash
cd cifar10-classification
python knn_raw.py
python model_knn_feature.py
python model_logreg.py
```

## 🔗 Feature matching

How many points survive on the included images, with the ratio test at 0.75:

| | Points in the box image | Good matches in the scene |
|---|---|---|
| SIFT | 501 | **47** |
| ORB | 453 | 25 |

[These OpenCV scripts](feature-matching/) find corners with SSD, Harris and Shi–Tomasi, match images with SIFT and ORB, and estimate a homography. They need OpenCV and NumPy.

```bash
cd feature-matching
python partA1_ssd.py   # one image: partA1, partA2, partB1, partB2
python partC_1.py   # two images: partC_1, partC_2, partC_3, partD_homography
python partD_homography.py   # find the box, as in the picture above
```

Without arguments, they use the included `box.png` and `box_in_scene.png`. Results go to `output/`.

The included `PartC1_match_*.png` files were made from my own photos, which are not in this repository. Running `partC_1.py` overwrites them.

### 📷 Find your own object

Take one photo of a flat object, such as a book cover, and one of a scene that contains it:

```bash
python partD_homography.py my_book.jpg my_desk.jpg
```

- Choose an object with **lots of print or detail**. The script needs more than 10 good matches.
- On Windows, use **English letters** in the file path. OpenCV may not open other names.
- Press any key to close the result window. The picture is saved as `output/PartD_recognition_result.png`.

## 🧠 CNN from scratch

<img src="images/numpy-cnn.svg" width="100%" alt="A 28 by 28 image passes through convolution with 8 filters, max pooling, convolution with 16 filters, max pooling, a linear layer with 64 outputs and a linear layer with 10 outputs">

[The CNN code](cnn-from-scratch/) builds convolution, pooling and backpropagation in NumPy. A separate PyTorch script trains on MNIST and CIFAR-10. You need NumPy, Matplotlib, PyTorch and torchvision.

```bash
cd cnn-from-scratch
python numpy_cnn_mnist.py
python train_pytorch_cnn.py --dataset mnist      # or cifar10
```

- The NumPy script tries nine settings on **random data** shaped like MNIST, so its accuracy says nothing about real performance.
- The PyTorch script tests on the first 600 images by default. Add `--test_subset 0` to use them all.
