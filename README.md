# Computer Vision Experiments

## CIFAR-10 분류

원본 픽셀, HOG, 색상 히스토그램, HOG와 색상 히스토그램 결합 특징을 k-NN과 다항 로지스틱 회귀에서 비교했습니다. 원본 픽셀 로지스틱 회귀의 테스트 정확도는 39.99%, 결합 특징은 56.26%였습니다. k-NN에서는 HOG 단독이 49.52%로 결합 특징의 40.49%보다 높았습니다. 수치는 수업 실험 보고서에 기록된 결과입니다.

- [실험 요약 PDF](cifar10-classification/CIFAR10_Experiment.pdf)
- [분류 실험 코드](cifar10-classification/)

TensorFlow(Keras 데이터 로더), NumPy, scikit-learn, scikit-image, Matplotlib을 설치한 뒤 해당 디렉터리에서 `python knn_raw.py`, `python model_knn_feature.py`, `python model_logreg.py`를 각각 실행합니다. 첫 실행 시 Keras가 CIFAR-10 데이터를 내려받습니다.

## 특징점 검출 및 매칭

[OpenCV 실습 코드](feature-matching/)에서 SSD, Harris, Shi–Tomasi로 코너를 검출하고 SIFT·ORB 매칭과 호모그래피를 실험했습니다. OpenCV와 NumPy가 필요합니다.

`feature-matching` 디렉터리에서 실행합니다. 이미지를 지정하지 않으면 저장소에 포함된 `box.png`, `box_in_scene.png`를 사용합니다.

```bash
python partA1_ssd.py                                   # 이미지 1장: partA1, partA2, partB1, partB2
python partC_1.py                                      # 이미지 2장: partC_1, partC_2, partC_3, partD_homography
python partD_homography.py <물체 이미지> <장면 이미지>    # 직접 준비한 이미지 사용
```

결과는 `output/`에 저장됩니다. 저장소에 있는 `PartC1_match_*.png`는 직접 촬영한 사진으로 만든 결과이며, 원본 사진은 포함되어 있지 않습니다. `partC_1.py`를 실행하면 이 파일을 덮어씁니다.

## CNN 구현

[CNN 실습 코드](cnn-from-scratch/)에서 NumPy로 합성곱, 풀링, 역전파를 구현하고, 별도 PyTorch 스크립트로 MNIST와 CIFAR-10 분류를 실험했습니다. 

- `python numpy_cnn_mnist.py`: NumPy 구현을 설정 9가지로 학습합니다. 저장소의 코드는 실제 MNIST 대신 같은 크기(1×28×28)의 무작위 데이터를 사용하므로, 출력되는 정확도는 분류 성능을 뜻하지 않습니다.
- `python train_pytorch_cnn.py --dataset mnist` 또는 `--dataset cifar10`: 첫 실행 시 데이터를 내려받습니다. 기본값은 테스트 데이터 중 앞 600장만 평가하며, `--test_subset 0`을 주면 전체를 평가합니다.

NumPy, Matplotlib, PyTorch, torchvision이 필요합니다.
