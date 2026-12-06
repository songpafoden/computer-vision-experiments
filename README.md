# Computer Vision Experiments

김대근의 가천대학교 기초 컴퓨터비전 실습 코드와 결과입니다.

## CIFAR-10 분류

원본 픽셀, HOG, 색상 히스토그램, HOG와 색상 히스토그램 결합 특징을 k-NN과 다항 로지스틱 회귀에서 비교했습니다. 원본 픽셀 로지스틱 회귀의 테스트 정확도는 39.99%, 결합 특징은 56.26%였습니다. k-NN에서는 HOG 단독이 49.52%로 결합 특징의 40.49%보다 높았습니다. 수치는 수업 실험 보고서에 기록된 결과입니다.

- [실험 요약 PDF](cifar10-classification/CIFAR10_Experiment.pdf)
- [분류 실험 코드](cifar10-classification/)

TensorFlow(Keras 데이터 로더), NumPy, scikit-learn, scikit-image, Matplotlib을 설치한 뒤 해당 디렉터리에서 `python knn_raw.py`, `python model_knn_feature.py`, `python model_logreg.py`를 각각 실행합니다. 첫 실행 시 Keras가 CIFAR-10 데이터를 내려받습니다.

## 특징점 검출 및 매칭

[OpenCV 실습 코드](feature-matching/)에서 SSD, Harris, Shi–Tomasi로 코너를 검출하고 SIFT·ORB 매칭과 호모그래피를 실험했습니다. OpenCV와 NumPy가 필요합니다.

## CNN 구현

[CNN 실습 코드](cnn-from-scratch/)에서 NumPy로 합성곱, 풀링, 역전파를 구현하고, 별도 PyTorch 스크립트로 MNIST와 CIFAR-10 분류를 실험했습니다. NumPy 구현은 작은 MNIST 샘플로 동작을 확인했습니다.
