# Mobilint Model Exporter

<p align="center">
  <a href="https://www.mobilint.com/">
    <img src="https://raw.githubusercontent.com/mobilint/.github/main/assets/Mobilint_Logo_Primary.png" alt="Mobilint" width="60%">
  </a>
</p>

[English](README.md) · **한국어**

Mobilint Model Exporter는 **qbcompiler**의 모델 파싱 기능을 간소화한 경량 버전입니다. PyTorch, TensorFlow, Keras 모델과 ONNX, TFLite 파일을 파싱해 `.mblt` 파일을 생성합니다. Mobilint NPU나 별도의 `qbcompiler` 설치는 필요하지 않습니다.

`.mblt`는 Mobilint의 고수준 중간 표현(IR)을 저장하는 파일 형식입니다. 이 파일에는 경량화 전 최적화된 그래프 구조와 가중치가 담깁니다.

> [!NOTE]
> 각 프레임워크에서 제공하는 ResNet, MobileNet, DenseNet 같은 사전 학습된 분류 모델에 사용할 수 있습니다. LLM, 객체 탐지 모델 같은 모델은 지원하지 않으니 [정식 qbcompiler](https://github.com/mobilint/mblt-sdk-tutorial/blob/master/compilation/_guides/00_about_compilation_pipeline.KR.md)를 사용해 주세요.

## 설치

Linux x86-64와 CPython 3.10이 필요합니다. 저장소를 내려받은 뒤 파싱할 모델의 프레임워크와 함께 설치하세요.

```bash
git clone https://github.com/mobilint/mblt-exporter.git
cd mblt-exporter
pip install .
pip install torch==2.7.1 torchvision==0.22.1
```

PyTorch가 아닌 모델은 마지막 줄 대신 `tensorflow`(Keras 포함), `onnx`, `tflite` 중 필요한 것을 설치합니다. 최신 버전보다 아래의 테스트한 버전을 권장합니다.

| 구분 | 테스트한 버전 |
| --- | --- |
| 공통 | Ubuntu 22.04.5 LTS Docker, CPython 3.10.12, `numpy` 1.26.0 |
| PyTorch | `torch` 2.7.1, `torchvision` 0.22.1 |
| TensorFlow, Keras | `tensorflow` 2.17.0, `keras` 3.12.0 |
| ONNX | `onnx` 1.16.2 |
| TFLite | `tflite` 2.18.0 |

## 빠른 시작

Torchvision의 ResNet-50을 변환해 `outputs/resnet50.mblt`를 만듭니다. 처음 실행할 때 사전 학습된 가중치를 내려받습니다.

```bash
cd examples/resnet50
python export_mblt.py -o outputs/resnet50.mblt
```

생성된 파일을 [Mobilint Netron](https://netron.mobilint.com/)에서 열면 그래프와 가중치 크기를 확인할 수 있습니다.

![Mobilint Netron에서 연 ResNet-50 그래프](assets/resnet50-netron.png)

## 내 모델 변환하기

직접 만든 PyTorch 모델은 `nn.Module` 객체로 전달하고 입력 크기를 지정합니다.

```python
from torchvision.models import mobilenet_v2
from mblt_exporter import export_mblt

model = mobilenet_v2(weights="DEFAULT")  # Replace with your own model
export_mblt(model, "outputs/mobilenet_v2.mblt", input_shape=(1, 3, 224, 224))
```

ONNX, Keras, TFLite 파일과 TensorFlow SavedModel 폴더는 명령줄에서 변환할 수 있습니다.

```bash
python -m mblt_exporter model.onnx -o model.mblt
```

입력 크기가 정해지지 않은 모델은 `--input-shape 1 3 224 224`처럼 크기를 함께 지정하세요.

## 프레임워크별 예제

`examples/resnet50/`에서 ResNet-50 모델을 준비합니다. PyTorch와 TensorFlow가 모두 필요하며, ONNX 예제에 사용할 `models/resnet50.onnx`는 별도로 준비하세요.

```bash
python prepare_models.py
```

원하는 프레임워크의 명령을 실행하면 `outputs/`에 `.mblt` 파일이 저장됩니다.

```bash
# PyTorch
python export_mblt.py models/resnet50.pth -o outputs/resnet50_torch.mblt

# Keras
python export_mblt.py models/resnet50.keras -o outputs/resnet50_keras.mblt

# TensorFlow
python export_mblt.py models/saved_model -o outputs/resnet50_tensorflow.mblt

# TFLite
python export_mblt.py models/resnet50.tflite -o outputs/resnet50_tflite.mblt

# ONNX
python export_mblt.py models/resnet50.onnx -o outputs/resnet50_onnx.mblt
```

## 지원 디바이스

| 제품군 | 지원 디바이스 |
| --- | --- |
| [ARIES](https://www.mobilint.com/products/aries) | `aries-rb` (기본값), `aries-rc` |
| [REGULUS](https://www.mobilint.com/products/regulus) | `regulus-ra`, `regulus-rb`, `regulus-rb-usb`, `regulus-rc` |

명령줄에서는 `--target-device`로, Python에서는 `target_device`로 대상 디바이스를 지정합니다. 대상 디바이스에 따라 저장되는 그래프 구간이 달라질 수 있습니다.

```bash
python export_mblt.py --target-device aries-rc -o outputs/resnet50_aries_rc.mblt
```

## 참고 자료

`.mblt`를 `.mxq`로 컴파일하고 NPU에서 실행하려면 [다운로드 센터](https://dl.mobilint.com/)에서 [Mobilint SDK qb](https://www.mobilint.com/products/sdk-qb)를 받으세요. 디바이스 설정과 추론 방법은 [컴파일러](https://github.com/mobilint/mblt-sdk-tutorial/blob/master/compilation/README.KR.md)와 [런타임](https://github.com/mobilint/mblt-sdk-tutorial/blob/master/runtime/README.KR.md) 튜토리얼을 참고하세요.

## 라이선스

Mobilint Model Exporter는 Mobilint, Inc.의 독점 소프트웨어입니다. 이용 조건은 [LICENSE](LICENSE), 서드파티 라이선스는 [NOTICE](src/mblt_exporter/_mblt/NOTICE.md)에서 확인할 수 있습니다.
