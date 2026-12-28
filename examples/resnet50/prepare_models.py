"""예제용 ResNet-50 모델이 없을 때 한 번 실행합니다."""

from pathlib import Path

import torch
from torchvision.models import ResNet50_Weights, resnet50

MODELS = Path(__file__).resolve().parent / "models"
WEIGHTS = MODELS / "resnet50.pth"
KERAS = MODELS / "resnet50.keras"
SAVED_MODEL = MODELS / "saved_model"
TFLITE = MODELS / "resnet50.tflite"


def prepare_models():
    """처음 실행할 때 없는 파일만 생성합니다. 가중치는 각 프레임워크에서 받습니다."""
    import keras
    import tensorflow as tf

    MODELS.mkdir(exist_ok=True)
    if not WEIGHTS.exists():
        model = resnet50(weights=ResNet50_Weights.DEFAULT)
        torch.save(model.state_dict(), WEIGHTS)
    if not KERAS.exists():
        keras.applications.ResNet50(weights="imagenet").save(KERAS)
    if not (SAVED_MODEL / "saved_model.pb").exists():
        model = keras.models.load_model(KERAS, compile=False)
        model.export(SAVED_MODEL, verbose=False)
    if not TFLITE.exists():
        converter = tf.lite.TFLiteConverter.from_saved_model(str(SAVED_MODEL))
        TFLITE.write_bytes(converter.convert())


if __name__ == "__main__":
    prepare_models()
    print(MODELS)
