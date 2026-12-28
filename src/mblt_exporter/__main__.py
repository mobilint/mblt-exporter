import argparse

from . import DEFAULT_TARGET_DEVICE, SUPPORTED_TARGET_DEVICES, export_mblt


def main():
    parser = argparse.ArgumentParser(
        prog="python -m mblt_exporter",
        description="이미지 분류 모델에서 대상 장치가 지원하는 가장 큰 구간을 .mblt 파일로 저장합니다.",
    )
    parser.add_argument(
        "model", help="Torchvision 체크포인트, ONNX, Keras, TensorFlow SavedModel·GraphDef 또는 TFLite 경로"
    )
    parser.add_argument("-o", "--output", dest="output_path", help="저장할 .mblt 파일 경로")
    parser.add_argument(
        "--input-shape",
        type=int,
        nargs=4,
        metavar="DIM",
        help="배치를 포함한 입력 크기. 이미지 크기를 알 수 없을 때 지정합니다.",
    )
    parser.add_argument(
        "--target-device",
        choices=SUPPORTED_TARGET_DEVICES,
        default=DEFAULT_TARGET_DEVICE,
        help="대상 장치 (기본값 %(default)s)",
    )
    args = parser.parse_args()
    print(export_mblt(**vars(args)))


if __name__ == "__main__":
    main()
