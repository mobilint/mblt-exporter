"""경로 하나를 주면 해당 파일을, 생략하면 Torchvision 모델 객체를 .mblt 파일로 내보냅니다."""

import argparse
from pathlib import Path

from mblt_exporter import DEFAULT_TARGET_DEVICE, SUPPORTED_TARGET_DEVICES, export_mblt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, nargs="?", help="모델 파일 또는 SavedModel 폴더")
    parser.add_argument("-o", "--output", type=Path, help="저장할 .mblt 경로")
    parser.add_argument("--input-shape", type=int, nargs=4, metavar="DIM", help="배치 포함 입력 크기")
    parser.add_argument(
        "--target-device",
        choices=SUPPORTED_TARGET_DEVICES,
        default=DEFAULT_TARGET_DEVICE,
        help="대상 장치 (기본값 %(default)s)",
    )
    args = parser.parse_args()

    model, input_shape = args.model, args.input_shape
    if model is None:
        from torchvision.models import ResNet50_Weights, resnet50

        model = resnet50(weights=ResNet50_Weights.DEFAULT)
        # PyTorch 모델에는 입력 크기가 없으므로 직접 지정합니다.
        input_shape = input_shape or (1, 3, 224, 224)

    path = export_mblt(model, args.output, input_shape=input_shape, target_device=args.target_device)
    print(path)


if __name__ == "__main__":
    main()
