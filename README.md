# Mobilint Model Exporter

<p align="center">
  <a href="https://www.mobilint.com/">
    <img src="https://raw.githubusercontent.com/mobilint/.github/main/assets/Mobilint_Logo_Primary.png" alt="Mobilint" width="60%">
  </a>
</p>

**English** · [한국어](README.KR.md)

Mobilint Model Exporter is a lightweight version of the model parser in **qbcompiler**. It parses PyTorch, TensorFlow, and Keras models as well as ONNX and TFLite files, then saves each model in the `.mblt` format. You do not need a Mobilint NPU or a separate `qbcompiler` installation.

The `.mblt` format stores Mobilint’s high-level intermediate representation (IR). Each file contains the optimized graph structure and model weights before compression.

> [!NOTE]
> Use it with pretrained classification models provided by each framework, such as ResNet, MobileNet, and DenseNet. Models such as LLMs and object detectors are not supported. Use the full [qbcompiler](https://github.com/mobilint/mblt-sdk-tutorial/blob/master/compilation/_guides/00_about_compilation_pipeline.md) for them.

## Installation

You need Linux x86-64 and CPython 3.10. Clone the repository and install it together with the framework of the model you want to parse.

```bash
git clone https://github.com/mobilint/mblt-exporter.git
cd mblt-exporter
pip install .
pip install torch==2.7.1 torchvision==0.22.1
```

For models other than PyTorch, install `tensorflow` (also for Keras), `onnx`, or `tflite` instead of the last line. We recommend the tested versions below over the latest ones.

| Environment | Tested versions |
| --- | --- |
| Common | Ubuntu 22.04.5 LTS Docker, CPython 3.10.12, `numpy` 1.26.0 |
| PyTorch | `torch` 2.7.1, `torchvision` 0.22.1 |
| TensorFlow, Keras | `tensorflow` 2.17.0, `keras` 3.12.0 |
| ONNX | `onnx` 1.16.2 |
| TFLite | `tflite` 2.18.0 |

## Quick start

Convert ResNet-50 from Torchvision and save it as `outputs/resnet50.mblt`. The first run downloads the pretrained weights.

```bash
cd examples/resnet50
python export_mblt.py -o outputs/resnet50.mblt
```

Open the file in [Mobilint Netron](https://netron.mobilint.com/) to inspect the graph and weight dimensions.

![ResNet-50 graph in Mobilint Netron](assets/resnet50-netron.png)

## Convert your own model

Pass your own PyTorch model as an `nn.Module` object and specify its input size.

```python
from torchvision.models import mobilenet_v2
from mblt_exporter import export_mblt

model = mobilenet_v2(weights="DEFAULT")  # Replace with your own model
export_mblt(model, "outputs/mobilenet_v2.mblt", input_shape=(1, 3, 224, 224))
```

You can convert ONNX, Keras, and TFLite files or a TensorFlow SavedModel folder from the command line.

```bash
python -m mblt_exporter model.onnx -o model.mblt
```

If the model does not define its input size, specify it as in `--input-shape 1 3 224 224`.

## Examples by framework

Prepare the ResNet-50 models in `examples/resnet50/`. This step requires both PyTorch and TensorFlow. For the ONNX example, provide `models/resnet50.onnx` separately.

```bash
python prepare_models.py
```

Run the command for your framework. The `.mblt` file is saved in `outputs/`.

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

## Supported devices

| Device family | Supported devices |
| --- | --- |
| [ARIES](https://www.mobilint.com/products/aries) | `aries-rb` (default), `aries-rc` |
| [REGULUS](https://www.mobilint.com/products/regulus) | `regulus-ra`, `regulus-rb`, `regulus-rb-usb`, `regulus-rc` |

Set the target with `--target-device` on the command line or `target_device` in Python. The target determines which operations are included in the exported graph.

```bash
python export_mblt.py --target-device aries-rc -o outputs/resnet50_aries_rc.mblt
```

## Resources

To compile `.mblt` files into `.mxq` files and run them on an NPU, get [Mobilint SDK qb](https://www.mobilint.com/products/sdk-qb) from the [Download Center](https://dl.mobilint.com/). See the [compiler](https://github.com/mobilint/mblt-sdk-tutorial/blob/master/compilation/README.md) and [runtime](https://github.com/mobilint/mblt-sdk-tutorial/blob/master/runtime/README.md) tutorials for device setup and inference.

## License

Mobilint Model Exporter is proprietary to Mobilint, Inc. See [LICENSE](LICENSE) for the terms of use and [NOTICE](src/mblt_exporter/_mblt/NOTICE.md) for third-party licenses.
