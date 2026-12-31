"""TinyImageNetwork: one image in, one smaller image out.

anira runs a model whose tensors are a whole image as one job: one inference over the image, its
output written into a destination of the model's output shape. This model is the smallest
convolutional network that has the shape of an image model: two convolutions without a bias,
the first mixing the colour channels, the second halving the resolution.

- tiny_image_network.onnx: image [1, 3, 32, 32] -> luma [1, 1, 16, 16], both float32.

  luma[0, 0, y, x] = 0.25 * (l(2y, 2x) + l(2y, 2x + 1) + l(2y + 1, 2x) + l(2y + 1, 2x + 1))
  with l(i, j) = 0.25 * image[0, 0, i, j] + 0.5 * image[0, 1, i, j] + 0.25 * image[0, 2, i, j].

Every weight is a power of two, so for pixel values with few significant bits (8-bit values,
0 to 255) every product and every sum is exact in float32, in whatever order a runtime computes
them: an export's output equals the closed form exactly.

The export is run in ONNX Runtime and checked against the closed form with exact equality.
"""

import os

import numpy as np
import onnxruntime as ort
import torch
from torch import nn

MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
os.makedirs(MODEL_DIR, exist_ok=True)

CHANNELS = 3
HEIGHT = 32
WIDTH = 32

# The weights of the colour mix (R, G, B) and of the 2x2 average.
LUMA_WEIGHTS = (0.25, 0.5, 0.25)
AVERAGE_WEIGHT = 0.25


def model_path(extension: str) -> str:
    return os.path.join(MODEL_DIR, f"tiny_image_network.{extension}")


# TinyImageNetwork (PyTorch)
class TinyImageNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        # [1, 3, H, W] -> [1, 1, H, W]: a 1x1 convolution mixes the colour channels.
        self.luma = nn.Conv2d(CHANNELS, 1, kernel_size=1, bias=False)
        # [1, 1, H, W] -> [1, 1, H / 2, W / 2]: a 2x2 convolution at stride 2 averages each block.
        self.downsample = nn.Conv2d(1, 1, kernel_size=2, stride=2, bias=False)
        with torch.no_grad():
            self.luma.weight.copy_(
                torch.tensor(LUMA_WEIGHTS, dtype=torch.float32).reshape(
                    1, CHANNELS, 1, 1
                )
            )
            self.downsample.weight.fill_(AVERAGE_WEIGHT)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.downsample(self.luma(image))


def export_onnx_model(net: nn.Module, image: torch.Tensor) -> str:
    filepath = model_path("onnx")
    # The legacy (TorchScript) exporter, for a single self-contained opset-11 file (the dynamo
    # exporter forces opset 18 and emits an external-data sidecar). Every axis is fixed.
    torch.onnx.export(
        net,
        (image,),
        filepath,
        input_names=["image"],
        output_names=["luma"],
        opset_version=11,
        dynamo=False,
    )
    print(f"Saved ONNX model to {filepath}")
    return filepath


def run_pytorch_inference(net: nn.Module, image: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        luma = net(torch.from_numpy(image))
    return luma.numpy()


def run_onnx_inference(onnx_model_path: str, image: np.ndarray) -> np.ndarray:
    session = ort.InferenceSession(onnx_model_path)
    outputs = session.run(["luma"], {"image": image})
    return np.asarray(outputs[0])


def onnx_tensors(onnx_model_path: str) -> list[str]:
    session = ort.InferenceSession(onnx_model_path)
    input_names = [i.name for i in session.get_inputs()]
    output_names = [o.name for o in session.get_outputs()]
    assert input_names == ["image"], f"Unexpected ONNX inputs: {input_names}"
    assert output_names == ["luma"], f"Unexpected ONNX outputs: {output_names}"
    lines = [
        f"ONNX input {position}: name={tensor.name}, shape={tensor.shape}, type={tensor.type}"
        for position, tensor in enumerate(session.get_inputs())
    ]
    lines += [
        f"ONNX output {position}: name={tensor.name}, shape={tensor.shape}, type={tensor.type}"
        for position, tensor in enumerate(session.get_outputs())
    ]
    return lines


def make_test_images() -> list[np.ndarray]:
    """Three 8-bit images as float32: a gradient per channel, a checkerboard and random values."""
    y, x = np.mgrid[0:HEIGHT, 0:WIDTH]
    gradient = np.stack(
        [
            (x * 255) // (WIDTH - 1),
            (y * 255) // (HEIGHT - 1),
            ((x + y) * 255) // (WIDTH + HEIGHT - 2),
        ]
    )
    checkerboard = np.broadcast_to(((x + y) % 2) * 255, (CHANNELS, HEIGHT, WIDTH))
    random = np.random.default_rng(348).integers(0, 256, (CHANNELS, HEIGHT, WIDTH))
    return [
        image.astype(np.float32).reshape(1, CHANNELS, HEIGHT, WIDTH)
        for image in (gradient, checkerboard, random)
    ]


def expected_output(image: np.ndarray) -> np.ndarray:
    """The closed form, computed in float64; for 8-bit values it is exact in float32."""
    pixels = image.astype(np.float64)[0]
    luma = np.tensordot(np.array(LUMA_WEIGHTS), pixels, axes=1)
    blocks = luma.reshape(HEIGHT // 2, 2, WIDTH // 2, 2)
    average = AVERAGE_WEIGHT * blocks.sum(axis=(1, 3))
    expected = average.astype(np.float32)
    assert np.array_equal(expected.astype(np.float64), average), (
        "the expectation is not exact in float32"
    )
    return expected.reshape(1, 1, HEIGHT // 2, WIDTH // 2)


def check_exact(output: np.ndarray, expected: np.ndarray, name: str = "") -> None:
    assert output.dtype == np.float32, f"{name} is {output.dtype}, not float32"
    assert output.shape == expected.shape, (
        f"{name} is {output.shape}, not {expected.shape}"
    )
    assert np.array_equal(output, expected), f"Mismatch in {name}"


def main() -> None:
    print("\n=== Building TinyImageNetwork ===")
    net = TinyImageNetwork()
    image = torch.zeros(1, CHANNELS, HEIGHT, WIDTH)
    onnx_model_path = export_onnx_model(net, image)

    for line in onnx_tensors(onnx_model_path):
        print(line)

    for k, test_image in enumerate(make_test_images()):
        expected = expected_output(test_image)
        check_exact(
            run_pytorch_inference(net, test_image), expected, name=f"PyTorch image {k}"
        )
        check_exact(
            run_onnx_inference(onnx_model_path, test_image),
            expected,
            name=f"ONNX image {k}",
        )
    print(
        "All tests passed! PyTorch and ONNX outputs equal the closed form exactly, "
        "for a gradient, a checkerboard and a random 8-bit image."
    )


if __name__ == "__main__":
    main()
