"""Compile small models that other people trained, and compare the CSS with ONNX Runtime.

    python examples/published/compare.py                      # all models, in Chrome
    python examples/published/compare.py --browser firefox basic ball

The program downloads each model from its own repository. The models are not in this
repository. The inputs are made here (random numbers, or all possible states for `basic`),
so this is a test of the compiler and not of the accuracy of the models.
"""
import argparse
import hashlib
import pathlib
import urllib.request

import numpy as np
import onnx
import onnxruntime
from onnx import version_converter

from model2css import compile_model
from model2css.browser import open_browser, run

CACHE = pathlib.Path(__file__).parent / "models"
UNITY = ("https://raw.githubusercontent.com/Unity-Technologies/ml-agents/4649106d09088a6135397e0f8ed7015ec600834a/"
         "Project/Assets/ML-Agents/Examples/")
HLS4ML = "https://raw.githubusercontent.com/fastmachinelearning/example-models/ce390f9a806dac2c254736c6113896c540e7447b/onnx/"
ORT = "https://raw.githubusercontent.com/microsoft/onnxruntime/55dde07e65f5951e7feba2e5ec979b389dba87b8/onnxruntime/test/testdata/"
MOVE = {"output": "deterministic_continuous_actions", "regression": True}
CHOOSE = {"output": "deterministic_discrete_actions", "fixed": {"action_masks": 1}}

rng = np.random.default_rng(0)


def normal(n, inputs):
    return rng.normal(size=(n, inputs)).round(3)


def bits(n, inputs):
    return (rng.random((n, inputs)) < .3) * 1.0


# name: (description, address, options, the inputs, number of rows)
MODELS = {
    "basic": ("Unity Basic: move left or right", UNITY + "Basic/TFModels/Basic.onnx", CHOOSE,
              lambda n, i: np.eye(20), 20),
    "ball": ("Unity 3DBall: balance a ball", UNITY + "3DBall/TFModels/3DBall.onnx", MOVE, normal, 100),
    "ball-hard": ("Unity 3DBallHard", UNITY + "3DBall/TFModels/3DBallHard.onnx", MOVE, normal, 100),
    "push": ("Unity PushBlock: push a block to a goal", UNITY + "PushBlock/TFModels/PushBlock.onnx", CHOOSE, bits, 40),
    "jump": ("Unity WallJump: 4 decisions", UNITY + "WallJump/TFModels/SmallWallJump.onnx", CHOOSE, bits, 40),
    "walker": ("Unity Walker: move 39 joints", UNITY + "Walker/TFModels/Walker.onnx", MOVE, normal, 40),
    "jets": ("hls4ml jet classifier (Keras)", HLS4ML + "three_layer_keras.onnx", {}, normal, 100),
    "jets-torch": ("hls4ml jet classifier (PyTorch)", HLS4ML + "three_layer_pytorch.onnx", {}, normal, 100),
    "jets-norm": ("hls4ml jet classifier, batch normalization", HLS4ML + "three_layer_bn_pytorch.onnx", {}, normal, 100),
    "jets-big": ("hls4ml dense network, 6 layers", HLS4ML + "dense_big_keras.onnx", {}, normal, 100),
    "two-layer": ("hls4ml two-layer network", HLS4ML + "two_layer_keras.onnx", {}, normal, 100),
    "conv1d": ("hls4ml 1D convolution", HLS4ML + "conv1d_small_keras.onnx", {}, normal, 100),
    "conv2d": ("hls4ml 2D convolution", HLS4ML + "conv2d_small_keras.onnx", {}, normal, 100),
    "conv2d-pool": ("hls4ml 2D convolution, SELU and pooling", HLS4ML + "conv2d_small_mp_keras.onnx", {}, normal, 100),
    "trees": ("ONNX Runtime tree ensemble", ORT + "tree_ensemble_as_tensor.onnx", {},
              lambda n, i: rng.uniform(0, 8, (n, i)).round(1), 200),
}
SHA256 = {
    "basic": "76685fb46f3618dcdc1aa870d36a541f6550cdb2ce639232547d195aa6f01a2f",
    "ball": "496dc01d14506b635268fc62ff0d58a16be71fe3a83e47c1ac72984ce69a1864",
    "ball-hard": "380aed53f8bcfd3b42a7eb758923c2eb7a98abe91c44b44ba2288924e65de701",
    "push": "1c8230f87d3067343f8b8b8ebf0839843c855d4d7912111546a7522e30e4bfbe",
    "jump": "39bcdee1bbbc71a0b02ab810b32456f58c86b0b6344a3cd312aebc55b3bf3377",
    "walker": "28f675937108a850e5c3ea2894a78552f51290c0d6220ebf3ee2c223d016c434",
    "jets": "0f9e0ce651a9af2742c9fb2f3d2ec72347adaa388ad8bbc863ef00a545341d09",
    "jets-torch": "46c6b01b1b2e604df9b32ef398d01a9de30618534da008a6952f89c19b146839",
    "jets-norm": "5881f55baffe4409d5b89205722ff228e55f1ba4928793ae87bf21ec8bcf0645",
    "jets-big": "fe92f430a5d388a7a1e38ee1cbeb6ef67317b79827461ab53b27fd430942fe90",
    "two-layer": "289d185502bd321eecc1a54df5829bf20e01312b0079762e5cb1d04b99e5ae51",
    "conv1d": "a7ea00b8eee24fc5f154a339446a867ebf83d1b4dd672033e73cad5e8e4c4e87",
    "conv2d": "155c5562452452389f88eb117f019e8392d174682c520613570810c3aa26827d",
    "conv2d-pool": "57b5389db98b717754cea07b2904c2ef185990036254f93002769e04477c9ad2",
    "trees": "2bc27b4c1b65edcd6a877f27525b8d01ac1cc60407f69c7d3a2a12aef1d90bbf",
}


def download(name):
    url = MODELS[name][1]
    path = CACHE / f"{name}.onnx"
    if not path.exists():
        CACHE.mkdir(exist_ok=True)
        urllib.request.urlretrieve(url, path)
    found = hashlib.sha256(path.read_bytes()).hexdigest()
    if found != SHA256.get(name):
        raise SystemExit(f"{path} has a different SHA-256: {found}. Delete it and try again.")
    return str(path)


def original(path, options, x):
    """The results of ONNX Runtime, one row at a time."""
    model = onnx.load(path)
    if model.opset_import[0].version < 7:  # ONNX Runtime does not have these old operators.
        model = version_converter.convert_version(model, 13)
    session = onnxruntime.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    output, fixed = options.get("output"), options.get("fixed", {})
    rows = []
    for row in x:
        feed, first = {}, 0
        for i in session.get_inputs():
            shape = [1] + [d if isinstance(d, int) else 1 for d in i.shape[1:]]
            if i.name in fixed:
                feed[i.name] = np.full(shape, fixed[i.name], np.float32)
                continue
            if isinstance(i.shape[0], int) and i.shape[0] > 1:  # This model has a fixed number of rows.
                shape[0] = i.shape[0]
            size = int(np.prod(shape[1:]))
            kind = np.float64 if "double" in i.type else np.float32
            feed[i.name] = np.broadcast_to(row[first:first + size].reshape(1, *shape[1:]), shape).astype(kind)
            first += size
        rows.append(session.run([output] if output else None, feed)[0][0].ravel())
    return np.array(rows, float)


def compare(browser, name):
    description, _, options, make, n = MODELS[name]
    path = download(name)
    c = compile_model(path, **options)
    x = make(n, c.graph.n_inputs)
    want, got = original(path, options, x), run(browser, c, x, 20)
    if "class" in got:
        decisions = f"{np.sum(got['class'] == want.argmax(1))} of {len(x)}"
        got = np.stack([got[f"p{i}"] for i in range(want.shape[1])], 1)
        error = f"{np.abs(got - want).max():.1e}"
    else:
        got = np.stack(list(got.values()), 1)
        whole = options.get("output", "").endswith("discrete_actions")
        decisions = f"{np.sum((got == want).all(1))} of {len(x)}" if whole else "-"
        error = "-" if whole else f"{np.abs(got - want).max():.1e}"
    size = len(c.css())
    return (f"| {description} | {c.graph.n_inputs} | {c.multiplications:,} | {size / 1000:,.0f} kB | "
            f"{decisions} | {error} | {browser.milliseconds:.0f} ms |")


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("models", nargs="*", metavar="model", help=", ".join(MODELS))
    a.add_argument("--browser", default="chrome", choices=["chrome", "firefox", "webkit"])
    a = a.parse_args()
    with open_browser(a.browser) as b:
        print(f"{b.version}\n\n| Model | Inputs | Multiplications | CSS | Same decision | Largest difference | Time |\n"
              "|---|---|---|---|---|---|---|", flush=True)
        for name in a.models or MODELS:
            print(compare(b, name), flush=True)
