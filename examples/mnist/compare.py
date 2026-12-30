"""Compile mnist-12.onnx, and compare Chrome with ONNX Runtime on MNIST test images.

    python examples/mnist/compare.py --images 200
"""
import argparse
import gzip
import hashlib
import pathlib
import time
import urllib.request

import numpy as np
import onnxruntime

from model2css import browser, compile_model

HERE = pathlib.Path(__file__).parent
URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"
FILES = {
    "t10k-images-idx3-ubyte.gz": "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
    "t10k-labels-idx1-ubyte.gz": "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
}


def read(name, offset):
    path = HERE / "data" / name
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(URL + name, path)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != FILES[name]:
        raise SystemExit(f"{path} has the wrong SHA-256. Delete it and try again.")
    return np.frombuffer(gzip.decompress(raw), np.uint8, offset=offset)


a = argparse.ArgumentParser()
a.add_argument("--images", type=int, default=200)
n = a.parse_args().images
x = (read("t10k-images-idx3-ubyte.gz", 16).reshape(-1, 784) / 255).round(4)[:n]
y = read("t10k-labels-idx1-ubyte.gz", 8)[:n]
model = str(HERE / "mnist-12.onnx")
c = compile_model(model, digits=3)
print(f"CSS: {len(c.css()) / 1e6:.1f} MB, {c.multiplications} multiplications")
s = onnxruntime.InferenceSession(model)
ref = np.array([s.run(None, {"Input3": r.reshape(1, 1, 28, 28).astype(np.float32)})[0].argmax() for r in x])
start = time.time()
with browser.open_browser() as b:
    got = browser.run(b, c, x)["class"]
print(f"{n} images in {time.time() - start:.0f} s\nONNX Runtime: {np.mean(ref == y):.2%}\n"
      f"CSS in Chrome: {np.mean(got == y):.2%}\nSame digit: {np.sum(got == ref)} of {n}")
