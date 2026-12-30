"""Make index.html: the "Basic" game of Unity ML-Agents, where the trained agent runs in CSS.

    python examples/basic/build.py

The page has 20 radio buttons, one for each position of the cube. The selected button gives
the input of the network. The network gives the next position, and the "Next step" label
for that position becomes visible. A click on it selects the next radio button.
"""
import hashlib
import pathlib
import urllib.request

from model2css import compile_model

HERE = pathlib.Path(__file__).parent
URL = ("https://raw.githubusercontent.com/Unity-Technologies/ml-agents/4649106d09088a6135397e0f8ed7015ec600834a/"
       "Project/Assets/ML-Agents/Examples/Basic/TFModels/Basic.onnx")
SHA256 = "76685fb46f3618dcdc1aa870d36a541f6550cdb2ce639232547d195aa6f01a2f"
PROBABILITIES = "onnx::Log_27"  # the output of the softmax, inside the model
START, SIZE = 10, 20

path = HERE / "models" / "basic.onnx"
if not path.exists():
    path.parent.mkdir(exist_ok=True)
    urllib.request.urlretrieve(URL, path)
if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
    raise SystemExit(f"{path} has the wrong SHA-256. Delete it and try again.")

compiled = compile_model(path, output=PROBABILITIES, fixed={"action_masks": 1}, classes=["stay", "left", "right"],
                         features=[f"position {k}" for k in range(SIZE)])
parts = {
    "STATE": "\n".join(f".model:has(#s{k}:checked) {{ --pos: {k}; --x{k}: 1 }}" for k in range(SIZE)),
    "MODEL": "/* The network is from Unity ML-Agents, copyright 2017 Unity Technologies, Apache License 2.0.\n"
             "   model2css changed its format. */\n" + compiled.css(),
    "CELLS": "\n".join(f'<input type="radio" name="s" id="s{k}" aria-label="Position {k}"{" checked" if k == START else ""}>'
                       f'<label class="cell" for="s{k}" style="--k: {k}"><span>{k}</span></label>' for k in range(SIZE)),
    "NEXT": "".join(f'<label for="s{k}" style="--k: {k}">Next step</label>' for k in range(SIZE)),
}
page = (HERE / "page.html").read_text(encoding="utf-8")
for name, text in parts.items():
    page = page.replace(name, text, 1)
(HERE / "index.html").write_text(page, encoding="utf-8")
print(f"index.html: {len(page) / 1000:.0f} kB")
