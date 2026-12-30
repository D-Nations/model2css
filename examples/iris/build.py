"""Make index.html: a random forest that reads four measurements of an iris flower.

    python examples/iris/build.py
"""
import pathlib

from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier

from model2css import Number, compile_model

data = load_iris()
model = RandomForestClassifier(30, max_depth=4, random_state=0).fit(data.data, data.target)
compiled = compile_model(model, data=data.data, classes=data.target_names,
                         features=[Number(name) for name in data.feature_names])
path = pathlib.Path(__file__).with_name("index.html")
path.write_text(compiled.page("Which iris is it?"), encoding="utf-8")
print(f"{path}: {path.stat().st_size / 1000:.0f} kB")
