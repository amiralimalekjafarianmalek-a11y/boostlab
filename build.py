"""Train the model gallery and package the playground as a single offline page."""

import base64
import gzip
import itertools
import json
from pathlib import Path

import numpy as np
import xgboost as xgb
from sklearn.datasets import make_circles, make_moons
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
ROUNDS = 60
SEED = 42
SHAPES = ["Moons", "Circles", "XOR", "Spiral"]
RATES = [0.05, 0.1, 0.3, 0.5]
DEPTHS = [1, 2, 3, 4, 5]
NOISE = {"Low": 0.05, "Medium": 0.16, "High": 0.32}


def dataset(shape, noise, n=400):
    """Return a reproducible stratified split, with training rows first."""
    rng = np.random.default_rng(SEED)
    if shape == "Moons":
        x, y = make_moons(n, random_state=SEED)
        x -= [0.5, 0.25]
    elif shape == "Circles":
        x, y = make_circles(n, factor=0.45, random_state=SEED)
        x *= 1.25
    elif shape == "XOR":
        x = rng.uniform(-1.35, 1.35, (n, 2))
        y = (x[:, 0] * x[:, 1] < 0).astype(int)
    elif shape == "Spiral":
        y = np.arange(n) % 2
        radius = np.linspace(0.08, 1.45, n)
        angle = radius * 4 + y * np.pi
        x = radius[:, None] * np.column_stack((np.cos(angle), np.sin(angle)))
    else:
        raise ValueError(shape)
    x = (x + rng.normal(0, NOISE[noise], x.shape)).round(6).astype(np.float32)
    train, valid = train_test_split(
        np.arange(n), test_size=0.25, random_state=SEED, stratify=y
    )
    order = np.r_[train, valid]
    return x[order], y[order], len(train)


def fit(x, y, ntrain, depth, rate):
    params = dict(
        max_depth=depth, eta=rate, objective="binary:logistic", base_score=0.5,
        tree_method="hist", seed=SEED, nthread=1,
    )
    data = xgb.DMatrix(x[:ntrain], label=y[:ntrain], nthread=1)
    return xgb.train(params, data, num_boost_round=ROUNDS)


def compact(node):
    """Flatten the XGBoost JSON syntax to [feature, threshold, yes, no] or a leaf."""
    if "leaf" in node:
        return node["leaf"]
    children = {child["nodeid"]: child for child in node["children"]}
    return [
        int(node["split"][1:]), node["split_condition"],
        compact(children[node["yes"]]), compact(children[node["no"]]),
    ]


def trees(booster):
    return [compact(json.loads(tree)) for tree in booster.get_dump(dump_format="json")]


def gallery():
    result = {}
    for shape, noise in itertools.product(SHAPES, NOISE):
        x, y, ntrain = dataset(shape, noise)
        print(f"Training {shape} / {noise}", flush=True)
        runs = {}
        for depth, rate in itertools.product(DEPTHS, RATES):
            runs[f"{depth}/{rate}"] = trees(fit(x, y, ntrain, depth, rate))
        result[f"{shape}/{noise}"] = {
            "rows": np.column_stack((x, y)).round(6).tolist(),
            "ntrain": ntrain,
            "runs": runs,
        }
    return result


def render(data):
    payload = json.dumps(data, separators=(",", ":")).encode()
    packed = base64.b64encode(gzip.compress(payload, mtime=0)).decode()
    html = (WEB / "index.html").read_text(encoding="utf-8")
    for name in ("style.css", "model.js", "app.js"):
        html = html.replace(f"<!-- {name} -->", (WEB / name).read_text(encoding="utf-8"))
    return html.replace("<!-- models -->", packed)


if __name__ == "__main__":
    output = ROOT / "docs" / "index.html"
    output.parent.mkdir(exist_ok=True)
    output.write_text(render(gallery()), encoding="utf-8")
    print(f"Built {output} ({output.stat().st_size:,} bytes)")
