"""Cross-runtime checks against native XGBoost, using the shipped HTML payload."""
import base64
import gzip
import json
import re
import subprocess

import numpy as np
import pytest
import xgboost as xgb

from build import ROOT, ROUNDS, SHAPES, NOISE, RATES, DEPTHS, dataset, fit, render


@pytest.fixture(scope="module")
def gallery():
    page = (ROOT / "docs/index.html").read_text()
    raw = re.search(r'id="models">([^<]+)<', page)[1]
    return json.loads(gzip.decompress(base64.b64decode(raw)))


def test_packaging(gallery):
    assert len(gallery) == len(SHAPES) * len(NOISE)
    assert render(gallery) == (ROOT / "docs/index.html").read_text()


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("noise", NOISE)
def test_native_parity(gallery, shape, noise):
    item = gallery[f"{shape}/{noise}"]
    x, y, n = dataset(shape, noise)
    rows = np.array(item["rows"], dtype=np.float32)
    np.testing.assert_array_equal(rows[:, :2], x)
    np.testing.assert_array_equal(rows[:, 2], y)
    assert item["ntrain"] == n
    assert len(item["runs"]) == len(RATES) * len(DEPTHS)

    # One Node process per dataset, with the same inference code used by the UI.
    result = subprocess.run(
        ["node", "tests/predict.js"], input=json.dumps(item), text=True,
        cwd=ROOT, check=True, capture_output=True,
    )
    observed = json.loads(result.stdout)
    matrix = xgb.DMatrix(x, nthread=1)
    for key in item["runs"]:
        depth, rate = key.split("/")
        booster = fit(x, y, n, int(depth), float(rate))
        for r in (1, 12, ROUNDS):
            z = booster.predict(matrix, iteration_range=(0, r), output_margin=True)
            metrics, margins = observed[key][str(r)]
            np.testing.assert_allclose(margins, z, atol=1e-6, rtol=0)
            loss = np.logaddexp(0, (1 - 2*y) * z)
            assert metrics["train"] == pytest.approx(loss[:n].mean(), abs=1e-7)
            assert metrics["valid"] == pytest.approx(loss[n:].mean(), abs=1e-7)
            assert metrics["accuracy"] == ((z[n:] > 0) == y[n:]).mean()
