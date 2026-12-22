# BoostLab

**Watch XGBoost learn, one tree at a time.** Pick a point, step through its decision path and see exactly how the next tree moves its probability.

[**Open the interactive demo**][demo] · [Download the offline HTML][offline] · [راهنمای فارسی](README.fa.md)

[![Verify playground](https://github.com/amiralimalekjafarianmalek-a11y/boostlab/actions/workflows/test.yml/badge.svg)](https://github.com/amiralimalekjafarianmalek-a11y/boostlab/actions/workflows/test.yml)

[![BoostLab replaying boosted trees on two moons and spirals, then tracing one prediction](docs/playground.gif)][demo]

## Can more trees make a model worse?

Try **Moons** with **High** noise, **depth 5** and **learning rate 0.3**. Scrub from round 12 to round 60. The model fits the training data better, but it misclassifies eight more validation points.

| Round | Training log loss ↓ | Validation log loss ↓ | Validation accuracy ↑ |
| ---: | ---: | ---: | ---: |
| 1 | 0.540 | 0.510 | 95% |
| 12 | 0.203 | 0.168 | 96% |
| 60 | 0.079 | 0.220 | 88% |

These numbers come from the included synthetic split with seed 42. Click **Lowest validation loss** to find the best round on this split. Once you use validation data to choose a round, you need a separate test set to estimate generalization.

## Explore a prediction

- **Replay training.** Choose Moons, Circles, XOR or Spiral. Vary noise, tree depth and learning rate across 240 pretrained runs with 60 rounds each.
- **Isolate one update.** Switch from **Ensemble** to **Last tree**. Blue pushes the model toward class 0. Orange pushes it toward class 1.
- **Follow a point.** Click the surface or focus it and use the arrow keys. **Trace this prediction** shows the split decisions, leaf weight and before/after probability.
- **Reproduce a run.** Export an executable Python script with the exact dataset, split, parameters and probe coordinates. Run it to train through the selected round and save a native XGBoost JSON model. CSV metrics and PNG snapshots are also available.

## Run locally

Download [the single HTML file][offline] and open it in a current browser with [DecompressionStream](https://developer.mozilla.org/en-US/docs/Web/API/DecompressionStream) support. Everything runs locally after the file loads. The [hosted demo][demo] uses a pinned GitHack copy of the same file.

To serve a local checkout instead, run these commands and visit [localhost:8080](http://localhost:8080).

```bash
git clone https://github.com/amiralimalekjafarianmalek-a11y/boostlab.git
cd boostlab
python -m http.server 8080 --bind 127.0.0.1 --directory docs
```

## How it works

1. [build.py](build.py) generates four two-dimensional problems at three noise levels. Each stratified split has 300 training rows and 100 validation rows. The builder trains CPU XGBoost models on the training rows alone, then embeds compact trees and examples in one compressed HTML bundle.
2. [web/model.js](web/model.js) traverses the trees with float32 comparisons and accumulation. For a base probability of 0.5 the initial margin is zero. The probability after round *t* is the sigmoid of the sum of the first *t* leaf weights. XGBoost has already applied the learning rate to those weights.
3. [web/app.js](web/app.js) draws the map using the trees' axis-aligned split thresholds, rounded to display pixels. The point inspector evaluates exact coordinates independently of the canvas resolution. Training and validation curves are computed from the examples in the browser.

The evaluator supports this gallery's finite numeric inputs and binary logistic objective. It does not load arbitrary XGBoost models or train new configurations in the browser.

## Rebuild and verify

Use Python 3.12 and Node.js 22 or later. The build itself only needs Python.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python build.py
python -m pip install pytest playwright
python -m playwright install chromium
python -m pytest -q
```

The [parity suite](tests/test_parity.py) compares browser inference against native XGBoost at rounds 1, 12 and 60 for every configuration and all 400 rows. That covers **288,000 raw predictions** at an absolute tolerance of 0.000001. It also checks both loss curves at those rounds and validation accuracy.

The [browser test](tests/test_browser.py) exercises playback, mobile layout, prediction tracing and all three exports. It runs the exported Python script in a temporary directory and checks its scores against the UI.

[demo]: https://rawcdn.githack.com/amiralimalekjafarianmalek-a11y/boostlab/dec7e9397e5e10483d09c9254d215826a52bf890/docs/index.html
[offline]: https://github.com/amiralimalekjafarianmalek-a11y/boostlab/raw/refs/heads/main/docs/index.html
