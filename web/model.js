// Inference for finite, two-feature, binary:logistic models with a 0.5 base score.
const Boost = (() => {
  const sigmoid = (margin) => 1 / (1 + Math.exp(-margin));

  function leaf(node, row, path) {
    while (Array.isArray(node)) {
      const [feature, threshold, yes, no] = node;
      // XGBoost compares float32 values, including at an exact split threshold.
      const left = Math.fround(row[feature]) < Math.fround(threshold);
      if (path) path.push({ feature, threshold, left });
      node = left ? yes : no;
    }
    return Math.fround(node);
  }

  function predict(trees, row, round) {
    let margin = 0;
    for (let i = 0; i < round; i++) {
      margin = Math.fround(margin + leaf(trees[i], row));
    }
    return margin;
  }

  function history(trees, rows, ntrain) {
    const margins = new Float32Array(rows.length);
    return trees.map((tree) => {
      let train = 0,
        valid = 0,
        hits = 0;
      rows.forEach((row, i) => {
        margins[i] += leaf(tree, row);
        const z = margins[i];
        const loss = Math.log1p(Math.exp(row[2] ? -z : z));
        if (i < ntrain) train += loss;
        else {
          valid += loss;
          hits += Number(z > 0 === Boolean(row[2]));
        }
      });
      return {
        train: train / ntrain,
        valid: valid / (rows.length - ntrain),
        accuracy: hits / (rows.length - ntrain),
      };
    });
  }
  return { sigmoid, leaf, predict, history };
})();
if (typeof module !== 'undefined') module.exports = Boost;
