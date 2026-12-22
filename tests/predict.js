const { predict, history } = require('../web/model.js');
const { rows, ntrain, runs } = JSON.parse(require('node:fs').readFileSync(0, 'utf8'));
const result = {};
for (const [key, trees] of Object.entries(runs)) {
  result[key] = {};
  const scores = history(trees, rows, ntrain);
  for (const round of [1, 12, 60]) {
    result[key][round] = [scores[round - 1], rows.map(row => predict(trees, row, round))];
  }
}
process.stdout.write(JSON.stringify(result));
