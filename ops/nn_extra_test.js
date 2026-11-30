'use strict';
// nn_extra 的 CPU 參考實作，逐元素對 PyTorch／diffusers 的期望值（tools/nn_extra_fixture.json，由 tools/gen_nn_extra_fixture.py 產生）。
// 容差：相對 1e-5、絕對 1e-6（float32 輸出 vs torch float32 期望值）。
const assert = require('assert');
const fs = require('fs');
const path = require('path');
const N = require('./nn_extra.js');

const fx = JSON.parse(fs.readFileSync(path.join(__dirname, '..', 'tools', 'nn_extra_fixture.json'), 'utf8'));
const f32 = (a) => Float32Array.from(a);

// absTol 預設 1e-6；正弦嵌入的期望值由 torch 以 float32 算出 t·頻率（t 到 999，弧度誤差可到 1e-4），所以放寬到 2e-4，並在報告中標明。
function near(got, want, label, absTol) {
  assert.strictEqual(got.length, want.length, label + ' 長度');
  let worst = 0;
  for (let i = 0; i < want.length; i++) {
    const err = Math.abs(got[i] - want[i]);
    const lim = (absTol === undefined ? 1e-6 : absTol) + 1e-5 * Math.abs(want[i]);
    if (err > lim) assert.fail(label + ' 第 ' + i + ' 個：got ' + got[i] + ' want ' + want[i] + ' err ' + err);
    worst = Math.max(worst, err);
  }
  return worst;
}

const report = {};

{
  const c = fx.layer_norm_noaffine;
  report.layer_norm_noaffine = near(N.layerNormNoAffineRef(f32(c.x), c.T, c.D, c.eps), c.y, 'layerNormNoAffine');
}
{
  const c = fx.gelu_tanh;
  report.gelu_tanh = near(N.geluTanhRef(f32(c.x)), c.y, 'geluTanh');
}
{
  const c = fx.mha_noncausal;
  report.mha_noncausal = near(N.mhaNoncausalRef(f32(c.q), f32(c.k), f32(c.v), c.T, c.H, c.hd), c.y, 'mhaNoncausal');
}
{
  const c = fx.add_bias;
  report.add_bias = near(N.addBiasRef(f32(c.x), c.R, c.C, f32(c.b)), c.y, 'addBias');
}
{
  const c = fx.timestep_sin;
  report.timestep_sin = near(N.timestepSinRef(c.t, c.dim, c.flip_sin_to_cos, c.downscale_freq_shift), c.y, 'timestepSin', 2e-4);
}

// 非因果：第一個 token 的輸出要能看到後面的 token（與因果遮罩的結果不同）
{
  const T = 3, H = 1, hd = 2;
  const q = f32([1, 0, 0, 1, 1, 1]), k = f32([1, 0, 0, 1, 1, 1]), v = f32([1, 0, 0, 1, 1, 1]);
  const y = N.mhaNoncausalRef(q, k, v, T, H, hd);
  // 直接驗證：第 0 列的權重包含 token 1、2（非零）
  const sc = 1 / Math.sqrt(hd);
  const s = [1 * 1 * sc, 0, (1 * 1 + 0 * 1) * sc];
  const z = s.map(Math.exp).reduce((a, b) => a + b, 0);
  const want0 = (Math.exp(s[0]) * v[0] + Math.exp(s[1]) * v[2] + Math.exp(s[2]) * v[4]) / z;
  assert.ok(Math.abs(y[0] - want0) < 1e-5, 'token 0 應看見後面的 token');
}

console.log('nn_extra 通過（最大誤差）：' + JSON.stringify(report));
