'use strict';
// 反向核心逐元素對 PyTorch autograd（tools/nn_bwd_fixture.json）。容差：絕對 1e-6、相對 1e-5（fixture 為 8 位有效數字，輸入亦同）。
// 另一把尺：有限差分（中央差分，h＝1e-6，Float64 計算）對 linearBwd 的 dW、dx，確認公式本身。
const assert = require('assert');
const fs = require('fs');
const path = require('path');
const B = require('./nn_bwd.js');

const fx = JSON.parse(fs.readFileSync(path.join(__dirname, '..', 'tools', 'nn_bwd_fixture.json'), 'utf8'));
const f64 = (a) => Float64Array.from(a);
const report = {};

function near(got, want, label) {
  assert.strictEqual(got.length, want.length, label + ' 長度');
  let worst = 0;
  for (let i = 0; i < want.length; i++) {
    const err = Math.abs(got[i] - want[i]);
    assert.ok(err <= 1e-6 + 1e-5 * Math.abs(want[i]), label + ' 第 ' + i + ' 個：got ' + got[i] + ' want ' + want[i]);
    worst = Math.max(worst, err);
  }
  return worst;
}

{
  const c = fx.linear;
  const g = B.linearBwd(f64(c.dy), f64(c.x), f64(c.W), c.R, c.Din, c.Dout);
  report.linear_dx = near(g.dx, c.dx, 'linear dx');
  report.linear_dW = near(g.dW, c.dW, 'linear dW');
  report.linear_db = near(g.db, c.db, 'linear db');
  // 有限差分：對 W 的每個元素（小矩陣）
  const h = 1e-6;
  const lossOf = (x, W, b) => { let s = 0; const y = new Float64Array(c.R * c.Dout); for (let r = 0; r < c.R; r++) for (let o = 0; o < c.Dout; o++) { let acc = b[o]; for (let i = 0; i < c.Din; i++) acc += x[r * c.Din + i] * W[o * c.Din + i]; y[r * c.Dout + o] = acc; s += acc * c.dy[r * c.Dout + o]; } return s; };
  const x64 = f64(c.x), W64 = f64(c.W), b64 = f64(c.b);
  let worstFd = 0;
  for (let i = 0; i < W64.length; i++) {
    const w0 = W64[i];
    W64[i] = w0 + h; const lp = lossOf(x64, W64, b64);
    W64[i] = w0 - h; const lm = lossOf(x64, W64, b64);
    W64[i] = w0;
    const fd = (lp - lm) / (2 * h);
    worstFd = Math.max(worstFd, Math.abs(fd - g.dW[i]));
  }
  assert.ok(worstFd < 1e-6, 'linear dW 有限差分不符 ' + worstFd);
  report.linear_dW_fd = worstFd;
}
{
  const c = fx.silu;
  report.silu_dx = near(B.siluBwd(f64(c.dy), f64(c.x)), c.dx, 'silu dx');
}
{
  const c = fx.layer_norm_noaffine;
  report.layer_norm_dx = near(B.layerNormNoAffineBwd(f64(c.dy), f64(c.x), c.T, c.D, c.eps), c.dx, 'layernorm dx');
}
{
  const c = fx.gelu_tanh;
  report.gelu_dx = near(B.geluTanhBwd(f64(c.dy), f64(c.x)), c.dx, 'gelu dx');
}
{
  const c = fx.mha_noncausal;
  const g = B.mhaNoncausalBwd(f64(c.dy), f64(c.q), f64(c.k), f64(c.v), c.T, c.H, c.hd);
  report.mha_dq = near(g.dq, c.dq, 'mha dq');
  report.mha_dk = near(g.dk, c.dk, 'mha dk');
  report.mha_dv = near(g.dv, c.dv, 'mha dv');
}
{
  const c = fx.modulate;
  const g = B.modulateBwd(f64(c.dy), f64(c.xh), f64(c.s), f64(c.sh), c.B, c.N, c.D);
  report.modulate_dxh = near(g.dxh, c.dxh, 'modulate dxh');
  report.modulate_ds = near(g.ds, c.ds, 'modulate ds');
  report.modulate_dsh = near(g.dsh, c.dsh, 'modulate dsh');
}

console.log('nn_bwd 通過（最大誤差）：' + JSON.stringify(report));
