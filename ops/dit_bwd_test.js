'use strict';
// B 層單步梯度對拍：ops/dit_bwd.js 的反向 vs PyTorch autograd（tools/dit_layerB_fixture.json 的 grads 區塊）。
// 門檻（寫檔時固定）：每個參數、以及 noisy 輸入的梯度，誤差 ≤ 1e-5 + 1e-4·|期望值|（期望值為 8 位有效數字）。
// 第二把尺：中央有限差分（Float64，h＝1e-6）對抽樣的幾個參數元素。
const assert = require('assert');
const fs = require('fs');
const path = require('path');
const DB = require('./dit_bwd.js');

const fx = JSON.parse(fs.readFileSync(path.join(__dirname, '..', 'tools', 'dit_layerB_fixture.json'), 'utf8'));
const W = {};
for (const k of Object.keys(fx.weights)) W[k] = Float64Array.from(fx.weights[k].data);
const cfg = Object.assign({}, fx.config);
const L = fx.loss, G = fx.grads;
const noisy = Float64Array.from(L.noisy.data), eps = Float64Array.from(L.eps.data);
const labels = fx.input.labels.slice(0, L.t.length);

const { loss, grads, dx } = DB.lossAndGrads(W, cfg, noisy, L.t, labels, eps);
const report = { loss_abs_err: Math.abs(loss - G.loss) };
assert.ok(Math.abs(loss - G.loss) <= 1e-6, 'loss 不符：js ' + loss + ' torch ' + G.loss);

let worst = 0, worstName = '', count = 0;
for (const name of Object.keys(G.params)) {
  const want = G.params[name].data;
  const got = grads[name];
  assert.ok(got, '缺少梯度：' + name);
  assert.strictEqual(got.length, want.length, name + ' 長度');
  for (let i = 0; i < want.length; i++) {
    const err = Math.abs(got[i] - want[i]);
    assert.ok(err <= 1e-5 + 1e-4 * Math.abs(want[i]), name + ' 第 ' + i + ' 個：got ' + got[i] + ' want ' + want[i] + ' err ' + err);
    if (err > worst) { worst = err; worstName = name; }
  }
  count += want.length;
}
report.params = { tensors: Object.keys(G.params).length, elements: count, max_abs_err: worst, at: worstName };

let worstX = 0;
for (let i = 0; i < G.noisy.data.length; i++) {
  const err = Math.abs(dx[i] - G.noisy.data[i]);
  assert.ok(err <= 1e-5 + 1e-4 * Math.abs(G.noisy.data[i]), 'dx 第 ' + i + ' 個 err ' + err);
  worstX = Math.max(worstX, err);
}
report.dx_max_abs_err = worstX;

// 有限差分（第二把尺）：抽樣幾個參數元素，比對解析梯度
const fdTargets = [
  ['transformer_blocks.0.attn1.to_q.weight', 3],
  ['transformer_blocks.1.norm1.linear.weight', 10],
  ['proj_out_2.bias', 1],
  ['pos_embed.proj.weight', 5],
  ['transformer_blocks.0.ff.net.2.weight', 7],
  ['transformer_blocks.1.norm1.emb.timestep_embedder.linear_1.weight', 40],
];
const lossAt = () => {
  const out = DB.forwardOnly(W, cfg, noisy, L.t, labels);
  let s = 0;
  for (let i = 0; i < out.length; i++) { const d = out[i] - eps[i]; s += d * d; }
  return s / out.length;
};
const h = 1e-6;
let worstFd = 0;
const fdDetail = [];
for (const [name, idx] of fdTargets) {
  const w = W[name];
  const w0 = w[idx];
  w[idx] = w0 + h; const lp = lossAt();
  w[idx] = w0 - h; const lm = lossAt();
  w[idx] = w0;
  const fd = (lp - lm) / (2 * h);
  const an = grads[name][idx];
  const err = Math.abs(fd - an);
  fdDetail.push({ name, idx, analytic: an, fd, err });
  assert.ok(err <= 1e-6 + 1e-4 * Math.abs(an), '有限差分不符 ' + name + '[' + idx + ']：解析 ' + an + ' 差分 ' + fd);
  worstFd = Math.max(worstFd, err);
}
report.fd_max_abs_err = worstFd;

console.log('dit_bwd 通過：' + JSON.stringify(report));
