'use strict';
// B 層對拍：ops/dit_cpu.js 的 DiT 前向，逐層與 PyTorch／diffusers 的輸出比對。
// 期望值與權重：tools/dit_layerB_fixture.json（由 tools/gen_dit_layerB_fixture.py 以 diffusers DiTTransformer2DModel 產生）。
// 門檻（寫檔時就固定）：每層每個元素的誤差 ≤ 1e-4 + 1e-4·|期望值|。輸出為 float32，期望值也是 float32 算出。
const assert = require('assert');
const fs = require('fs');
const path = require('path');
const DIT = require('./dit_cpu.js');

const fx = JSON.parse(fs.readFileSync(path.join(__dirname, '..', 'tools', 'dit_layerB_fixture.json'), 'utf8'));
const TOL_ABS = 1e-4, TOL_REL = 1e-4;

const W = {};
for (const k of Object.keys(fx.weights)) W[k] = Float32Array.from(fx.weights[k].data);

const cfg = Object.assign({}, fx.config);
const x = Float32Array.from(fx.input.x.data);
const acts = DIT.ditForward(W, cfg, x, fx.input.t, fx.input.labels);

const report = {};
for (const name of Object.keys(fx.acts)) {
  const want = fx.acts[name].data;
  const got = acts[name];
  assert.ok(got, '缺少層：' + name);
  assert.strictEqual(got.length, want.length, name + ' 長度');
  let worst = 0, worstAt = -1;
  for (let i = 0; i < want.length; i++) {
    const err = Math.abs(got[i] - want[i]);
    const lim = TOL_ABS + TOL_REL * Math.abs(want[i]);
    if (err > lim) assert.fail(name + ' 第 ' + i + ' 個：got ' + got[i] + ' want ' + want[i] + ' err ' + err);
    if (err > worst) { worst = err; worstAt = i; }
  }
  report[name] = { max_abs_err: worst, at: worstAt, n: want.length };
}
// ---- 損失：加噪（DDPM add_noise：√ᾱ·x0 + √(1−ᾱ)·ε）→ 模型 → MSE(ε̂, ε) ----
const acp = fx.ddim.alphas_cumprod;   // torch 排程器的 ᾱ（1000 步，線性 β），JS 只借數值，不重算排程
const L = fx.loss;
const bsz = L.t.length, per = 3 * 16 * 16;
const clean = Float32Array.from(L.clean.data), epsL = Float32Array.from(L.eps.data);
const noisyJs = new Float32Array(bsz * per);
for (let b = 0; b < bsz; b++) {
  const ab = acp[L.t[b]];
  for (let i = 0; i < per; i++) noisyJs[b * per + i] = Math.sqrt(ab) * clean[b * per + i] + Math.sqrt(1 - ab) * epsL[b * per + i];
}
let worstNoisy = 0;
for (let i = 0; i < noisyJs.length; i++) worstNoisy = Math.max(worstNoisy, Math.abs(noisyJs[i] - L.noisy.data[i]));
assert.ok(worstNoisy <= TOL_ABS, 'add_noise 誤差 ' + worstNoisy);
const predL = DIT.ditForward(W, cfg, Float32Array.from(L.noisy.data), L.t, fx.input.labels.slice(0, bsz));
let worstPred = 0;
for (let i = 0; i < L.pred.data.length; i++) {
  const err = Math.abs(predL.out[i] - L.pred.data[i]);
  worstPred = Math.max(worstPred, err);
  assert.ok(err <= TOL_ABS + TOL_REL * Math.abs(L.pred.data[i]), 'loss 的 ε̂ 第 ' + i + ' 個 err ' + err);
}
let lossJs = 0;
for (let i = 0; i < epsL.length; i++) { const d = predL.out[i] - epsL[i]; lossJs += d * d; }
lossJs /= epsL.length;
assert.ok(Math.abs(lossJs - L.value) <= 1e-5, 'MSE 不符：js ' + lossJs + ' torch ' + L.value);
report.loss_add_noise = { max_abs_err: worstNoisy };
report.loss_pred = { max_abs_err: worstPred };
report.loss_value = { js: lossJs, torch: L.value, abs_err: Math.abs(lossJs - L.value) };

// ---- DDIM 取樣（η＝0）：每步與 torch 排程器比對；步距 = 1000 / 步數；最後一步 prev < 0 時用 final_alpha_cumprod ----
const D = fx.ddim, steps = D.num_steps, ratio = 1000 / steps;
let xcur = Float32Array.from(D.x_T.data);
let worstDdim = 0;
for (let s = 0; s < steps; s++) {
  const t = D.timesteps[s], prev = t - ratio;
  const at = acp[t], ap = prev >= 0 ? acp[prev] : D.final_alpha_cumprod;
  const eps = DIT.ditForward(W, cfg, xcur, Array(bsz).fill(t), fx.input.labels.slice(0, bsz)).out;
  const next = new Float32Array(xcur.length);
  for (let i = 0; i < xcur.length; i++) {
    const x0 = (xcur[i] - Math.sqrt(1 - at) * eps[i]) / Math.sqrt(at);
    next[i] = Math.sqrt(ap) * x0 + Math.sqrt(1 - ap) * eps[i];
  }
  xcur = next;
  const want = D.x_after_step[s].data;
  for (let i = 0; i < want.length; i++) {
    const err = Math.abs(xcur[i] - want[i]);
    worstDdim = Math.max(worstDdim, err);
    assert.ok(err <= TOL_ABS + TOL_REL * Math.abs(want[i]), 'DDIM 第 ' + s + ' 步第 ' + i + ' 個 err ' + err);
  }
}
report.ddim = { steps, max_abs_err: worstDdim };

console.log('dit_layerB 通過：' + JSON.stringify(report));
