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
console.log('dit_layerB 通過：' + JSON.stringify(report));
