'use strict';
// PixArt 風格文字條件模型的 B 層（逐層對 diffusers）：ops/pixart_cpu.js 的每個中間值逐元素對 diffusers（Float64）。
// fixture：tools/pixart_fixture.json（tools/gen_pixart_fixture.py 用 diffusers 0.35.2 產生，權重全部重新隨機）。
// 門檻：絕對 1e-9 加相對 1e-9（兩邊都是 Float64，理論上只剩運算順序造成的 1e-15 級差）。
// 這一層只驗前向；反向與 WGSL 版是之後的工作（見 CHANGELOG）。
const assert = require('assert');
const fs = require('fs');
const path = require('path');
const P = require('./pixart_cpu.js');

const fx = JSON.parse(fs.readFileSync(path.join(__dirname, '..', 'tools', 'pixart_fixture.json'), 'utf8'));
const f64 = (a) => Float64Array.from(a);
const report = {};

function near(got, want, label) {
  assert.strictEqual(got.length, want.length, label + ' 長度');
  let worst = 0;
  for (let i = 0; i < want.length; i++) {
    const err = Math.abs(got[i] - want[i]);
    assert.ok(err <= 1e-9 + 1e-9 * Math.abs(want[i]), label + ' 第 ' + i + ' 個：got ' + got[i] + ' want ' + want[i]);
    worst = Math.max(worst, err);
  }
  return worst;
}

// 權重整理：fixture 的 blocks 陣列已是 JS 端需要的名稱
const W = Object.assign({}, fx, { blocks: fx.blocks.map((b) => {
  const o = {}; Object.keys(b).forEach((k) => { o[k] = f64(b[k]); }); return o;
}) });
['pe_W', 'pe_b', 'pos', 't_lin1_W', 't_lin1_b', 't_lin2_W', 't_lin2_b', 'ada_W', 'ada_b', 'cap_lin1_W', 'cap_lin1_b', 'cap_lin2_W', 'cap_lin2_b',
  'emb_table', 'norm_out_sst', 'proj_out_W', 'proj_out_b'].forEach((k) => { W[k] = f64(fx[k]); });

const xTok = f64(fx.x_tok);
const out = P.forward(W, xTok, fx.toks, fx.t);
const R = fx.ref;

report.timestep_sin = near(out.e_sin, f64(R.e_sin), 'e_sin');
report.timestep_emb = near(out.e, f64(R.e), 'e');
report.adaln_six = near(out.six, f64(R.six), 'six');
report.patch_pos = near(out.xpe, f64(R.xpe), 'xpe');
report.caption_text = near(out.text, f64(R.text), 'text');
R.blk_out.forEach((b, l) => { report['block' + l] = near(out.blk_out[l], f64(b), 'block' + l); });
report.eps = near(out.eps_tok, f64(R.eps_tok), 'eps');

console.log('pixart B 層（逐層對 diffusers，Float64）通過，最大絕對誤差：' + JSON.stringify(report));
