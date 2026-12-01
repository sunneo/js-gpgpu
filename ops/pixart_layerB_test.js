'use strict';
// 移植自 diffusers v0.35.2 的 PixArtTransformer2DModel（Apache-2.0）：逐層對 diffusers 的輸出（Float64）。
// 權重來源：tools/pixart_fixture.json 內的 diffusers state_dict（鍵名原樣），經 ops/pixart_load.js 的載入器對應到參數。
// 期望值：同一次 diffusers 前向的中間輸出（tools/gen_pixart_fixture.py 產生，權重全部重新隨機、小尺寸）。
// 門檻：絕對 1e-6 加相對 1e-6（Float64 CPU 的容差，peer 指定；時間步為 float32 運算，與 diffusers 的 float32 Timesteps 同路徑）。這一層只驗前向；反向與 WGSL 版是之後的工作。
// 用法：node ops/pixart_layerB_test.js [--mutate]   --mutate：把一個權重放大 1%，測試必須失敗（確認門檻有效）。
const assert = require('assert');
const fs = require('fs');
const path = require('path');
const P = require('./pixart_cpu.js');
const LD = require('./pixart_load.js');

const fx = JSON.parse(fs.readFileSync(path.join(__dirname, '..', 'tools', 'pixart_fixture.json'), 'utf8'));
const f64 = (a) => Float64Array.from(a);
const report = {};

function near(got, want, label) {
  assert.strictEqual(got.length, want.length, label + ' 長度');
  let worst = 0;
  for (let i = 0; i < want.length; i++) {
    const err = Math.abs(got[i] - want[i]);
    assert.ok(err <= 1e-6 + 1e-6 * Math.abs(want[i]), label + ' 第 ' + i + ' 個：got ' + got[i] + ' want ' + want[i]);
    worst = Math.max(worst, err);
  }
  return worst;
}

const sd = fx.state_dict;
if (process.argv.includes('--mutate')) {
  // 突變測試：一個權重放大 1%，之後的比對必須失敗
  const e = sd['transformer_blocks.0.attn1.to_q.weight'];
  e.data = e.data.slice(); e.data[0] *= 1.01;
}
const W = LD.loadPixart(sd, {
  D: fx.D, heads: fx.heads, hd: fx.hd, L: fx.L, C: fx.C, P: fx.P, N: fx.N, vocab: 13,
  pos: sd['pos_embed.pos_embed'].data,   // 非持久緩衝區，不在 state_dict 內
});
const fwd = P.forward(W, f64(fx.x_tok), fx.toks, fx.t);
const out = { e_sin: fwd.cache.eSin, e: fwd.cache.e, six: fwd.cache.six, xpe: fwd.cache.xpe, text: fwd.cache.text, blk_out: fwd.cache.blocks.map((b) => b.hOut), eps_tok: fwd.eps };
const R = fx.ref;

try {
  report.timestep_sin = near(out.e_sin, f64(R.e_sin), 'e_sin');
  report.timestep_emb = near(out.e, f64(R.e), 'e');
  report.adaln_six = near(out.six, f64(R.six), 'six');
  report.patch_pos = near(out.xpe, f64(R.xpe), 'xpe');
  report.caption_text = near(out.text, f64(R.text), 'text');
  R.blk_out.forEach((b, l) => { report['block' + l] = near(out.blk_out[l], f64(b), 'block' + l); });
  report.eps = near(out.eps_tok, f64(R.eps_tok), 'eps');
} catch (e) {
  if (process.argv.includes('--mutate')) { console.log('突變測試：比對失敗（預期）：' + e.message.slice(0, 160)); process.exit(0); }
  throw e;
}
if (process.argv.includes('--mutate')) { console.log('突變測試失敗：突變後仍通過，門檻無效'); process.exit(1); }
console.log('PixArt 移植（逐層對 diffusers 0.35.2，Float64）通過，最大絕對誤差：' + JSON.stringify(report));
