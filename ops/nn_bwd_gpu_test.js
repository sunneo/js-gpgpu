'use strict';
// ops/nn_bwd_gpu.js 的 node 測試（沒有真 GPU，所以只驗兩件事）：
//  1. 靜態：每個著色器宣告的綁定（@binding）名稱都在函式本體被使用。auto layout 會丟掉沒用到的綁定，
//     派發時綁定表對不上會整個提交被拒、輸出全 0（見 CHANGELOG 1.2.0 的經驗）。
//  2. 退路：node 沒有 navigator.gpu，tryLayers 應退回 CPU 參考版並寫明原因，數值對 PyTorch fixture 通過。
// 真 WebGPU 的逐元素對拍在 examples/nn_bwd_gpu/index.html（Chrome 實機）。
const assert = require('assert');
const fs = require('fs');
const path = require('path');
const G = require('./nn_bwd_gpu.js');

const root = path.join(__dirname, '..', 'tools');
const fxb = JSON.parse(fs.readFileSync(path.join(root, 'nn_bwd_fixture.json'), 'utf8'));
const fxe = JSON.parse(fs.readFileSync(path.join(root, 'nn_extra_fixture.json'), 'utf8'));
const f32 = (a) => Float32Array.from(a);

// 1. 靜態綁定檢查
const SHADERS = ['WGSL_LIN_DX', 'WGSL_LIN_DW', 'WGSL_LIN_DB', 'WGSL_SILU_BWD', 'WGSL_GELU_BWD', 'WGSL_LN_BWD',
  'WGSL_MOD_DXH', 'WGSL_MOD_DS', 'WGSL_MHA_BWD_DQ', 'WGSL_MHA_BWD_DKV', 'WGSL_TIMESTEP_SIN'];
const bindingReport = {};
for (const name of SHADERS) {
  const code = G[name];
  assert.ok(typeof code === 'string' && code.length > 0, name + ' 應為字串');
  const re = /@binding\((\d+)\)\s+var<[^>]*>\s+(\w+)\s*:/g;
  let m; const decl = [];
  while ((m = re.exec(code)) !== null) decl.push({ idx: +m[1], name: m[2] });
  assert.ok(decl.length > 0, name + ' 沒有任何綁定');
  for (const d of decl) {
    const uses = code.split(new RegExp('\\b' + d.name + '\\b')).length - 1;
    assert.ok(uses >= 2, name + ' 的綁定 ' + d.idx + '（' + d.name + '）宣告了但沒有被使用');
  }
  // 綁定索引要連續從 0 開始（與 runWgsl 的 entries 對應）
  decl.sort((a, b) => a.idx - b.idx);
  decl.forEach((d, i) => assert.strictEqual(d.idx, i, name + ' 綁定索引不連續'));
  bindingReport[name] = decl.length;
}

// 2. 退路：CPU 參考版（node 沒有 navigator.gpu）
const worst = {};
const check = (label, got, want, tolAbs, tolRel) => {
  assert.strictEqual(got.length, want.length, label + ' 長度');
  let w = 0;
  for (let i = 0; i < want.length; i++) {
    const err = Math.abs(got[i] - want[i]);
    assert.ok(err <= tolAbs + tolRel * Math.abs(want[i]), label + ' 第 ' + i + ' 個：got ' + got[i] + ' want ' + want[i]);
    w = Math.max(w, err);
  }
  worst[label] = w;
};
const TOL_A = 1e-6, TOL_R = 1e-5;

(async () => {
  const lin = fxb.linear;
  const L = await G.linearBwd(f32(lin.dy), f32(lin.x), f32(lin.W), lin.R, lin.Din, lin.Dout, {});
  check('linear_dx', L.result.dx, f32(lin.dx), TOL_A, TOL_R);
  check('linear_dW', L.result.dW, f32(lin.dW), TOL_A, TOL_R);
  check('linear_db', L.result.db, f32(lin.db), TOL_A, TOL_R);
  assert.strictEqual(L.info.layer, 'cpu-js');
  assert.ok(L.info.reason.length > 0, '退路要寫明原因');

  const s = fxb.silu;
  check('silu_dx', (await G.siluBwd(f32(s.dy), f32(s.x), {})).result, f32(s.dx), TOL_A, TOL_R);
  const ln = fxb.layer_norm_noaffine;
  check('layer_norm_noaffine_bwd', (await G.layerNormNoAffineBwd(f32(ln.dy), f32(ln.x), ln.T, ln.D, ln.eps, {})).result, f32(ln.dx), TOL_A, TOL_R);
  const ge = fxb.gelu_tanh;
  check('gelu_tanh_bwd', (await G.geluTanhBwd(f32(ge.dy), f32(ge.x), {})).result, f32(ge.dx), TOL_A, TOL_R);
  const mh = fxb.mha_noncausal;
  const M = await G.mhaNoncausalBwd(f32(mh.dy), f32(mh.q), f32(mh.k), f32(mh.v), mh.T, mh.H, mh.hd, {});
  check('mha_dq', M.result.dq, f32(mh.dq), TOL_A, TOL_R);
  check('mha_dk', M.result.dk, f32(mh.dk), TOL_A, TOL_R);
  check('mha_dv', M.result.dv, f32(mh.dv), TOL_A, TOL_R);
  const md = fxb.modulate;
  const MD = await G.modulateBwd(f32(md.dy), f32(md.xh), f32(md.s), md.B, md.N, md.D, {});
  check('modulate_dxh', MD.result.dxh, f32(md.dxh), TOL_A, TOL_R);
  check('modulate_ds', MD.result.ds, f32(md.ds), TOL_A, TOL_R);
  check('modulate_dsh', MD.result.dsh, f32(md.dsh), TOL_A, TOL_R);

  const te = fxe.timestep_sin;
  const TS = await G.timestepSin(te.t, te.dim, te.flip_sin_to_cos, te.downscale_freq_shift, undefined, {});
  check('timestep_sin', TS.result, f32(te.y), 2e-4, 0);

  console.log('nn_bwd_gpu 靜態綁定檢查通過：' + JSON.stringify(bindingReport));
  console.log('nn_bwd_gpu 退路（CPU 參考，node 無 WebGPU）最大誤差：' + JSON.stringify(worst));
  console.log('nn_bwd_gpu 退路原因範例：' + L.info.reason);
})().catch((e) => { console.error(e); process.exit(1); });
