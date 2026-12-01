'use strict';
// 移植自 diffusers v0.35.2 的 PixArt 整模型對拍（同權重、同資料，Float64）：
//   前向損失（每步）、第 0 步梯度（逐名）、3 步 AdamW 後的權重（逐名）、EMA（逐名）、DDPM 排程與 add_noise、DDIM 4 步取樣。
// fixture：tools/pixart_train_fixture.json（tools/gen_pixart_train_fixture.py，diffusers 0.35.2，固定種子）。
// 門檻：損失相對 1e-6、梯度與權重絕對 1e-6（寬於 Float64 的運算誤差，原因：diffusers 的 Timesteps 用 float32，與移植版的 Float64 時間步有 1e-8 級差，見 ops/pixart_cpu.js 檔頭第 1 點）；DDPM 的 ᾱ 來自 diffusers 的 float32，
//       比較時相對 1e-6；DDIM 取樣因 ᾱ 精度，絕對 1e-5。
// 用法：node ops/pixart_train_test.js [--mutate]   --mutate：一個權重放大 1%，必須失敗。
const assert = require('assert');
const fs = require('fs');
const path = require('path');
const PX = require('./pixart_cpu.js');
const GR = require('./pixart_grad.js');
const LD = require('./pixart_load.js');
const TR = require('./pixart_train.js');

const fx = JSON.parse(fs.readFileSync(path.join(__dirname, '..', 'tools', 'pixart_train_fixture.json'), 'utf8'));
const f64 = (a) => Float64Array.from(a);
const report = {};
const mutate = process.argv.includes('--mutate');

function cmpArr(got, want, tol, label) {
  assert.strictEqual(got.length, want.length, label + ' 長度');
  let worst = 0;
  for (let i = 0; i < want.length; i++) {
    const err = Math.abs(got[i] - want[i]);
    assert.ok(err <= tol, label + ' 第 ' + i + ' 個：got ' + got[i] + ' want ' + want[i] + '（誤差 ' + err + '）');
    worst = Math.max(worst, err);
  }
  return worst;
}
// 逐名容差：時間步嵌入的第一層權重（timestep_embedder.linear_1）的梯度受 diffusers 的 float32 時間步影響（第 0 步梯度差 3.9e-8），
// Adam 對近零梯度的正規化會把它放大到權重上，3 步後約 7e-5（實測）。其餘張量仍用 tol。
const LOOSE_KEY = /^adaln_single.emb.timestep_embedder.linear_1./;
const LOOSE_TOL = 1e-4;   // 實測：權重 1.1e-5、EMA 1.1e-5（float32 時間步的殘留）；取 10 倍餘裕
function cmpNamed(gotMap, wantMap, tol, label, loose) {
  const gk = Object.keys(gotMap).sort(), wk = Object.keys(wantMap).sort();
  assert.deepStrictEqual(gk, wk, label + ' 鍵名集合不符');
  let worst = 0;
  gk.forEach((k) => { worst = Math.max(worst, cmpArr(gotMap[k].data, wantMap[k], (loose && LOOSE_KEY.test(k)) ? LOOSE_TOL : tol, label + ' ' + k)); });
  return worst;
}

const meta = Object.assign({}, fx.cfg, { pos: fx.pos });
const W = LD.loadPixart(fx.init, meta);
if (mutate) W.blocks[0].a1_q_W[0] *= 1.01;
const Nn = fx.cfg.N, PD = fx.cfg.pd, Bn = fx.batches[0].toks.length;
const T = fx.cfg.T;

try {
  // ---- 訓練：3 步（每步 2 筆樣本，批次平均的 MSE；每步 前向→損失→反向→AdamW→EMA）----
  const opt = TR.adamwInit(W);
  const ema = TR.emaInit(W, { decay: fx.ema_decay });
  report.loss_rel = [];
  let grads0Worst = 0;
  for (let s = 0; s < fx.batches.length; s++) {
    const bt = fx.batches[s];
    const G = GR.zerosLike(W);
    const scale = 2 / (Bn * Nn * PD);
    let lsum = 0;
    for (let b = 0; b < Bn; b++) {
      const x = f64(bt.x.slice(b * Nn * PD, (b + 1) * Nn * PD));
      const tgt = f64(bt.tgt.slice(b * Nn * PD, (b + 1) * Nn * PD));
      const res = PX.forward(W, x, bt.toks[b], bt.t[b]);
      const dEps = new Float64Array(Nn * PD);
      for (let i = 0; i < Nn * PD; i++) { const d = res.eps[i] - tgt[i]; lsum += d * d; dEps[i] = d * scale; }
      GR.backward(W, res.cache, dEps, G);
    }
    const loss = lsum / (Bn * Nn * PD);
    const rel = Math.abs(loss - fx.step_losses[s]) / Math.abs(fx.step_losses[s]);
    assert.ok(rel <= 1e-6, '第 ' + s + ' 步損失：JS ' + loss + '，diffusers ' + fx.step_losses[s] + '（相對誤差 ' + rel + '）');
    report.loss_rel.push(+rel.toExponential(2));
    if (s === 0) grads0Worst = cmpNamed(LD.unloadPixart(G), fx.grads0, 1e-6, '第 0 步梯度');
    TR.adamwStep(W, G, opt, { lr: fx.lr, wd: 0.01 });
    TR.emaStep(ema, W);
  }
  report.grad0_maxabs_err_bound = grads0Worst;
  report.final_weights_maxabs_err_bound = cmpNamed(LD.unloadPixart(W), fx.final, 1e-6, '3 步後權重', true);
  report.ema_maxabs_err_bound = cmpNamed(LD.unloadPixart(ema.shadow), fx.ema, 1e-6, 'EMA 權重', true);

  // ---- DDPM：排程 ᾱ（與 diffusers 的 float32 比較）與 add_noise ----
  const ac = TR.ddpmAlphasCumprod(T, 1e-4, 0.02);
  let acRelWorst = 0;
  for (let i = 0; i < T; i++) acRelWorst = Math.max(acRelWorst, Math.abs(ac[i] - fx.ddpm.alphas_cumprod[i]) / fx.ddpm.alphas_cumprod[i]);
  assert.ok(acRelWorst <= 1e-6, 'ᾱ 相對誤差 ' + acRelWorst);
  report.ddpm_alpha_rel = +acRelWorst.toExponential(2);
  const xt = TR.ddpmAddNoise(f64(fx.ddpm.x0), f64(fx.ddpm.noise), ac[fx.ddpm.t]);
  report.ddpm_addnoise_maxabs_err = cmpArr(xt, f64(fx.ddpm.xt), 1e-5, 'add_noise');
  // ---- DDPM 祖先取樣的一步（t＝50 有雜訊項，t＝0 沒有）：雜訊與 diffusers 相同（固定種子）；ᾱ 用 Float64 排程 ----
  report.ddpm_step_maxabs_err = fx.ddpm_step.map((st) => cmpArr(TR.ddpmStep(f64(st.x), f64(st.eps), st.t, ac, f64(st.noise)), f64(st.out), 1e-5, 'DDPM step t=' + st.t));

  // ---- DDIM：4 步取樣（模型用訓練後的權重，η＝0） ----
  const ts = TR.ddimTimesteps(T, fx.ddim.steps);
  assert.deepStrictEqual(ts, fx.ddim.timesteps, 'DDIM 時間步');
  let x = f64(fx.ddim.xs[0]);
  let ddimWorst = 0;
  for (let i = 0; i < ts.length; i++) {
    const eps = PX.forward(W, x, fx.ddim.toks, ts[i]).eps;
    x = TR.ddimStep(x, eps, ts[i], fx.ddim.steps, ac, T);
    ddimWorst = Math.max(ddimWorst, cmpArr(x, f64(fx.ddim.xs[i + 1]), 1e-5, 'DDIM 第 ' + (i + 1) + ' 步'));
  }
  report.ddim_maxabs_err_bound = ddimWorst;
} catch (e) {
  if (mutate) { console.log('突變測試：比對失敗（預期）：' + String(e.message).slice(0, 180)); process.exit(0); }
  throw e;
}
if (mutate) { console.log('突變測試失敗：突變後仍通過，門檻無效'); process.exit(1); }
console.log('PixArt 移植整模型對拍（diffusers 0.35.2，Float64）通過：' + JSON.stringify(report));
