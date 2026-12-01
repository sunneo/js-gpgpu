'use strict';
// 空 caption 的 null 嵌入（本專案的偏離，見 ops/pixart_cpu.js 與 CHANGELOG）：
//   1. 梯度：backward 給出的 ∂L/∂null_emb 與中央有限差分逐元素一致（門檻：相對 1e-6）。
//   2. 載入往返：unloadPixart → loadPixart 保留 text_null_emb。
// 權重：tools/pixart_train_fixture.json 的初始 state_dict，另加一個固定種子的 null_emb（舊 fixture 沒有此鍵）。
const assert = require('assert');
const fs = require('fs');
const path = require('path');
const PX = require('./pixart_cpu.js');
const GR = require('./pixart_grad.js');
const LD = require('./pixart_load.js');

const fx = JSON.parse(fs.readFileSync(path.join(__dirname, '..', 'tools', 'pixart_train_fixture.json'), 'utf8'));
const W = LD.loadPixart(fx.init, Object.assign({}, fx.cfg, { pos: fx.pos }));
const D = W.D, N = W.N, PD = W.pd;

// 固定種子的 LCG（不依賴 torch）
let seed = 12345;
const rnd = () => { seed = (seed * 1103515245 + 12345) % 2147483648; return seed / 2147483648; };
const gauss = () => { const u = rnd() + 1e-12, v = rnd(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); };
W.null_emb = Float64Array.from({ length: D }, () => 0.5 * gauss());
const x = Float64Array.from({ length: N * PD }, () => gauss());
const t = 20;

// 損失：Σ ε²（dEps＝2ε）
function loss() {
  const r = PX.forward(W, x, [], t);
  let s = 0;
  for (let i = 0; i < r.eps.length; i++) s += r.eps[i] * r.eps[i];
  return { s: s, r: r };
}
const base = loss();
const dEps = Float64Array.from(base.r.eps, (v) => 2 * v);
const G = GR.zerosLike(W);
GR.backward(W, base.r.cache, dEps, G);

// 中央有限差分
const h = 1e-4;   // 中央差分：截斷誤差 O(h²)≈1e-8，捨入誤差 ≈ 1e-16·|L|/h
let worst = 0;
for (let d = 0; d < D; d++) {
  const v0 = W.null_emb[d];
  W.null_emb[d] = v0 + h; const lp = loss().s;
  W.null_emb[d] = v0 - h; const lm = loss().s;
  W.null_emb[d] = v0;
  const fd = (lp - lm) / (2 * h);
  const ana = G.null_emb[d];
  const rel = Math.abs(ana - fd) / Math.max(1e-8, Math.abs(fd));
  worst = Math.max(worst, rel);
  assert.ok(rel <= 1e-6, 'null_emb[' + d + '] 梯度：解析 ' + ana + '，有限差分 ' + fd + '（相對誤差 ' + rel + '）');
}

// 載入往返
const unl = LD.unloadPixart(W);
assert.ok(unl.text_null_emb, '反載入應輸出 text_null_emb');
const sd2 = Object.assign({}, fx.init, unl);
const W2 = LD.loadPixart(sd2, Object.assign({}, fx.cfg, { pos: fx.pos }));
for (let d = 0; d < D; d++) assert.strictEqual(W2.null_emb[d], W.null_emb[d], '往返後 null_emb 第 ' + d + ' 個不同');

// 沒有 null 嵌入時，空 caption 必須明確報錯（不默默使用零向量）
const W3 = Object.assign({}, W); delete W3.null_emb;
assert.throws(() => PX.forward(W3, x, [], t), /null_emb/);

console.log('空 caption null 嵌入：梯度對有限差分最大相對誤差 ' + worst.toExponential(2) + '（門檻 1e-6）；載入往返與缺值報錯 通過');
