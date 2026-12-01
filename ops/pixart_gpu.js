'use strict';
// PixArt 移植（移植自 diffusers v0.35.2，Apache-2.0）的 WebGPU 前向（WGSL）。第一階段：整模型「前向」在 GPU 上算，與 ops/pixart_cpu.js 的 CPU 移植版同權重同輸入對拍。
// 尚未做：GPU 反向、AdamW、EMA（因此產品路徑還不能用 GPU 訓練；只有前向可用於取樣的對拍驗證）。
// 結構與 pixart_cpu.js 的 forward 完全相同（每個運算一個 WGSL 核心，f32）；每個運算之間資料回到 CPU（先求正確，之後再合併成一次提交、權重常駐）。
// 核心：linear（擬 nn.Linear）、silu、layer_norm_noaffine（重用 nn_extra_gpu 已驗證的核心）、gelu_tanh（同上）、modulate、gate_residual、attention（自注意力與交叉注意力，Tq≠Tk，非因果）。
// 小向量（時間步正弦、文字嵌入列的取出）仍在 CPU 做，與 pixart_cpu.js 相同。
// 誤差界（f32 對 Float64 CPU 移植版）：見 examples/pixart_gpu/index.html 在真 Chrome 的實測；門檻寫在頁面與 CHANGELOG。
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory(require('./nn_ops.js'), require('./pixart_cpu.js'), require('./pixart_grad.js'), require('./pixart_train.js'));
  else root.FaPixartGpu = factory(root.FaNnOps, root.FaPixartCpu, root.FaPixartGrad, root.FaPixartTrain);
}(typeof self !== 'undefined' ? self : this, function (nn, PX, GR, TR) {
  'use strict';

  // LayerNorm（無仿射）與 GELU(tanh) 的核心：與 nn_extra_gpu.js 內的 WGSL 逐字相同（那兩個核心已在真 Chrome 驗證）；複製進來是為了嵌入版不必載入 nn_extra_gpu
  const WGSL_LN_NOAFFINE = `
struct P { T: u32, D: u32, eps: f32, pad: u32 }
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@group(0) @binding(2) var<uniform> p: P;
// @kernel layer_norm_noaffine
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let t = gid.x;
  if (t >= p.T) { return; }
  let base = t * p.D;
  var mean: f32 = 0.0;
  for (var i: u32 = 0u; i < p.D; i = i + 1u) { mean = mean + x[base + i]; }
  mean = mean / f32(p.D);
  var v: f32 = 0.0;
  for (var i: u32 = 0u; i < p.D; i = i + 1u) { let d = x[base + i] - mean; v = v + d * d; }
  v = v / f32(p.D);
  let inv = 1.0 / sqrt(v + p.eps);
  for (var i: u32 = 0u; i < p.D; i = i + 1u) { y[base + i] = (x[base + i] - mean) * inv; }
}
`;
  const WGSL_GELU_TANH = `
struct P { n: u32, pad0: u32, pad1: u32, pad2: u32 }
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@group(0) @binding(2) var<uniform> p: P;
// @kernel gelu_tanh
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= p.n) { return; }
  let v = x[i];
  let c = 0.7978845608028654;
  y[i] = 0.5 * v * (1.0 + tanh(c * (v + 0.044715 * v * v * v)));
}
`;
  const NXG = { WGSL_LN_NOAFFINE, WGSL_GELU_TANH };
  // 嵌入版（沒有 require、沒有全域 FaNnOps）由呼叫端接上 nn_ops：PixartGpu.setDeps({ nn })
  function setDeps(d) { if (d && d.nn) nn = d.nn; }
  const HDR = (n, extra) => 'struct P { ' + extra + ' }\n' + n;
  const WGSL_LINEAR = `
struct P { R: u32, Din: u32, Dout: u32, pad: u32 }
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<uniform> p: P;
// @kernel pixart_linear
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let id = gid.x + gid.y * 4194240u;
  if (id >= p.R * p.Dout) { return; }
  let r = id / p.Dout; let o = id % p.Dout;
  var acc: f32 = b[o];
  for (var i: u32 = 0u; i < p.Din; i = i + 1u) { acc = acc + x[r * p.Din + i] * w[o * p.Din + i]; }
  y[id] = acc;
}
`;
  const WGSL_SILU = `
struct P { n: u32, a: u32, b: u32, c: u32 }
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@group(0) @binding(2) var<uniform> p: P;
// @kernel pixart_silu
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x + gid.y * 4194240u;
  if (i >= p.n) { return; }
  y[i] = x[i] / (1.0 + exp(-x[i]));
}
`;
  // y[r,d] = n[r,d]·(1 + scale[d]) + shift[d]
  const WGSL_MODULATE = `
struct P { n: u32, D: u32, a: u32, b: u32 }
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> scale: array<f32>;
@group(0) @binding(2) var<storage, read> shift: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<uniform> p: P;
// @kernel pixart_modulate
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x + gid.y * 4194240u;
  if (i >= p.n) { return; }
  let d = i % p.D;
  y[i] = x[i] * (1.0 + scale[d]) + shift[d];
}
`;
  // y[r,d] = h[r,d] + gate[d]·a[r,d]
  const WGSL_GATE_RES = `
struct P { n: u32, D: u32, a: u32, b: u32 }
@group(0) @binding(0) var<storage, read> h: array<f32>;
@group(0) @binding(1) var<storage, read> gate: array<f32>;
@group(0) @binding(2) var<storage, read> a: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<uniform> p: P;
// @kernel pixart_gate_res
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x + gid.y * 4194240u;
  if (i >= p.n) { return; }
  y[i] = h[i] + gate[i % p.D] * a[i];
}
`;
  const WGSL_ADD = `
struct P { n: u32, a: u32, b: u32, c: u32 }
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> z: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> p: P;
// @kernel pixart_add
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x + gid.y * 4194240u;
  if (i >= p.n) { return; }
  y[i] = x[i] + z[i];
}
`;
  // 非因果多頭注意力（自注意力與交叉注意力）：q 為 Tq×(H·hd)，k、v 為 Tk×(H·hd)；縮放 1/√hd。每個輸出元素一個工作項（三趟：最大值、分母、加權和）
  const WGSL_ATTN = `
struct P { Tq: u32, Tk: u32, H: u32, hd: u32 }
@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> k: array<f32>;
@group(0) @binding(2) var<storage, read> v: array<f32>;
@group(0) @binding(3) var<storage, read_write> o: array<f32>;
@group(0) @binding(4) var<uniform> p: P;
// @kernel pixart_attention
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let id = gid.x + gid.y * 4194240u;
  let D = p.H * p.hd;
  if (id >= p.Tq * D) { return; }
  let i = id / D; let c = id % D; let h = c / p.hd; let off = h * p.hd;
  let sc = 1.0 / sqrt(f32(p.hd));
  var mx: f32 = -3.4e38;
  for (var j: u32 = 0u; j < p.Tk; j = j + 1u) {
    var dot: f32 = 0.0;
    for (var e: u32 = 0u; e < p.hd; e = e + 1u) { dot = dot + q[i * D + off + e] * k[j * D + off + e]; }
    mx = max(mx, dot * sc);
  }
  var z: f32 = 0.0;
  for (var j: u32 = 0u; j < p.Tk; j = j + 1u) {
    var dot: f32 = 0.0;
    for (var e: u32 = 0u; e < p.hd; e = e + 1u) { dot = dot + q[i * D + off + e] * k[j * D + off + e]; }
    z = z + exp(dot * sc - mx);
  }
  var acc: f32 = 0.0;
  for (var j: u32 = 0u; j < p.Tk; j = j + 1u) {
    var dot: f32 = 0.0;
    for (var e: u32 = 0u; e < p.hd; e = e + 1u) { dot = dot + q[i * D + off + e] * k[j * D + off + e]; }
    acc = acc + (exp(dot * sc - mx) / z) * v[j * D + c];
  }
  o[id] = acc;
}
`;

  // ---- 反向與優化器的核心 ----
  // linear 反向：dX[r,i]＝Σ_o dY[r,o]·W[o,i]；dW[o,i]＝Σ_r dY[r,o]·X[r,i]；db[o]＝Σ_r dY[r,o]
  const WGSL_LIN_DX = `
struct P { R: u32, Din: u32, Dout: u32, pad: u32 }
@group(0) @binding(0) var<storage, read> dy: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read_write> dx: array<f32>;
@group(0) @binding(3) var<uniform> p: P;
// @kernel pixart_lin_dx
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let id = gid.x + gid.y * 4194240u;
  if (id >= p.R * p.Din) { return; }
  let r = id / p.Din; let i = id % p.Din;
  var acc: f32 = 0.0;
  for (var o: u32 = 0u; o < p.Dout; o = o + 1u) { acc = acc + dy[r * p.Dout + o] * w[o * p.Din + i]; }
  dx[id] = acc;
}
`;
  const WGSL_LIN_DW = `
struct P { R: u32, Din: u32, Dout: u32, pad: u32 }
@group(0) @binding(0) var<storage, read> dy: array<f32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> dw: array<f32>;
@group(0) @binding(3) var<uniform> p: P;
// @kernel pixart_lin_dw
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let id = gid.x + gid.y * 4194240u;
  if (id >= p.Dout * p.Din) { return; }
  let o = id / p.Din; let i = id % p.Din;
  var acc: f32 = 0.0;
  for (var r: u32 = 0u; r < p.R; r = r + 1u) { acc = acc + dy[r * p.Dout + o] * x[r * p.Din + i]; }
  dw[id] = acc;
}
`;
  const WGSL_COLSUM = `
struct P { R: u32, C: u32, a: u32, b: u32 }
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> s: array<f32>;
@group(0) @binding(2) var<uniform> p: P;
// @kernel pixart_colsum
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = gid.x;
  if (c >= p.C) { return; }
  var acc: f32 = 0.0;
  for (var r: u32 = 0u; r < p.R; r = r + 1u) { acc = acc + x[r * p.C + c]; }
  s[c] = acc;
}
`;
  const WGSL_GELU_BWD = `
struct P { n: u32, a: u32, b: u32, c: u32 }
@group(0) @binding(0) var<storage, read> dy: array<f32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> dx: array<f32>;
@group(0) @binding(3) var<uniform> p: P;
// @kernel pixart_gelu_bwd
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x + gid.y * 4194240u;
  if (i >= p.n) { return; }
  let v = x[i]; let c = 0.7978845608028654;
  let u = c * (v + 0.044715 * v * v * v);
  let t = tanh(u);
  let du = c * (1.0 + 3.0 * 0.044715 * v * v);
  dx[i] = dy[i] * (0.5 * (1.0 + t) + 0.5 * v * (1.0 - t * t) * du);
}
`;
  const WGSL_SILU_BWD = `
struct P { n: u32, a: u32, b: u32, c: u32 }
@group(0) @binding(0) var<storage, read> dy: array<f32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> dx: array<f32>;
@group(0) @binding(3) var<uniform> p: P;
// @kernel pixart_silu_bwd
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x + gid.y * 4194240u;
  if (i >= p.n) { return; }
  let s = 1.0 / (1.0 + exp(-x[i]));
  dx[i] = dy[i] * s * (1.0 + x[i] * (1.0 - s));
}
`;
  // 無仿射 LayerNorm 反向（每列一個工作項）：dx＝inv·(dy − mean(dy) − y·mean(dy·y))
  const WGSL_LN_BWD = `
struct P { T: u32, D: u32, eps: f32, pad: u32 }
@group(0) @binding(0) var<storage, read> dy: array<f32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> dx: array<f32>;
@group(0) @binding(3) var<uniform> p: P;
// @kernel pixart_ln_bwd
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let t = gid.x;
  if (t >= p.T) { return; }
  let base = t * p.D;
  var mean: f32 = 0.0;
  for (var i: u32 = 0u; i < p.D; i = i + 1u) { mean = mean + x[base + i]; }
  mean = mean / f32(p.D);
  var v: f32 = 0.0;
  for (var i: u32 = 0u; i < p.D; i = i + 1u) { let d = x[base + i] - mean; v = v + d * d; }
  v = v / f32(p.D);
  let inv = 1.0 / sqrt(v + p.eps);
  var mdy: f32 = 0.0; var mdyy: f32 = 0.0;
  for (var i: u32 = 0u; i < p.D; i = i + 1u) {
    let y = (x[base + i] - mean) * inv;
    mdy = mdy + dy[base + i]; mdyy = mdyy + dy[base + i] * y;
  }
  mdy = mdy / f32(p.D); mdyy = mdyy / f32(p.D);
  for (var i: u32 = 0u; i < p.D; i = i + 1u) {
    let y = (x[base + i] - mean) * inv;
    dx[base + i] = inv * (dy[base + i] - mdy - y * mdyy);
  }
}
`;
  // 注意力反向。dq：每個 (i,c) 一個工作項；dk、dv：每個 (j,c) 一個工作項（逐列重算 softmax，不存 P）
  const ATTN_COMMON = `
struct P { Tq: u32, Tk: u32, H: u32, hd: u32 }
`;
  const WGSL_ATTN_DQ = ATTN_COMMON + `
@group(0) @binding(0) var<storage, read> dO: array<f32>;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> k: array<f32>;
@group(0) @binding(3) var<storage, read> v: array<f32>;
@group(0) @binding(4) var<storage, read_write> dq: array<f32>;
@group(0) @binding(5) var<uniform> p: P;
fn score(i: u32, j: u32, off: u32, D: u32) -> f32 {
  var dot: f32 = 0.0;
  for (var e: u32 = 0u; e < p.hd; e = e + 1u) { dot = dot + q[i * D + off + e] * k[j * D + off + e]; }
  return dot / sqrt(f32(p.hd));
}
fn dpv(i: u32, j: u32, off: u32, D: u32) -> f32 {
  var a: f32 = 0.0;
  for (var e: u32 = 0u; e < p.hd; e = e + 1u) { a = a + dO[i * D + off + e] * v[j * D + off + e]; }
  return a;
}
// @kernel pixart_attn_dq
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let id = gid.x + gid.y * 4194240u;
  let D = p.H * p.hd;
  if (id >= p.Tq * D) { return; }
  let i = id / D; let c = id % D; let off = (c / p.hd) * p.hd;
  let sc = 1.0 / sqrt(f32(p.hd));
  var mx: f32 = -3.4e38;
  for (var j: u32 = 0u; j < p.Tk; j = j + 1u) { mx = max(mx, score(i, j, off, D)); }
  var z: f32 = 0.0;
  for (var j: u32 = 0u; j < p.Tk; j = j + 1u) { z = z + exp(score(i, j, off, D) - mx); }
  var rowDot: f32 = 0.0;
  for (var j: u32 = 0u; j < p.Tk; j = j + 1u) { rowDot = rowDot + (exp(score(i, j, off, D) - mx) / z) * dpv(i, j, off, D); }
  var acc: f32 = 0.0;
  for (var j: u32 = 0u; j < p.Tk; j = j + 1u) {
    let pij = exp(score(i, j, off, D) - mx) / z;
    acc = acc + pij * (dpv(i, j, off, D) - rowDot) * sc * k[j * D + c];
  }
  dq[id] = acc;
}
`;
  const WGSL_ATTN_DKV = ATTN_COMMON + `
@group(0) @binding(0) var<storage, read> dO: array<f32>;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> k: array<f32>;
@group(0) @binding(3) var<storage, read> v: array<f32>;
@group(0) @binding(4) var<storage, read_write> dk: array<f32>;
@group(0) @binding(5) var<storage, read_write> dv: array<f32>;
@group(0) @binding(6) var<uniform> p: P;
fn score(i: u32, j: u32, off: u32, D: u32) -> f32 {
  var dot: f32 = 0.0;
  for (var e: u32 = 0u; e < p.hd; e = e + 1u) { dot = dot + q[i * D + off + e] * k[j * D + off + e]; }
  return dot / sqrt(f32(p.hd));
}
fn dpv(i: u32, j: u32, off: u32, D: u32) -> f32 {
  var a: f32 = 0.0;
  for (var e: u32 = 0u; e < p.hd; e = e + 1u) { a = a + dO[i * D + off + e] * v[j * D + off + e]; }
  return a;
}
// @kernel pixart_attn_dkv
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let id = gid.x + gid.y * 4194240u;
  let D = p.H * p.hd;
  if (id >= p.Tk * D) { return; }
  let j = id / D; let c = id % D; let off = (c / p.hd) * p.hd;
  let sc = 1.0 / sqrt(f32(p.hd));
  var accK: f32 = 0.0; var accV: f32 = 0.0;
  for (var i: u32 = 0u; i < p.Tq; i = i + 1u) {
    var mx: f32 = -3.4e38;
    for (var jj: u32 = 0u; jj < p.Tk; jj = jj + 1u) { mx = max(mx, score(i, jj, off, D)); }
    var z: f32 = 0.0;
    for (var jj: u32 = 0u; jj < p.Tk; jj = jj + 1u) { z = z + exp(score(i, jj, off, D) - mx); }
    var rowDot: f32 = 0.0;
    for (var jj: u32 = 0u; jj < p.Tk; jj = jj + 1u) { rowDot = rowDot + (exp(score(i, jj, off, D) - mx) / z) * dpv(i, jj, off, D); }
    let pij = exp(score(i, j, off, D) - mx) / z;
    accV = accV + pij * dO[i * D + c];
    accK = accK + pij * (dpv(i, j, off, D) - rowDot) * sc * q[i * D + c];
  }
  dk[id] = accK; dv[id] = accV;
}
`;
  // AdamW（torch.optim.AdamW 的運算順序：先衰減、再更新）；uniform：n、lr、b1、b2、eps、wd、c1、c2
  const WGSL_ADAMW = `
struct P { n: u32, lr: f32, b1: f32, b2: f32, eps: f32, wd: f32, c1: f32, c2: f32 }
@group(0) @binding(0) var<storage, read_write> pr: array<f32>;
@group(0) @binding(1) var<storage, read_write> m: array<f32>;
@group(0) @binding(2) var<storage, read_write> vv: array<f32>;
@group(0) @binding(3) var<storage, read> g: array<f32>;
@group(0) @binding(4) var<uniform> p: P;
// @kernel pixart_adamw
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x + gid.y * 4194240u;
  if (i >= p.n) { return; }
  var w = pr[i] * (1.0 - p.lr * p.wd);
  let mi = p.b1 * m[i] + (1.0 - p.b1) * g[i];
  let vi = p.b2 * vv[i] + (1.0 - p.b2) * g[i] * g[i];
  w = w - p.lr * (mi / p.c1) / (sqrt(vi / p.c2) + p.eps);
  pr[i] = w; m[i] = mi; vv[i] = vi;
}
`;
  // EMA：shadow ← shadow − (1 − decay)·(shadow − param)
  const WGSL_EMA = `
struct P { n: u32, om: f32, a: u32, b: u32 }
@group(0) @binding(0) var<storage, read_write> s: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<uniform> p: P;
// @kernel pixart_ema
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x + gid.y * 4194240u;
  if (i >= p.n) { return; }
  s[i] = s[i] - p.om * (s[i] - w[i]);
}
`;

  const f32 = (a) => (a instanceof Float32Array ? a : Float32Array.from(a));
  const ub = (u) => { const b = new ArrayBuffer(16); new Uint32Array(b, 0, u.length).set(u); return b; };
  const groups = (n) => Math.ceil(n / 64);
  const f64 = (a) => Float64Array.from(a);

  // dev：GPUDevice（真 WebGPU）。ops(dev)：所有 GPU 運算的小工具（每個運算一次派發＋回讀；先求正確）
  function makeOps(dev, D, H, hd) {
    const I = (a) => ({ data: f32(a), out: false }), O = (n) => ({ data: new Float32Array(n), out: true });
    const runAll = (code, bufs, u, n) => nn.runWgsl(dev, code, bufs, u, groups(n));
    const run = async (code, bufs, u, n) => (await runAll(code, bufs, ub(u), n))[0];
    const T = {};
    T.lin = (X, R, Din, Wt, b, Dout) => run(WGSL_LINEAR, [I(X), I(Wt), I(b || new Float32Array(Dout)), O(R * Dout)], [R, Din, Dout, 0], R * Dout);
    T.silu = (X) => run(WGSL_SILU, [I(X), O(X.length)], [X.length, 0, 0, 0], X.length);
    T.gelu = async (X) => (await nn.runWgsl(dev, NXG.WGSL_GELU_TANH, [I(X), O(X.length)], ub([X.length]), groups(X.length)))[0];
    T.ln = async (X, Tn) => { const b = new ArrayBuffer(16); new Uint32Array(b, 0, 2).set([Tn, D]); new Float32Array(b, 8, 1).set([1e-6]); return (await nn.runWgsl(dev, NXG.WGSL_LN_NOAFFINE, [I(X), O(Tn * D)], b, groups(Tn)))[0]; };
    T.modul = (X, sc, sh) => run(WGSL_MODULATE, [I(X), I(sc), I(sh), O(X.length)], [X.length, D, 0, 0], X.length);
    T.gres = (Hh, g, A) => run(WGSL_GATE_RES, [I(Hh), I(g), I(A), O(Hh.length)], [Hh.length, D, 0, 0], Hh.length);
    T.add = (X, Z) => run(WGSL_ADD, [I(X), I(Z), O(X.length)], [X.length, 0, 0, 0], X.length);
    T.attn = (Q, Tq, K, V, Tk) => run(WGSL_ATTN, [I(Q), I(K), I(V), O(Tq * D)], [Tq, Tk, H, hd], Tq * D);
    // 反向
    T.linBwd = async (dY, R, Dout, X, Din, Wt) => {
      const dX = await run(WGSL_LIN_DX, [I(dY), I(Wt), O(R * Din)], [R, Din, Dout, 0], R * Din);
      const dW = await run(WGSL_LIN_DW, [I(dY), I(X), O(Dout * Din)], [R, Din, Dout, 0], Dout * Din);
      const db = await run(WGSL_COLSUM, [I(dY), O(Dout)], [R, Dout, 0, 0], Dout);
      return { dX: f64(dX), dW: f64(dW), db: f64(db) };
    };
    T.geluBwd = async (dy, x) => f64(await run(WGSL_GELU_BWD, [I(dy), I(x), O(x.length)], [x.length, 0, 0, 0], x.length));
    T.siluBwd = async (dy, x) => f64(await run(WGSL_SILU_BWD, [I(dy), I(x), O(x.length)], [x.length, 0, 0, 0], x.length));
    T.lnBwd = async (dy, x, Tn) => { const b = new ArrayBuffer(16); new Uint32Array(b, 0, 2).set([Tn, D]); new Float32Array(b, 8, 1).set([1e-6]); return f64((await runAll(WGSL_LN_BWD, [I(dy), I(x), O(Tn * D)], b, Tn))[0]); };
    T.attnBwd = async (dO, q, Tq, k, v, Tk) => {
      const dq = await run(WGSL_ATTN_DQ, [I(dO), I(q), I(k), I(v), O(Tq * D)], [Tq, Tk, H, hd], Tq * D);
      const kv = await runAll(WGSL_ATTN_DKV, [I(dO), I(q), I(k), I(v), O(Tk * D), O(Tk * D)], ub([Tq, Tk, H, hd]), Tk * D);
      return { dq: f64(dq), dk: f64(kv[0]), dv: f64(kv[1]) };
    };
    // 優化器：p、m、v 為 Float64Array（值為 f32 可表示），g 為梯度；就地更新（上傳 f32、回讀 f32 再放回 Float64Array）
    T.adamw = async (p, m, v, g, o) => {
      const b = new ArrayBuffer(32), dv = new DataView(b);
      dv.setUint32(0, p.length, true); [o.lr, o.b1, o.b2, o.eps, o.wd, o.c1, o.c2].forEach((x, i) => dv.setFloat32(4 + 4 * i, x, true));
      const out = await runAll(WGSL_ADAMW, [{ data: f32(p), out: true }, { data: f32(m), out: true }, { data: f32(v), out: true }, I(g)], b, p.length);
      p.set(out[0]); m.set(out[1]); v.set(out[2]);
    };
    T.ema = async (s, w, decay) => {
      const b = new ArrayBuffer(16); new Uint32Array(b, 0, 1).set([s.length]); new Float32Array(b, 4, 1).set([1 - decay]);
      const out = await runAll(WGSL_EMA, [{ data: f32(s), out: true }, I(w)], b, s.length);
      s.set(out[0]);
    };
    return T;
  }

  // 前向（含 cache；欄位與 pixart_cpu.forward 的 cache 相同，值為 f32）。W、xTok、toks、t 同 pixart_cpu.forward。
  async function forwardCache(dev, W, xTok, toks, t, T0) {
    const D = W.D, N = W.N, pd = W.pd, H = W.heads, hd = W.hd, L = W.L;
    const T = T0 || makeOps(dev, D, H, hd);
    const useNull = toks.length === 0, Lt = useNull ? 1 : toks.length;
    if (useNull && !W.null_emb) throw new Error('空 caption 需要 W.null_emb（文字 null 嵌入）');
    const C = { xTok: f32(xTok), toks: toks.slice(), t: t, useNull: useNull, N: N, D: D, pd: pd, H: H, hd: hd, L: L, Lt: Lt, blocks: [] };
    const pe = await T.lin(xTok, N, pd, W.pe_W, W.pe_b, D);
    C.xpe = await T.add(pe, W.pos);
    C.eSin = PX.timestepSin256(t);
    C.u1 = await T.lin(C.eSin, 1, 256, W.t_lin1_W, W.t_lin1_b, D);
    C.h1 = await T.silu(C.u1);
    C.e = await T.lin(C.h1, 1, D, W.t_lin2_W, W.t_lin2_b, D);
    C.sE = await T.silu(C.e);
    C.six = await T.lin(C.sE, 1, D, W.ada_W, W.ada_b, 6 * D);
    C.er = new Float32Array(Lt * D);
    if (useNull) C.er.set(f32(W.null_emb)); else for (let j = 0; j < Lt; j++) for (let d = 0; d < D; d++) C.er[j * D + d] = W.emb_table[toks[j] * D + d];
    C.c1 = await T.lin(C.er, Lt, D, W.cap_lin1_W, W.cap_lin1_b, D);
    C.g2 = await T.gelu(C.c1);
    C.text = await T.lin(C.g2, Lt, D, W.cap_lin2_W, W.cap_lin2_b, D);
    let h = C.xpe;
    for (let l = 0; l < L; l++) {
      const B = W.blocks[l], b = { hIn: h };
      b.mod = new Float32Array(6 * D); for (let i = 0; i < 6 * D; i++) b.mod[i] = B.sst[i] + C.six[i];
      const sh = (k) => b.mod.subarray(k * D, (k + 1) * D);
      b.n1 = await T.ln(h, N); b.m1 = await T.modul(b.n1, sh(1), sh(0));
      b.q1 = await T.lin(b.m1, N, D, B.a1_q_W, B.a1_q_b, D); b.k1 = await T.lin(b.m1, N, D, B.a1_k_W, B.a1_k_b, D); b.v1 = await T.lin(b.m1, N, D, B.a1_v_W, B.a1_v_b, D);
      b.A1 = await T.attn(b.q1, N, b.k1, b.v1, N);
      b.a1 = await T.lin(b.A1, N, D, B.a1_o_W, B.a1_o_b, D);
      b.hp = await T.gres(h, sh(2), b.a1);
      b.q2 = await T.lin(b.hp, N, D, B.a2_q_W, B.a2_q_b, D); b.k2 = await T.lin(C.text, Lt, D, B.a2_k_W, B.a2_k_b, D); b.v2 = await T.lin(C.text, Lt, D, B.a2_v_W, B.a2_v_b, D);
      b.A2 = await T.attn(b.q2, N, b.k2, b.v2, Lt);
      b.a2 = await T.lin(b.A2, N, D, B.a2_o_W, B.a2_o_b, D);
      b.hpp = await T.add(b.hp, b.a2);
      b.n3 = await T.ln(b.hpp, N); b.m3 = await T.modul(b.n3, sh(4), sh(3));
      b.u = await T.lin(b.m3, N, D, B.ff1_W, B.ff1_b, 4 * D); b.g = await T.gelu(b.u);
      b.f = await T.lin(b.g, N, 4 * D, B.ff2_W, B.ff2_b, D);
      h = await T.gres(b.hpp, sh(5), b.f); b.hOut = h; C.blocks.push(b);
    }
    C.shiftO = new Float32Array(D); C.scaleO = new Float32Array(D);
    for (let d = 0; d < D; d++) { C.shiftO[d] = W.norm_out_sst[d] + C.e[d]; C.scaleO[d] = W.norm_out_sst[D + d] + C.e[d]; }
    C.hL = h; C.hn = await T.ln(h, N); C.mO = await T.modul(C.hn, C.scaleO, C.shiftO);
    const eps = await T.lin(C.mO, N, D, W.proj_out_W, W.proj_out_b, pd);
    return { eps: eps, cache: C };
  }
  async function forward(dev, W, xTok, toks, t) { const r = await forwardCache(dev, W, xTok, toks, t); return { eps: r.eps }; }

  // 反向（結構同 pixart_grad.backward；重運算在 GPU：linear 反向、注意力反向、LayerNorm 反向、GELU／SiLU 反向；
  // 調變的逐欄加總、殘差與小向量的累加在 CPU（Float64））。dEps：N×pd；G：與 W 同結構，累加。
  async function backward(T, W, C, dEps, G) {
    const N = C.N, D = C.D, pd = C.pd, Lt = C.Lt, L = C.L, F = 4 * D, acc = GR.acc;
    let r = await T.linBwd(dEps, N, pd, C.mO, D, W.proj_out_W);
    acc(G.proj_out_W, r.dW); acc(G.proj_out_b, r.db);
    const dmO = r.dX, dhn = new Float64Array(N * D), dsc = new Float64Array(D), dsh = new Float64Array(D);
    for (let i = 0; i < N; i++) for (let d = 0; d < D; d++) { const g = dmO[i * D + d]; dhn[i * D + d] = g * (1 + C.scaleO[d]); dsc[d] += g * C.hn[i * D + d]; dsh[d] += g; }
    let dh = await T.lnBwd(dhn, C.hL, N);
    for (let d = 0; d < D; d++) { G.norm_out_sst[d] += dsh[d]; G.norm_out_sst[D + d] += dsc[d]; }
    const de = new Float64Array(D); for (let d = 0; d < D; d++) de[d] = dsc[d] + dsh[d];
    const dsix = new Float64Array(6 * D), dtext = new Float64Array(Lt * D);
    for (let l = L - 1; l >= 0; l--) {
      const B = W.blocks[l], b = C.blocks[l], Gb = G.blocks[l], sh = (k) => b.mod.subarray(k * D, (k + 1) * D), dmod = new Float64Array(6 * D);
      const dhpp = Float64Array.from(dh), df = new Float64Array(N * D);
      for (let d = 0; d < D; d++) { const gate = sh(5)[d]; let s = 0; for (let i = 0; i < N; i++) { s += dh[i * D + d] * b.f[i * D + d]; df[i * D + d] = dh[i * D + d] * gate; } dmod[5 * D + d] += s; }
      r = await T.linBwd(df, N, D, b.g, F, B.ff2_W); acc(Gb.ff2_W, r.dW); acc(Gb.ff2_b, r.db);
      const du = await T.geluBwd(r.dX, b.u);
      r = await T.linBwd(du, N, F, b.m3, D, B.ff1_W); acc(Gb.ff1_W, r.dW); acc(Gb.ff1_b, r.db);
      const dm3 = r.dX, dn3 = new Float64Array(N * D);
      for (let d = 0; d < D; d++) { const scale = sh(4)[d]; let ds = 0, dsf = 0; for (let i = 0; i < N; i++) { const g = dm3[i * D + d]; dn3[i * D + d] = g * (1 + scale); ds += g * b.n3[i * D + d]; dsf += g; } dmod[4 * D + d] += ds; dmod[3 * D + d] += dsf; }
      const dlnFfn = await T.lnBwd(dn3, b.hpp, N);
      for (let i = 0; i < N * D; i++) dhpp[i] += dlnFfn[i];
      const dhp = Float64Array.from(dhpp);
      r = await T.linBwd(dhpp, N, D, b.A2, D, B.a2_o_W); acc(Gb.a2_o_W, r.dW); acc(Gb.a2_o_b, r.db);
      const at2 = await T.attnBwd(r.dX, b.q2, N, b.k2, b.v2, Lt);
      r = await T.linBwd(at2.dq, N, D, b.hp, D, B.a2_q_W); acc(Gb.a2_q_W, r.dW); acc(Gb.a2_q_b, r.db);
      for (let i = 0; i < N * D; i++) dhp[i] += r.dX[i];
      r = await T.linBwd(at2.dk, Lt, D, C.text, D, B.a2_k_W); acc(Gb.a2_k_W, r.dW); acc(Gb.a2_k_b, r.db); for (let i = 0; i < Lt * D; i++) dtext[i] += r.dX[i];
      r = await T.linBwd(at2.dv, Lt, D, C.text, D, B.a2_v_W); acc(Gb.a2_v_W, r.dW); acc(Gb.a2_v_b, r.db); for (let i = 0; i < Lt * D; i++) dtext[i] += r.dX[i];
      const dhIn = Float64Array.from(dhp), da1 = new Float64Array(N * D);
      for (let d = 0; d < D; d++) { const gate = sh(2)[d]; let s = 0; for (let i = 0; i < N; i++) { s += dhp[i * D + d] * b.a1[i * D + d]; da1[i * D + d] = dhp[i * D + d] * gate; } dmod[2 * D + d] += s; }
      r = await T.linBwd(da1, N, D, b.A1, D, B.a1_o_W); acc(Gb.a1_o_W, r.dW); acc(Gb.a1_o_b, r.db);
      const at1 = await T.attnBwd(r.dX, b.q1, N, b.k1, b.v1, N), dm1 = new Float64Array(N * D);
      r = await T.linBwd(at1.dq, N, D, b.m1, D, B.a1_q_W); acc(Gb.a1_q_W, r.dW); acc(Gb.a1_q_b, r.db); for (let i = 0; i < N * D; i++) dm1[i] += r.dX[i];
      r = await T.linBwd(at1.dk, N, D, b.m1, D, B.a1_k_W); acc(Gb.a1_k_W, r.dW); acc(Gb.a1_k_b, r.db); for (let i = 0; i < N * D; i++) dm1[i] += r.dX[i];
      r = await T.linBwd(at1.dv, N, D, b.m1, D, B.a1_v_W); acc(Gb.a1_v_W, r.dW); acc(Gb.a1_v_b, r.db); for (let i = 0; i < N * D; i++) dm1[i] += r.dX[i];
      const dn1 = new Float64Array(N * D);
      for (let d = 0; d < D; d++) { const scale = sh(1)[d]; let ds = 0, dsf = 0; for (let i = 0; i < N; i++) { const g = dm1[i * D + d]; dn1[i * D + d] = g * (1 + scale); ds += g * b.n1[i * D + d]; dsf += g; } dmod[1 * D + d] += ds; dmod[0 * D + d] += dsf; }
      const dlnAttn = await T.lnBwd(dn1, b.hIn, N);
      dh = new Float64Array(N * D); for (let i = 0; i < N * D; i++) dh[i] = dhIn[i] + dlnAttn[i];
      for (let i = 0; i < 6 * D; i++) { Gb.sst[i] += dmod[i]; dsix[i] += dmod[i]; }
    }
    r = await T.linBwd(dh, N, D, C.xTok, pd, W.pe_W); acc(G.pe_W, r.dW); acc(G.pe_b, r.db);
    r = await T.linBwd(dtext, Lt, D, C.g2, D, W.cap_lin2_W); acc(G.cap_lin2_W, r.dW); acc(G.cap_lin2_b, r.db);
    const dc1 = await T.geluBwd(r.dX, C.c1);
    r = await T.linBwd(dc1, Lt, D, C.er, D, W.cap_lin1_W); acc(G.cap_lin1_W, r.dW); acc(G.cap_lin1_b, r.db);
    if (C.useNull) { for (let d = 0; d < D; d++) G.null_emb[d] += r.dX[d]; }
    else for (let j = 0; j < Lt; j++) { const tok = C.toks[j]; for (let d = 0; d < D; d++) G.emb_table[tok * D + d] += r.dX[j * D + d]; }
    r = await T.linBwd(dsix, 1, 6 * D, C.sE, D, W.ada_W); acc(G.ada_W, r.dW); acc(G.ada_b, r.db);
    const dE = await T.siluBwd(r.dX, C.e); for (let d = 0; d < D; d++) dE[d] += de[d];
    r = await T.linBwd(dE, 1, D, C.h1, D, W.t_lin2_W); acc(G.t_lin2_W, r.dW); acc(G.t_lin2_b, r.db);
    const du1 = await T.siluBwd(r.dX, C.u1);
    r = await T.linBwd(du1, 1, D, C.eSin, 256, W.t_lin1_W); acc(G.t_lin1_W, r.dW); acc(G.t_lin1_b, r.db);
  }

  // 批次損失與梯度（累加進 G；同 diffusion_port_core.accumulate：整批元素平均的 MSE）。items：[{ xt, tgt, tok, t }]
  async function accumulate(dev, W, G, items, T0) {
    const T = T0 || makeOps(dev, W.D, W.heads, W.hd), B = items.length; let loss = 0;
    for (const it of items) {
      const f = await forwardCache(dev, W, it.xt, it.tok, it.t, T), n = f.eps.length, dEps = new Float64Array(n); let s = 0;
      for (let i = 0; i < n; i++) { const d = f.eps[i] - it.tgt[i]; s += d * d; dEps[i] = 2 * d / (n * B); }
      loss += s / n / B;
      await backward(T, W, f.cache, dEps, G);
    }
    return loss;
  }
  // 一個完整訓練步（GPU 版）：批次損失與梯度 → 梯度裁剪（CPU，全域範數）→ AdamW（GPU）→ EMA（GPU）。W、opt、ema 是 pixart_train 的結構（Float64Array，值為 f32 可表示），就地更新，
  // 所以檢查點與取樣可沿用 CPU 版的打包（GPU 狀態存檔前已在主機端）。o：{ lr, wd, clip }
  async function trainStep(dev, tr, items, o, T0) {
    const T = T0 || makeOps(dev, tr.W.D, tr.W.heads, tr.W.hd);
    GR_zero(tr.G);
    const loss = await accumulate(dev, tr.W, tr.G, items, T);
    let sq = 0; TR.leaves(tr.G).forEach((a) => { for (let i = 0; i < a.length; i++) sq += a[i] * a[i]; });
    const gn = Math.sqrt(sq), clip = o.clip == null ? 1 : o.clip;
    if (clip > 0 && gn > clip) { const sc = clip / (gn + 1e-6); TR.leaves(tr.G).forEach((a) => { for (let i = 0; i < a.length; i++) a[i] *= sc; }); }
    const b1 = 0.9, b2 = 0.999, eps = 1e-8, wd = o.wd == null ? 0.01 : o.wd;
    tr.opt.t += 1; const c1 = 1 - Math.pow(b1, tr.opt.t), c2 = 1 - Math.pow(b2, tr.opt.t);
    const P = TR.leaves(tr.W), Gs = TR.leaves(tr.G);
    for (let k = 0; k < P.length; k++) await T.adamw(P[k], tr.opt.m[k], tr.opt.v[k], Gs[k], { lr: o.lr, b1: b1, b2: b2, eps: eps, wd: wd, c1: c1, c2: c2 });
    tr.ema.optimizationStep += 1;
    const decay = TR.emaGetDecay(tr.ema, tr.ema.optimizationStep); tr.ema.curDecay = decay;
    const S = TR.leaves(tr.ema.shadow);
    for (let k = 0; k < P.length; k++) await T.ema(S[k], P[k], decay);
    return { loss: loss, gradNorm: gn };
  }
  function GR_zero(G) { TR.leaves(G).forEach((a) => a.fill(0)); }
  return { setDeps, forward, forwardCache, backward, accumulate, trainStep, makeOps, WGSL_LINEAR, WGSL_ATTN, WGSL_ADAMW, WGSL_EMA };
}));
