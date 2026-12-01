'use strict';
// PixArt 移植（移植自 diffusers v0.35.2，Apache-2.0）的 WebGPU 前向（WGSL）。第一階段：整模型「前向」在 GPU 上算，與 ops/pixart_cpu.js 的 CPU 移植版同權重同輸入對拍。
// 尚未做：GPU 反向、AdamW、EMA（因此產品路徑還不能用 GPU 訓練；只有前向可用於取樣的對拍驗證）。
// 結構與 pixart_cpu.js 的 forward 完全相同（每個運算一個 WGSL 核心，f32）；每個運算之間資料回到 CPU（先求正確，之後再合併成一次提交、權重常駐）。
// 核心：linear（擬 nn.Linear）、silu、layer_norm_noaffine（重用 nn_extra_gpu 已驗證的核心）、gelu_tanh（同上）、modulate、gate_residual、attention（自注意力與交叉注意力，Tq≠Tk，非因果）。
// 小向量（時間步正弦、文字嵌入列的取出）仍在 CPU 做，與 pixart_cpu.js 相同。
// 誤差界（f32 對 Float64 CPU 移植版）：見 examples/pixart_gpu/index.html 在真 Chrome 的實測；門檻寫在頁面與 CHANGELOG。
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory(require('./nn_ops.js'), require('./nn_extra_gpu.js'), require('./pixart_cpu.js'));
  else root.FaPixartGpu = factory(root.FaNnOps, root.FaNnExtraGpu, root.FaPixartCpu);
}(typeof self !== 'undefined' ? self : this, function (nn, NXG, PX) {
  'use strict';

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

  const f32 = (a) => (a instanceof Float32Array ? a : Float32Array.from(a));
  const ub = (u) => { const b = new ArrayBuffer(16); new Uint32Array(b, 0, u.length).set(u); return b; };
  const groups = (n) => Math.ceil(n / 64);

  // dev：GPUDevice（真 WebGPU）。回傳 { eps（Float32Array，N×pd）, kernels（用到的核心名稱）}。W、xTok、toks、t 同 pixart_cpu.forward。
  async function forward(dev, W, xTok, toks, t) {
    const D = W.D, N = W.N, pd = W.pd, H = W.heads, hd = W.hd, L = W.L;
    const run = async (code, bufs, u, n) => (await nn.runWgsl(dev, code, bufs, ub(u), groups(n)))[0];
    const I = (a) => ({ data: f32(a), out: false }), O = (n) => ({ data: new Float32Array(n), out: true });
    const lin = (X, R, Din, Wt, b, Dout) => run(WGSL_LINEAR, [I(X), I(Wt), I(b || new Float32Array(Dout)), O(R * Dout)], [R, Din, Dout, 0], R * Dout);
    const silu = (X) => run(WGSL_SILU, [I(X), O(X.length)], [X.length, 0, 0, 0], X.length);
    const gelu = async (X) => (await nn.runWgsl(dev, NXG.WGSL_GELU_TANH, [I(X), O(X.length)], ub([X.length]), groups(X.length)))[0];
    const ln = async (X, T) => { const b = new ArrayBuffer(16); new Uint32Array(b, 0, 2).set([T, D]); new Float32Array(b, 8, 1).set([1e-6]); return (await nn.runWgsl(dev, NXG.WGSL_LN_NOAFFINE, [I(X), O(T * D)], b, groups(T)))[0]; };
    const modul = (X, sc, sh) => run(WGSL_MODULATE, [I(X), I(sc), I(sh), O(X.length)], [X.length, D, 0, 0], X.length);
    const gres = (Hh, g, A) => run(WGSL_GATE_RES, [I(Hh), I(g), I(A), O(Hh.length)], [Hh.length, D, 0, 0], Hh.length);
    const add = (X, Z) => run(WGSL_ADD, [I(X), I(Z), O(X.length)], [X.length, 0, 0, 0], X.length);
    const attn = (Q, Tq, K, V, Tk) => run(WGSL_ATTN, [I(Q), I(K), I(V), O(Tq * D)], [Tq, Tk, H, hd], Tq * D);
    const useNull = toks.length === 0, Lt = useNull ? 1 : toks.length;
    if (useNull && !W.null_emb) throw new Error('空 caption 需要 W.null_emb（文字 null 嵌入）');
    // 1. patch 嵌入＋固定位置
    const pe = await lin(xTok, N, pd, W.pe_W, W.pe_b, D);
    let h = await add(pe, W.pos);
    // 2. 時間步
    const eSin = PX.timestepSin256(t);
    const e = await lin(await silu(await lin(eSin, 1, 256, W.t_lin1_W, W.t_lin1_b, D)), 1, D, W.t_lin2_W, W.t_lin2_b, D);
    const six = await lin(await silu(e), 1, D, W.ada_W, W.ada_b, 6 * D);
    // 3. 文字
    const er = new Float32Array(Lt * D);
    if (useNull) er.set(f32(W.null_emb)); else for (let j = 0; j < Lt; j++) for (let d = 0; d < D; d++) er[j * D + d] = W.emb_table[toks[j] * D + d];
    const text = await lin(await gelu(await lin(er, Lt, D, W.cap_lin1_W, W.cap_lin1_b, D)), Lt, D, W.cap_lin2_W, W.cap_lin2_b, D);
    // 4. 區塊
    for (let l = 0; l < L; l++) {
      const B = W.blocks[l];
      const mod = new Float32Array(6 * D); for (let i = 0; i < 6 * D; i++) mod[i] = B.sst[i] + six[i];
      const sh = (k) => mod.subarray(k * D, (k + 1) * D);
      const n1 = await ln(h, N), m1 = await modul(n1, sh(1), sh(0));
      const q1 = await lin(m1, N, D, B.a1_q_W, B.a1_q_b, D), k1 = await lin(m1, N, D, B.a1_k_W, B.a1_k_b, D), v1 = await lin(m1, N, D, B.a1_v_W, B.a1_v_b, D);
      const a1 = await lin(await attn(q1, N, k1, v1, N), N, D, B.a1_o_W, B.a1_o_b, D);
      const hp = await gres(h, sh(2), a1);
      const q2 = await lin(hp, N, D, B.a2_q_W, B.a2_q_b, D), k2 = await lin(text, Lt, D, B.a2_k_W, B.a2_k_b, D), v2 = await lin(text, Lt, D, B.a2_v_W, B.a2_v_b, D);
      const a2 = await lin(await attn(q2, N, k2, v2, Lt), N, D, B.a2_o_W, B.a2_o_b, D);
      const hpp = await add(hp, a2);
      const n3 = await ln(hpp, N), m3 = await modul(n3, sh(4), sh(3));
      const f = await lin(await gelu(await lin(m3, N, D, B.ff1_W, B.ff1_b, 4 * D)), N, 4 * D, B.ff2_W, B.ff2_b, D);
      h = await gres(hpp, sh(5), f);
    }
    // 5. 輸出
    const shiftO = new Float32Array(D), scaleO = new Float32Array(D);
    for (let d = 0; d < D; d++) { shiftO[d] = W.norm_out_sst[d] + e[d]; scaleO[d] = W.norm_out_sst[D + d] + e[d]; }
    const mO = await modul(await ln(h, N), scaleO, shiftO);
    const eps = await lin(mO, N, D, W.proj_out_W, W.proj_out_b, pd);
    return { eps: eps };
  }
  return { forward, WGSL_LINEAR, WGSL_ATTN };
}));
