'use strict';
// nn_extra 的 WebGPU 核心（WGSL）。介面與 ops/nn_extra.js 的 CPU 參考版相同，多一個 opts（與 nn_ops 的其他運算一致）。
// 沒有 WebGPU 時 tryLayers 會退回 CPU 參考版（並寫明原因），不會假裝是 GPU。
// 每個核心都要與 nn_extra.js 逐元素比對（見 examples/nn_extra_gpu/index.html 的頁面測試，在 Chrome 實機執行）。
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory(require('./nn_ops.js'), require('./nn_extra.js'));
  else root.FaNnExtraGpu = factory(root.FaNnOps, root.FaNnExtra);
}(typeof self !== 'undefined' ? self : this, function (nn, NX) {
  'use strict';

  // 無仿射 LayerNorm：每列一個工作項，列內兩趟（平均、變異數）。uniform：T、D、eps。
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

  // GELU（tanh 近似）：逐元素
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

  // 偏置加法：y[r, c] = x[r, c] + b[c]（r＜R、c＜C）
  const WGSL_ADD_BIAS = `
struct P { n: u32, C: u32, pad1: u32, pad2: u32 }
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<uniform> p: P;
// @kernel add_bias
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= p.n) { return; }
  y[i] = x[i] + b[i % p.C];
}
`;

  // 非因果多頭注意力：每個 (token i, 頭 h) 一個工作項；q/k/v/out 為 T×(H·hd)。uniform：T、H、hd。
  const WGSL_MHA_NONCAUSAL = `
struct P { T: u32, H: u32, hd: u32, pad: u32 }
@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> k: array<f32>;
@group(0) @binding(2) var<storage, read> v: array<f32>;
@group(0) @binding(3) var<storage, read_write> o: array<f32>;
@group(0) @binding(4) var<uniform> p: P;
// @kernel mha_noncausal
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= p.T * p.H) { return; }
  let i = idx / p.H;
  let h = idx % p.H;
  let D = p.H * p.hd;
  let off = h * p.hd;
  let sc = 1.0 / sqrt(f32(p.hd));
  var mx: f32 = -3.4e38;
  for (var j: u32 = 0u; j < p.T; j = j + 1u) {
    var dot: f32 = 0.0;
    for (var d: u32 = 0u; d < p.hd; d = d + 1u) { dot = dot + q[i * D + off + d] * k[j * D + off + d]; }
    let s = dot * sc;
    if (s > mx) { mx = s; }
  }
  var z: f32 = 0.0;
  for (var j: u32 = 0u; j < p.T; j = j + 1u) {
    var dot: f32 = 0.0;
    for (var d: u32 = 0u; d < p.hd; d = d + 1u) { dot = dot + q[i * D + off + d] * k[j * D + off + d]; }
    z = z + exp(dot * sc - mx);
  }
  for (var d: u32 = 0u; d < p.hd; d = d + 1u) {
    var acc: f32 = 0.0;
    for (var j: u32 = 0u; j < p.T; j = j + 1u) {
      var dot: f32 = 0.0;
      for (var e: u32 = 0u; e < p.hd; e = e + 1u) { dot = dot + q[i * D + off + e] * k[j * D + off + e]; }
      acc = acc + (exp(dot * sc - mx) / z) * v[j * D + off + d];
    }
    o[i * D + off + d] = acc;
  }
}
`;

  function u32buf(vals) { const b = new ArrayBuffer(16); new Uint32Array(b, 0, vals.length).set(vals); return b; }
  function f32u32buf(u, f) { const b = new ArrayBuffer(16); new Uint32Array(b, 0, 2).set(u); new Float32Array(b, 8, 1).set([f]); return b; }

  // 共用：tryLayers（有 WebGPU 用 gpuFn，否則 refFn，並寫明原因）
  function layerNormNoAffine(x, T, D, eps, opts) {
    const e = eps === undefined ? 1e-5 : eps;
    const xf = Float32Array.from(x);
    return nn.tryLayers('layer_norm_noaffine', opts,
      async (dev) => {
        const outs = await nn.runWgsl(dev, WGSL_LN_NOAFFINE,
          [{ data: xf, out: false }, { data: new Float32Array(T * D), out: true }],
          f32u32buf([T, D], e), Math.ceil(T / 64));
        return outs[0];
      },
      null,
      () => NX.layerNormNoAffineRef(xf, T, D, e));
  }

  function geluTanh(x, opts) {
    const xf = Float32Array.from(x);
    return nn.tryLayers('gelu_tanh', opts,
      async (dev) => {
        const outs = await nn.runWgsl(dev, WGSL_GELU_TANH,
          [{ data: xf, out: false }, { data: new Float32Array(xf.length), out: true }],
          u32buf([xf.length]), Math.ceil(xf.length / 64));
        return outs[0];
      },
      null,
      () => NX.geluTanhRef(xf));
  }

  function addBias(x, R, C, b, opts) {
    const xf = Float32Array.from(x), bf = Float32Array.from(b);
    return nn.tryLayers('add_bias', opts,
      async (dev) => {
        const outs = await nn.runWgsl(dev, WGSL_ADD_BIAS,
          [{ data: xf, out: false }, { data: new Float32Array(R * C), out: true }, { data: bf, out: false }],
          u32buf([R * C, C]), Math.ceil(R * C / 64));
        return outs[0];
      },
      null,
      () => NX.addBiasRef(xf, R, C, bf));
  }

  function mhaNoncausal(q, k, v, T, H, hd, opts) {
    const qf = Float32Array.from(q), kf = Float32Array.from(k), vf = Float32Array.from(v);
    return nn.tryLayers('mha_noncausal', opts,
      async (dev) => {
        const outs = await nn.runWgsl(dev, WGSL_MHA_NONCAUSAL,
          [{ data: qf, out: false }, { data: kf, out: false }, { data: vf, out: false }, { data: new Float32Array(T * H * hd), out: true }],
          u32buf([T, H, hd]), Math.ceil(T * H / 64));
        return outs[0];
      },
      null,
      () => NX.mhaNoncausalRef(qf, kf, vf, T, H, hd));
  }

  return { layerNormNoAffine, geluTanh, addBias, mhaNoncausal, WGSL_LN_NOAFFINE, WGSL_GELU_TANH, WGSL_ADD_BIAS, WGSL_MHA_NONCAUSAL };
}));
