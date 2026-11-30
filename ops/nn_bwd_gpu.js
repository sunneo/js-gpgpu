'use strict';
// 反向核心與正弦時間步嵌入的 WebGPU（WGSL）版本。介面與 ops/nn_bwd.js、ops/nn_extra.js 的 CPU 參考版相同（多一個 opts）。
// 沒有 WebGPU 時 tryLayers 退回 CPU 參考版並寫明原因，不會假裝是 GPU。
// 每個核心的正確性：tools/nn_bwd_fixture.json（PyTorch autograd）與 tools/nn_extra_fixture.json，在 Chrome 實機頁面逐元素比對
// （examples/nn_bwd_gpu/index.html），node 測試（ops/nn_bwd_gpu_test.js）只做 CPU 退路與 WGSL 綁定靜態檢查。
// 注意：每個著色器只宣告它真的會用到的綁定。auto layout 會丟掉沒被用到的綁定，派發時綁定表對不上會整個提交被拒、輸出全 0。
// 限制：所有派發都是一維（gid.x），元素數需小於 65535×64（本檔的形狀都遠小於此）。
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory(require('./nn_ops.js'), require('./nn_bwd.js'), require('./nn_extra.js'));
  else root.FaNnBwdGpu = factory(root.FaNnOps, root.FaNnBwd, root.FaNnExtra);
}(typeof self !== 'undefined' ? self : this, function (nn, B, NX) {
  'use strict';

  // ---- 線性層反向：dx = dy·W、dW = dyᵀ·x、db = Σ_r dy（W 為 Dout×Din，y = x·Wᵀ + b）。每個輸出一個著色器。 ----
  const WGSL_LIN_DX = `
struct P { R: u32, Din: u32, Dout: u32, pad: u32 }
@group(0) @binding(0) var<storage, read> dy: array<f32>;
@group(0) @binding(1) var<storage, read> W: array<f32>;
@group(0) @binding(2) var<storage, read_write> dx: array<f32>;
@group(0) @binding(3) var<uniform> p: P;
// @kernel linear_bwd_dx
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= p.R * p.Din) { return; }
  let r = idx / p.Din;
  let i = idx % p.Din;
  var acc: f32 = 0.0;
  for (var o: u32 = 0u; o < p.Dout; o = o + 1u) { acc = acc + dy[r * p.Dout + o] * W[o * p.Din + i]; }
  dx[idx] = acc;
}
`;

  const WGSL_LIN_DW = `
struct P { R: u32, Din: u32, Dout: u32, pad: u32 }
@group(0) @binding(0) var<storage, read> dy: array<f32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> dW: array<f32>;
@group(0) @binding(3) var<uniform> p: P;
// @kernel linear_bwd_dW
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= p.Dout * p.Din) { return; }
  let o = idx / p.Din;
  let i = idx % p.Din;
  var acc: f32 = 0.0;
  for (var r: u32 = 0u; r < p.R; r = r + 1u) { acc = acc + dy[r * p.Dout + o] * x[r * p.Din + i]; }
  dW[idx] = acc;
}
`;

  const WGSL_LIN_DB = `
struct P { R: u32, Din: u32, Dout: u32, pad: u32 }
@group(0) @binding(0) var<storage, read> dy: array<f32>;
@group(0) @binding(1) var<storage, read_write> db: array<f32>;
@group(0) @binding(2) var<uniform> p: P;
// @kernel linear_bwd_db
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let o = gid.x;
  if (o >= p.Dout) { return; }
  var acc: f32 = 0.0;
  for (var r: u32 = 0u; r < p.R; r = r + 1u) { acc = acc + dy[r * p.Dout + o]; }
  db[o] = acc;
}
`;

  // ---- SiLU 反向：dx = dy·σ(x)·(1 + x·(1 − σ(x)))，逐元素 ----
  const WGSL_SILU_BWD = `
struct P { n: u32, pad0: u32, pad1: u32, pad2: u32 }
@group(0) @binding(0) var<storage, read> dy: array<f32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> dx: array<f32>;
@group(0) @binding(3) var<uniform> p: P;
// @kernel silu_bwd
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= p.n) { return; }
  let v = x[i];
  let s = 1.0 / (1.0 + exp(-v));
  dx[i] = dy[i] * s * (1.0 + v * (1.0 - s));
}
`;

  // ---- GELU（tanh 近似）反向，逐元素 ----
  const WGSL_GELU_BWD = `
struct P { n: u32, pad0: u32, pad1: u32, pad2: u32 }
@group(0) @binding(0) var<storage, read> dy: array<f32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> dx: array<f32>;
@group(0) @binding(3) var<uniform> p: P;
// @kernel gelu_tanh_bwd
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= p.n) { return; }
  let v = x[i];
  let c = 0.7978845608028654;
  let t = tanh(c * (v + 0.044715 * v * v * v));
  let dt = c * (1.0 + 3.0 * 0.044715 * v * v);
  dx[i] = dy[i] * (0.5 * (1.0 + t) + 0.5 * v * (1.0 - t * t) * dt);
}
`;

  // ---- 無仿射 LayerNorm 反向：每列一個工作項。dx = inv·(dy − mean(dy) − y·mean(dy·y))，y＝(x−μ)·inv ----
  const WGSL_LN_BWD = `
struct P { T: u32, D: u32, eps: f32, pad: u32 }
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> dy: array<f32>;
@group(0) @binding(2) var<storage, read_write> dx: array<f32>;
@group(0) @binding(3) var<uniform> p: P;
// @kernel layer_norm_noaffine_bwd
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let t = gid.x;
  if (t >= p.T) { return; }
  let base = t * p.D;
  let fd = f32(p.D);
  var mean: f32 = 0.0;
  for (var i: u32 = 0u; i < p.D; i = i + 1u) { mean = mean + x[base + i]; }
  mean = mean / fd;
  var v: f32 = 0.0;
  for (var i: u32 = 0u; i < p.D; i = i + 1u) { let d = x[base + i] - mean; v = v + d * d; }
  v = v / fd;
  let inv = 1.0 / sqrt(v + p.eps);
  var mdy: f32 = 0.0;
  var mdyy: f32 = 0.0;
  for (var i: u32 = 0u; i < p.D; i = i + 1u) {
    let y = (x[base + i] - mean) * inv;
    mdy = mdy + dy[base + i];
    mdyy = mdyy + dy[base + i] * y;
  }
  mdy = mdy / fd;
  mdyy = mdyy / fd;
  for (var i: u32 = 0u; i < p.D; i = i + 1u) {
    let y = (x[base + i] - mean) * inv;
    dx[base + i] = inv * (dy[base + i] - mdy - y * mdyy);
  }
}
`;

  // ---- 調變反向（y = xh·(1+s) + sh）：dxh 逐元素；ds、dsh 每個 (批次, 通道) 一個工作項，對 token 加總 ----
  const WGSL_MOD_DXH = `
struct P { n: u32, N: u32, D: u32, pad: u32 }
@group(0) @binding(0) var<storage, read> dy: array<f32>;
@group(0) @binding(1) var<storage, read> s: array<f32>;
@group(0) @binding(2) var<storage, read_write> dxh: array<f32>;
@group(0) @binding(3) var<uniform> p: P;
// @kernel modulate_bwd_dxh
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= p.n) { return; }
  let b = i / (p.N * p.D);
  let d = i % p.D;
  dxh[i] = dy[i] * (1.0 + s[b * p.D + d]);
}
`;

  const WGSL_MOD_DS = `
struct P { B: u32, N: u32, D: u32, pad: u32 }
@group(0) @binding(0) var<storage, read> dy: array<f32>;
@group(0) @binding(1) var<storage, read> xh: array<f32>;
@group(0) @binding(2) var<storage, read_write> ds: array<f32>;
@group(0) @binding(3) var<storage, read_write> dsh: array<f32>;
@group(0) @binding(4) var<uniform> p: P;
// @kernel modulate_bwd_ds
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= p.B * p.D) { return; }
  let b = idx / p.D;
  let d = idx % p.D;
  var a: f32 = 0.0;
  var c: f32 = 0.0;
  for (var n: u32 = 0u; n < p.N; n = n + 1u) {
    let i = (b * p.N + n) * p.D + d;
    a = a + dy[i] * xh[i];
    c = c + dy[i];
  }
  ds[idx] = a;
  dsh[idx] = c;
}
`;

  // ---- 非因果多頭注意力反向（與 nn_bwd.js 的 mhaNoncausalBwd 同式）----
  // 兩個著色器：A 每個 (query i, 頭 h) 一個工作項，算 dq；B 每個 (key j, 頭 h) 一個工作項，算 dk、dv。
  // 每個工作項都自己重算該列的 softmax 統計量（mx、z、rowDot），不回讀中間結果；代價是 O(T³·hd) 的重算，T 小時可接受（實測見 README）。
  const MHA_DECLS_COMMON = `
struct P { T: u32, H: u32, hd: u32, pad: u32 }
@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> k: array<f32>;
@group(0) @binding(2) var<storage, read> v: array<f32>;
@group(0) @binding(3) var<storage, read> dout: array<f32>;
`;
  const MHA_HELPERS = `
fn score(i: u32, j: u32, off: u32, D: u32) -> f32 {
  var dot: f32 = 0.0;
  for (var d: u32 = 0u; d < p.hd; d = d + 1u) { dot = dot + q[i * D + off + d] * k[j * D + off + d]; }
  return dot / sqrt(f32(p.hd));
}
fn dpv(i: u32, j: u32, off: u32, D: u32) -> f32 {
  var dot: f32 = 0.0;
  for (var d: u32 = 0u; d < p.hd; d = d + 1u) { dot = dot + dout[i * D + off + d] * v[j * D + off + d]; }
  return dot;
}
// 列 i 的 (mx, z, rowDot)：rowDot = Σ_j P_ij·dP_ij
fn rowStats(i: u32, off: u32, D: u32) -> vec3<f32> {
  var mx: f32 = -3.4e38;
  for (var j: u32 = 0u; j < p.T; j = j + 1u) { let s = score(i, j, off, D); if (s > mx) { mx = s; } }
  var z: f32 = 0.0;
  for (var j: u32 = 0u; j < p.T; j = j + 1u) { z = z + exp(score(i, j, off, D) - mx); }
  var rd: f32 = 0.0;
  for (var j: u32 = 0u; j < p.T; j = j + 1u) {
    let pij = exp(score(i, j, off, D) - mx) / z;
    rd = rd + pij * dpv(i, j, off, D);
  }
  return vec3<f32>(mx, z, rd);
}
`;
  const WGSL_MHA_BWD_DQ = `
${MHA_DECLS_COMMON}
@group(0) @binding(4) var<storage, read_write> dq: array<f32>;
@group(0) @binding(5) var<uniform> p: P;
${MHA_HELPERS}
// @kernel mha_noncausal_bwd_dq
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= p.T * p.H) { return; }
  let i = idx / p.H;
  let h = idx % p.H;
  let D = p.H * p.hd;
  let off = h * p.hd;
  let sc = 1.0 / sqrt(f32(p.hd));
  let st = rowStats(i, off, D);
  for (var j: u32 = 0u; j < p.T; j = j + 1u) {
    let pij = exp(score(i, j, off, D) - st.x) / st.y;
    let dS = pij * (dpv(i, j, off, D) - st.z) * sc;
    for (var d: u32 = 0u; d < p.hd; d = d + 1u) { dq[i * D + off + d] = dq[i * D + off + d] + dS * k[j * D + off + d]; }
  }
}
`;
  const WGSL_MHA_BWD_DKV = `
${MHA_DECLS_COMMON}
@group(0) @binding(4) var<storage, read_write> dk: array<f32>;
@group(0) @binding(5) var<storage, read_write> dv: array<f32>;
@group(0) @binding(6) var<uniform> p: P;
${MHA_HELPERS}
// @kernel mha_noncausal_bwd_dkv
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= p.T * p.H) { return; }
  let j = idx / p.H;
  let h = idx % p.H;
  let D = p.H * p.hd;
  let off = h * p.hd;
  let sc = 1.0 / sqrt(f32(p.hd));
  for (var i: u32 = 0u; i < p.T; i = i + 1u) {
    let st = rowStats(i, off, D);
    let pij = exp(score(i, j, off, D) - st.x) / st.y;
    let dS = pij * (dpv(i, j, off, D) - st.z) * sc;
    for (var d: u32 = 0u; d < p.hd; d = d + 1u) {
      dv[j * D + off + d] = dv[j * D + off + d] + pij * dout[i * D + off + d];
      dk[j * D + off + d] = dk[j * D + off + d] + dS * q[i * D + off + d];
    }
  }
}
`;

  // ---- 正弦時間步嵌入（與 nn_extra.js 的 timestepSinRef 同式，f32 計算）----
  // uniform：n、dim、half、flip（u32）；shift、logMaxPeriod（f32）；兩個 pad
  const WGSL_TIMESTEP_SIN = `
struct P { n: u32, dim: u32, half: u32, flip: u32, shift: f32, logmp: f32, pad0: u32, pad1: u32 }
@group(0) @binding(0) var<storage, read> t: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<uniform> p: P;
// @kernel timestep_sin
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= p.n * p.dim) { return; }
  let row = idx / p.dim;
  let k = idx % p.dim;
  if (k >= 2u * p.half) { out[idx] = 0.0; return; }
  var i: u32 = k;
  var isFirst = true;
  if (k >= p.half) { i = k - p.half; isFirst = false; }
  let freq = exp(-p.logmp * f32(i) / (f32(p.half) - p.shift));
  let a = t[row] * freq;
  // 順序：flip 為 cos 在前、sin 在後；否則 sin 在前、cos 在後
  var useSin = isFirst;
  if (p.flip == 1u) { useSin = !isFirst; }
  if (useSin) { out[idx] = sin(a); } else { out[idx] = cos(a); }
}
`;

  // ---- 小工具 ----
  const f32 = (a) => Float32Array.from(a);
  function u32buf(vals) { const b = new ArrayBuffer(16); new Uint32Array(b, 0, vals.length).set(vals); return b; }
  function f32u32buf(u, f) { const b = new ArrayBuffer(16); new Uint32Array(b, 0, 2).set(u); new Float32Array(b, 8, 1).set([f]); return b; }
  const outOf = (a) => new Float32Array(a);

  function linearBwd(dy, x, W, R, Din, Dout, opts) {
    const dyf = f32(dy), xf = f32(x), Wf = f32(W);
    const uni = u32buf([R, Din, Dout, 0]);
    return nn.tryLayers('linear_bwd', opts,
      async (dev) => {
        const dx = (await nn.runWgsl(dev, WGSL_LIN_DX, [{ data: dyf, out: false }, { data: Wf, out: false }, { data: new Float32Array(R * Din), out: true }], uni, Math.ceil(R * Din / 64)))[0];
        const dW = (await nn.runWgsl(dev, WGSL_LIN_DW, [{ data: dyf, out: false }, { data: xf, out: false }, { data: new Float32Array(Dout * Din), out: true }], uni, Math.ceil(Dout * Din / 64)))[0];
        const db = (await nn.runWgsl(dev, WGSL_LIN_DB, [{ data: dyf, out: false }, { data: new Float32Array(Dout), out: true }], uni, Math.ceil(Dout / 64)))[0];
        return { dx, dW, db };
      },
      null,
      () => { const g = B.linearBwd(dyf, xf, Wf, R, Din, Dout); return { dx: outOf(g.dx), dW: outOf(g.dW), db: outOf(g.db) }; });
  }

  function siluBwd(dy, x, opts) {
    const dyf = f32(dy), xf = f32(x);
    return nn.tryLayers('silu_bwd', opts,
      async (dev) => (await nn.runWgsl(dev, WGSL_SILU_BWD, [{ data: dyf, out: false }, { data: xf, out: false }, { data: new Float32Array(xf.length), out: true }], u32buf([xf.length]), Math.ceil(xf.length / 64)))[0],
      null,
      () => outOf(B.siluBwd(dyf, xf)));
  }

  function geluTanhBwd(dy, x, opts) {
    const dyf = f32(dy), xf = f32(x);
    return nn.tryLayers('gelu_tanh_bwd', opts,
      async (dev) => (await nn.runWgsl(dev, WGSL_GELU_BWD, [{ data: dyf, out: false }, { data: xf, out: false }, { data: new Float32Array(xf.length), out: true }], u32buf([xf.length]), Math.ceil(xf.length / 64)))[0],
      null,
      () => outOf(B.geluTanhBwd(dyf, xf)));
  }

  function layerNormNoAffineBwd(dy, x, T, D, eps, opts) {
    const e = eps === undefined ? 1e-5 : eps;
    const dyf = f32(dy), xf = f32(x);
    return nn.tryLayers('layer_norm_noaffine_bwd', opts,
      async (dev) => (await nn.runWgsl(dev, WGSL_LN_BWD, [{ data: xf, out: false }, { data: dyf, out: false }, { data: new Float32Array(T * D), out: true }], f32u32buf([T, D], e), Math.ceil(T / 64)))[0],
      null,
      () => outOf(B.layerNormNoAffineBwd(dyf, xf, T, D, e)));
  }

  function mhaNoncausalBwd(dout, q, k, v, T, H, hd, opts) {
    const dof = f32(dout), qf = f32(q), kf = f32(k), vf = f32(v);
    const uni = u32buf([T, H, hd, 0]);
    const n = T * H * hd;
    return nn.tryLayers('mha_noncausal_bwd', opts,
      async (dev) => {
        const dq = (await nn.runWgsl(dev, WGSL_MHA_BWD_DQ, [{ data: qf, out: false }, { data: kf, out: false }, { data: vf, out: false }, { data: dof, out: false }, { data: new Float32Array(n), out: true }], uni, Math.ceil(T * H / 64)))[0];
        const dkdv = await nn.runWgsl(dev, WGSL_MHA_BWD_DKV, [{ data: qf, out: false }, { data: kf, out: false }, { data: vf, out: false }, { data: dof, out: false }, { data: new Float32Array(n), out: true }, { data: new Float32Array(n), out: true }], uni, Math.ceil(T * H / 64));
        return { dq, dk: dkdv[0], dv: dkdv[1] };
      },
      null,
      () => { const g = B.mhaNoncausalBwd(dof, qf, kf, vf, T, H, hd); return { dq: outOf(g.dq), dk: outOf(g.dk), dv: outOf(g.dv) }; });
  }

  function modulateBwd(dy, xh, s, B_, N, D, opts) {
    const dyf = f32(dy), xhf = f32(xh), sf = f32(s);
    const total = B_ * N * D;
    return nn.tryLayers('modulate_bwd', opts,
      async (dev) => {
        const dxh = (await nn.runWgsl(dev, WGSL_MOD_DXH, [{ data: dyf, out: false }, { data: sf, out: false }, { data: new Float32Array(total), out: true }], u32buf([total, N, D, 0]), Math.ceil(total / 64)))[0];
        const dsds = await nn.runWgsl(dev, WGSL_MOD_DS, [{ data: dyf, out: false }, { data: xhf, out: false }, { data: new Float32Array(B_ * D), out: true }, { data: new Float32Array(B_ * D), out: true }], u32buf([B_, N, D, 0]), Math.ceil(B_ * D / 64));
        return { dxh, ds: dsds[0], dsh: dsds[1] };
      },
      null,
      () => { const g = B.modulateBwd(dyf, xhf, sf, null, B_, N, D); return { dxh: outOf(g.dxh), ds: outOf(g.ds), dsh: outOf(g.dsh) }; });
  }

  // timestepSin：t 為長度 N 的時間步（數字陣列），回傳 N×dim 的 Float32Array
  function timestepSin(t, dim, flipSinToCos, downscaleFreqShift, maxPeriod, opts) {
    const tf = f32(t);
    const half = Math.floor(dim / 2);
    const shift = downscaleFreqShift === undefined ? 1 : downscaleFreqShift;
    const mp = maxPeriod === undefined ? 10000 : maxPeriod;
    const N = tf.length;
    const ub = new ArrayBuffer(32);
    const uu = new Uint32Array(ub, 0, 4); uu.set([N, dim, half, flipSinToCos ? 1 : 0]);
    const uf = new Float32Array(ub, 16, 2); uf.set([shift, Math.log(mp)]);
    return nn.tryLayers('timestep_sin', opts,
      async (dev) => (await nn.runWgsl(dev, WGSL_TIMESTEP_SIN, [{ data: tf, out: false }, { data: new Float32Array(N * dim), out: true }], ub, Math.ceil(N * dim / 64)))[0],
      null,
      () => NX.timestepSinRef(tf, dim, flipSinToCos, shift, mp));
  }

  return {
    linearBwd, siluBwd, geluTanhBwd, layerNormNoAffineBwd, mhaNoncausalBwd, modulateBwd, timestepSin,
    WGSL_LIN_DX, WGSL_LIN_DW, WGSL_LIN_DB, WGSL_SILU_BWD, WGSL_GELU_BWD, WGSL_LN_BWD, WGSL_MOD_DXH, WGSL_MOD_DS,
    WGSL_MHA_BWD_DQ, WGSL_MHA_BWD_DKV, WGSL_TIMESTEP_SIN,
  };
}));
