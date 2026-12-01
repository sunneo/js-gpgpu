'use strict';
// PixArt 移植（移植自 diffusers v0.35.2，Apache-2.0）的 WebGPU 訓練步，第二版：整步一次提交、參數與優化器狀態常駐 GPU。
// 與 ops/pixart_gpu.js（第一版：每個運算一次派發＋回讀，已對拍，保留作參考）的差別：
//   1. 一個訓練步（批次所有樣本的前向、損失、反向、梯度全域範數、AdamW、EMA）編成同一個 compute pass、同一次 submit；步末只回讀兩個純量（損失、梯度範數）。
//   2. 參數、AdamW 的 m、v、EMA、梯度與全部中間緩衝區常駐 GPU；管線與綁定群組快取（依 批次大小×文字長度上限 建一張靜態的派發表，之後每步只重送這張表）。
//   3. 批次維度直接進核心（R＝批次×N 列一起算），文字長度不同的樣本補齊到上限並以長度遮罩（遮罩的列梯度為零）。
//   4. 注意力反向用前向存下的 logsumexp 與 D 向量（Σ dO·O），不重算 softmax 的分母。
// 主機端狀態（pixart_train 的 Float64 結構）只在 upload（開始、續訓）與 sync（存檔、取樣、回退前）時與 GPU 交換；GPU 狀態是 f32。
// 數值：f32；與 CPU 移植版（Float64）的逐步對拍見 examples/pixart_gpu_fast/index.html（真 Chrome）。
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory(require('./pixart_cpu.js'), require('./pixart_train.js'));
  else root.FaPixartGpuFast = factory(root.FaPixartCpu, root.FaPixartTrain);
}(typeof self !== 'undefined' ? self : this, function (PX, TR) {
  'use strict';

  const S_ = 4194240;   // 65535×64：超過單維 65535 群時用 y 維
  const PRE = 'struct P { a: u32, b: u32, c: u32, d: u32, e: u32, f: u32, g: u32, h: u32 }\nfn gid1(g: vec3<u32>) -> u32 { return g.x + g.y * ' + S_ + 'u; }\n';
  const BF = (n) => 'bitcast<f32>(p.' + n + ')';
  // 綁定宣告：r＝唯讀、w＝讀寫、u＝uniform（固定最後一個）
  function K(name, binds, body) {
    let s = PRE; binds.split('').forEach((c, i) => { s += '@group(0) @binding(' + i + ') var<storage, ' + (c === 'r' ? 'read' : 'read_write') + '> ' + 'b' + i + ': array<' + (c === 'u' ? 'u32' : 'f32') + '>;\n'; });
    return s + '@group(0) @binding(' + binds.length + ') var<uniform> p: P;\n// @kernel ' + name + '\n@compute @workgroup_size(64)\nfn main(@builtin(global_invocation_id) g: vec3<u32>) {\n' + body + '\n}\n';
  }
  // u32 陣列要另外宣告型別（文字詞元、長度）：用 'T' 表示唯讀 u32 陣列
  function K2(name, binds, body) {
    let s = PRE; binds.split('').forEach((c, i) => { const ty = c === 'T' ? 'u32' : 'f32', acc = (c === 'r' || c === 'T') ? 'read' : 'read_write'; s += '@group(0) @binding(' + i + ') var<storage, ' + acc + '> b' + i + ': array<' + ty + '>;\n'; });
    return s + '@group(0) @binding(' + binds.length + ') var<uniform> p: P;\n// @kernel ' + name + '\n@compute @workgroup_size(64)\nfn main(@builtin(global_invocation_id) g: vec3<u32>) {\n' + body + '\n}\n';
  }

  // 平鋪矩陣乘（16×16 輸出塊、K 每次 16、8×8 個工作項每個算 2×2；共用記憶體搬運）。C[m,n] = Σ_k A(m,k)·B(k,n)，A、B 的取值式依用途不同。
  // 參數：a=M b=N c=K d=旗標（累加）。越界的列、欄、k 以 0 補。
  function MM(name, binds, aExpr, bExpr, epi) {
    const NL = '\n';
    let s = PRE; binds.split('').forEach((c, i) => { s += '@group(0) @binding(' + i + ') var<storage, ' + (c === 'r' ? 'read' : 'read_write') + '> b' + i + ': array<f32>;' + NL; });
    s += '@group(0) @binding(' + binds.length + ') var<uniform> p: P;' + NL + 'var<workgroup> As: array<f32, 256>;' + NL + 'var<workgroup> Bs: array<f32, 256>;' + NL + '// @kernel ' + name + NL;
    s += '@compute @workgroup_size(8, 8)' + NL + 'fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>) {' + NL;
    s += '  let M = p.a; let N = p.b; let K = p.c; let row0 = wg.y * 16u; let col0 = wg.x * 16u; let tx = li.x; let ty = li.y; let t = ty * 8u + tx;' + NL;
    s += '  var a00: f32 = 0.0; var a01: f32 = 0.0; var a10: f32 = 0.0; var a11: f32 = 0.0;' + NL;
    s += '  for (var k0: u32 = 0u; k0 < K; k0 = k0 + 16u) {' + NL;
    s += '    for (var q: u32 = 0u; q < 4u; q = q + 1u) { let e = t + q * 64u; let m = e / 16u; let kk = e % 16u; let gm = row0 + m; let gk = k0 + kk; var v: f32 = 0.0; if (gm < M && gk < K) { v = ' + aExpr + '; } As[e] = v; }' + NL;
    s += '    for (var q: u32 = 0u; q < 4u; q = q + 1u) { let e = t + q * 64u; let kk = e / 16u; let n = e % 16u; let gn = col0 + n; let gk = k0 + kk; var v: f32 = 0.0; if (gn < N && gk < K) { v = ' + bExpr + '; } Bs[e] = v; }' + NL;
    s += '    workgroupBarrier();' + NL;
    s += '    for (var kk: u32 = 0u; kk < 16u; kk = kk + 1u) { let x0 = As[(ty * 2u) * 16u + kk]; let x1 = As[(ty * 2u + 1u) * 16u + kk]; let y0 = Bs[kk * 16u + tx * 2u]; let y1 = Bs[kk * 16u + tx * 2u + 1u];' + NL;
    s += '      a00 = a00 + x0 * y0; a01 = a01 + x0 * y1; a10 = a10 + x1 * y0; a11 = a11 + x1 * y1; }' + NL + '    workgroupBarrier();' + NL + '  }' + NL;
    s += '  let r0 = row0 + ty * 2u; let c0 = col0 + tx * 2u;' + NL;
    [['r0', 'c0', 'a00'], ['r0', 'c0 + 1u', 'a01'], ['r0 + 1u', 'c0', 'a10'], ['r0 + 1u', 'c0 + 1u', 'a11']].forEach((t) => { s += '  { let m = ' + t[0] + '; let n = ' + t[1] + '; if (m < M && n < N) { let acc = ' + t[2] + '; let o = m * N + n; ' + epi + ' } }' + NL; });
    return s + '}' + NL;
  }
  const KER = {
    // y[r,o] = Σ_i x[r,i]·w[o,i] + b[o]       a=R b=Din c=Dout
    lin: K2('px_lin', 'rrrw', `let id = gid1(g); if (id >= p.a * p.c) { return; } let r = id / p.c; let o = id % p.c;
  var acc: f32 = b2[o]; for (var i: u32 = 0u; i < p.b; i = i + 1u) { acc = acc + b0[r * p.b + i] * b1[o * p.b + i]; } b3[id] = acc;`),
    // dX[r,i] (+)= Σ_o dy[r,o]·w[o,i]         a=R b=Din c=Dout d=acc
    lindx: K2('px_lindx', 'rrw', `let id = gid1(g); if (id >= p.a * p.b) { return; } let r = id / p.b; let i = id % p.b;
  var acc: f32 = 0.0; for (var o: u32 = 0u; o < p.c; o = o + 1u) { acc = acc + b0[r * p.c + o] * b1[o * p.b + i]; }
  if (p.d == 1u) { b2[id] = b2[id] + acc; } else { b2[id] = acc; }`),
    // dW[o,i] += Σ_r dy[r,o]·x[r,i]
    lindw: K2('px_lindw', 'rrw', `let id = gid1(g); if (id >= p.c * p.b) { return; } let o = id / p.b; let i = id % p.b;
  var acc: f32 = 0.0; for (var r: u32 = 0u; r < p.a; r = r + 1u) { acc = acc + b0[r * p.c + o] * b1[r * p.b + i]; } b2[id] = b2[id] + acc;`),
    // out[off+c] += Σ_r x[r,c]                a=R b=C c=off
    colsum: K2('px_colsum', 'rw', `let c = g.x; if (c >= p.b) { return; } var acc: f32 = 0.0; for (var r: u32 = 0u; r < p.a; r = r + 1u) { acc = acc + b0[r * p.b + c]; } b1[p.c + c] = b1[p.c + c] + acc;`),
    // LayerNorm（無仿射）                      a=T b=D c=eps(bits)
    ln: K2('px_ln', 'rw', `let t = g.x; if (t >= p.a) { return; } let base = t * p.b; var mean: f32 = 0.0;
  for (var i: u32 = 0u; i < p.b; i = i + 1u) { mean = mean + b0[base + i]; } mean = mean / f32(p.b);
  var v: f32 = 0.0; for (var i: u32 = 0u; i < p.b; i = i + 1u) { let d = b0[base + i] - mean; v = v + d * d; } v = v / f32(p.b);
  let inv = 1.0 / sqrt(v + ${BF('c')}); for (var i: u32 = 0u; i < p.b; i = i + 1u) { b1[base + i] = (b0[base + i] - mean) * inv; }`),
    // LayerNorm 反向（d=1 累加）                a=T b=D c=eps
    lnbwd: K2('px_lnbwd', 'rrw', `let t = g.x; if (t >= p.a) { return; } let base = t * p.b; var mean: f32 = 0.0;
  for (var i: u32 = 0u; i < p.b; i = i + 1u) { mean = mean + b1[base + i]; } mean = mean / f32(p.b);
  var v: f32 = 0.0; for (var i: u32 = 0u; i < p.b; i = i + 1u) { let d = b1[base + i] - mean; v = v + d * d; } v = v / f32(p.b);
  let inv = 1.0 / sqrt(v + ${BF('c')}); var mdy: f32 = 0.0; var mdyy: f32 = 0.0;
  for (var i: u32 = 0u; i < p.b; i = i + 1u) { let y = (b1[base + i] - mean) * inv; mdy = mdy + b0[base + i]; mdyy = mdyy + b0[base + i] * y; }
  mdy = mdy / f32(p.b); mdyy = mdyy / f32(p.b);
  for (var i: u32 = 0u; i < p.b; i = i + 1u) { let y = (b1[base + i] - mean) * inv; let dx = inv * (b0[base + i] - mdy - y * mdyy); if (p.d == 1u) { b2[base + i] = b2[base + i] + dx; } else { b2[base + i] = dx; } }`),
    // 調變 y = x·(1+scale)+shift；mod 為每樣本一列（stride）   a=n b=D c=N d=stride e=kscale f=kshift
    modul: K2('px_modul', 'rrw', `let i = gid1(g); if (i >= p.a) { return; } let d = i % p.b; let s = (i / p.b) / p.c; let m = s * p.d;
  b2[i] = b0[i] * (1.0 + b1[m + p.e * p.b + d]) + b1[m + p.f * p.b + d];`),
    // 閘殘差 y = h + gate·a                        a=n b=D c=N d=stride e=kgate
    gres: K2('px_gres', 'rrrw', `let i = gid1(g); if (i >= p.a) { return; } let d = i % p.b; let s = (i / p.b) / p.c; b3[i] = b0[i] + b1[s * p.d + p.e * p.b + d] * b2[i];`),
    add: K2('px_add', 'rrw', `let i = gid1(g); if (i >= p.a) { return; } b2[i] = b0[i] + b1[i];`),
    acc: K2('px_acc', 'rw', `let i = gid1(g); if (i >= p.a) { return; } b1[i] = b1[i] + b0[i];`),
    zero: K2('px_zero', 'w', `let i = gid1(g); if (i >= p.a) { return; } b0[i] = 0.0;`),
    copy: K2('px_copy', 'rw', `let i = gid1(g); if (i >= p.a) { return; } b1[i] = b0[i];`),
    addpos: K2('px_addpos', 'rrw', `let i = gid1(g); if (i >= p.a) { return; } let d = i % p.b; let r = (i / p.b) % p.c; b2[i] = b0[i] + b1[r * p.b + d];`),
    // mod = sst + six（每樣本）                    a=n b=len
    modadd: K2('px_modadd', 'rrw', `let i = gid1(g); if (i >= p.a) { return; } b2[i] = b0[i % p.b] + b1[i];`),
    // 輸出調變 [shift|scale] = sstO + e            a=n（B·2D） b=D
    outmod: K2('px_outmod', 'rrw', `let i = gid1(g); if (i >= p.a) { return; } let w = 2u * p.b; let s = i / w; let j = i % w; b2[i] = b0[j] + b1[s * p.b + (j % p.b)];`),
    desum: K2('px_desum', 'rw', `let i = gid1(g); if (i >= p.a) { return; } let s = i / p.b; let d = i % p.b; b1[i] = b0[s * 2u * p.b + d] + b0[s * 2u * p.b + p.b + d];`),
    silu: K2('px_silu', 'rw', `let i = gid1(g); if (i >= p.a) { return; } b1[i] = b0[i] / (1.0 + exp(-b0[i]));`),
    silubwd: K2('px_silubwd', 'rrw', `let i = gid1(g); if (i >= p.a) { return; } let s = 1.0 / (1.0 + exp(-b1[i])); b2[i] = b0[i] * s * (1.0 + b1[i] * (1.0 - s));`),
    gelu: K2('px_gelu', 'rw', `let i = gid1(g); if (i >= p.a) { return; } let x = b0[i]; b1[i] = 0.5 * x * (1.0 + tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)));`),
    gelubwd: K2('px_gelubwd', 'rrw', `let i = gid1(g); if (i >= p.a) { return; } let v = b1[i]; let c = 0.7978845608028654; let u = c * (v + 0.044715 * v * v * v); let t = tanh(u); let du = c * (1.0 + 3.0 * 0.044715 * v * v);
  b2[i] = b0[i] * (0.5 * (1.0 + t) + 0.5 * v * (1.0 - t * t) * du);`),
    // 文字列取出：tok 為 u32（0xFFFFFFFF＝補齊列→零；0xFFFFFFFE＝null 嵌入）   a=RT b=D
    gather: K2('px_gather', 'rrTw', `let i = gid1(g); if (i >= p.a * p.b) { return; } let row = i / p.b; let d = i % p.b; let t = b2[row];
  if (t == 0xFFFFFFFFu) { b3[i] = 0.0; } else if (t == 0xFFFFFFFEu) { b3[i] = b1[d]; } else { b3[i] = b0[t * p.b + d]; }`),
    // 文字嵌入梯度累加（每個欄一個工作項，逐列循序，同一詞元重複出現也沒有競爭）   a=RT b=D
    scatter: K2('px_scatter', 'rTww', `let d = g.x; if (d >= p.b) { return; } for (var row: u32 = 0u; row < p.a; row = row + 1u) { let t = b1[row];
  if (t == 0xFFFFFFFFu) { continue; } if (t == 0xFFFFFFFEu) { b3[d] = b3[d] + b0[row * p.b + d]; } else { b2[t * p.b + d] = b2[t * p.b + d] + b0[row * p.b + d]; } }`),
    // 注意力前向（q：B·Tq 列，k、v：B·Tk 列，len：每樣本有效鍵數）。 a=B b=Tq c=Tk d=H e=hd f=useLen。寫 lse（每個 (b,i,h)）
    attn: K2('px_attn', 'rrrTww', `let id = gid1(g); let D = p.d * p.e; if (id >= p.a * p.b * D) { return; }
  let c = id % D; let bi = id / D; let i = bi % p.b; let s = bi / p.b; let h = c / p.e; let off = h * p.e;
  var Lk = p.c; if (p.f == 1u) { Lk = b3[s]; } let sc = 1.0 / sqrt(f32(p.e)); let qb = (s * p.b + i) * D + off; var mx: f32 = -3.4e38;
  for (var j: u32 = 0u; j < Lk; j = j + 1u) { var dot: f32 = 0.0; for (var e: u32 = 0u; e < p.e; e = e + 1u) { dot = dot + b0[qb + e] * b1[(s * p.c + j) * D + off + e]; } mx = max(mx, dot * sc); }
  var z: f32 = 0.0; for (var j: u32 = 0u; j < Lk; j = j + 1u) { var dot: f32 = 0.0; for (var e: u32 = 0u; e < p.e; e = e + 1u) { dot = dot + b0[qb + e] * b1[(s * p.c + j) * D + off + e]; } z = z + exp(dot * sc - mx); }
  var acc: f32 = 0.0; for (var j: u32 = 0u; j < Lk; j = j + 1u) { var dot: f32 = 0.0; for (var e: u32 = 0u; e < p.e; e = e + 1u) { dot = dot + b0[qb + e] * b1[(s * p.c + j) * D + off + e]; } acc = acc + (exp(dot * sc - mx) / z) * b2[(s * p.c + j) * D + c]; }
  b4[id] = acc; if (c % p.e == 0u) { b5[(s * p.b + i) * p.d + h] = mx + log(z); }`),
    // D 向量：Dv[b,i,h] = Σ_e dO·O          a=B b=Tq c=H d=hd
    attndv: K2('px_attndv', 'rrw', `let id = gid1(g); if (id >= p.a * p.b * p.c) { return; } let h = id % p.c; let bi = id / p.c; let D = p.c * p.d; var acc: f32 = 0.0;
  for (var e: u32 = 0u; e < p.d; e = e + 1u) { acc = acc + b0[bi * D + h * p.d + e] * b1[bi * D + h * p.d + e]; } b2[id] = acc;`),
    // dq：a=B b=Tq c=Tk d=H e=hd f=useLen。綁定 dO,q,k,v,lse,Dv,len,dq
    attndq: K2('px_attndq', 'rrrrrrTw', `let id = gid1(g); let D = p.d * p.e; if (id >= p.a * p.b * D) { return; }
  let c = id % D; let bi = id / D; let i = bi % p.b; let s = bi / p.b; let h = c / p.e; let off = h * p.e; var Lk = p.c; if (p.f == 1u) { Lk = b6[s]; }
  let sc = 1.0 / sqrt(f32(p.e)); let qb = (s * p.b + i) * D + off; let lse = b4[(s * p.b + i) * p.d + h]; let dvv = b5[(s * p.b + i) * p.d + h]; var acc: f32 = 0.0;
  for (var j: u32 = 0u; j < Lk; j = j + 1u) { var dot: f32 = 0.0; var dp: f32 = 0.0; let kb = (s * p.c + j) * D + off;
    for (var e: u32 = 0u; e < p.e; e = e + 1u) { dot = dot + b1[qb + e] * b2[kb + e]; dp = dp + b0[qb + e] * b3[kb + e]; }
    acc = acc + exp(dot * sc - lse) * (dp - dvv) * sc * b2[(s * p.c + j) * D + c]; }
  b7[id] = acc;`),
    // dk：每個 (b,j,c) 一個工作項（單一階段最多 8 個儲存緩衝區，所以 dk 與 dv 分兩個核心）。綁定 dO,q,k,v,lse,Dv,len,dk
    attndk: K2('px_attndk', 'rrrrrrTw', `let id = gid1(g); let D = p.d * p.e; if (id >= p.a * p.c * D) { return; }
  let c = id % D; let bj = id / D; let j = bj % p.c; let s = bj / p.c; let h = c / p.e; let off = h * p.e; var Lk = p.c; if (p.f == 1u) { Lk = b6[s]; }
  if (j >= Lk) { b7[id] = 0.0; return; }
  let sc = 1.0 / sqrt(f32(p.e)); let kb = (s * p.c + j) * D + off; var accK: f32 = 0.0;
  for (var i: u32 = 0u; i < p.b; i = i + 1u) { let qb = (s * p.b + i) * D + off; var dot: f32 = 0.0; var dp: f32 = 0.0;
    for (var e: u32 = 0u; e < p.e; e = e + 1u) { dot = dot + b1[qb + e] * b2[kb + e]; dp = dp + b0[qb + e] * b3[kb + e]; }
    let pij = exp(dot * sc - b4[(s * p.b + i) * p.d + h]); accK = accK + pij * (dp - b5[(s * p.b + i) * p.d + h]) * sc * b1[(s * p.b + i) * D + c]; }
  b7[id] = accK;`),
    // dv：綁定 dO,q,k,lse,len,dv
    attndvv: K2('px_attndvv', 'rrrrTw', `let id = gid1(g); let D = p.d * p.e; if (id >= p.a * p.c * D) { return; }
  let c = id % D; let bj = id / D; let j = bj % p.c; let s = bj / p.c; let h = c / p.e; let off = h * p.e; var Lk = p.c; if (p.f == 1u) { Lk = b4[s]; }
  if (j >= Lk) { b5[id] = 0.0; return; }
  let sc = 1.0 / sqrt(f32(p.e)); let kb = (s * p.c + j) * D + off; var accV: f32 = 0.0;
  for (var i: u32 = 0u; i < p.b; i = i + 1u) { let qb = (s * p.b + i) * D + off; var dot: f32 = 0.0;
    for (var e: u32 = 0u; e < p.e; e = e + 1u) { dot = dot + b1[qb + e] * b2[kb + e]; }
    accV = accV + exp(dot * sc - b3[(s * p.b + i) * p.d + h]) * b0[(s * p.b + i) * D + c]; }
  b5[id] = accV;`),
    // ---- 注意力第二版：每個 (b,i,h) 一個工作項，分數只算一次（私有陣列，Tk≤64、hd≤32）；綁定與參數同第一版 ----
    attn2: K2('px_attn2', 'rrrTww', `let id = gid1(g); if (id >= p.a * p.b * p.d) { return; } let h = id % p.d; let bi = id / p.d; let i = bi % p.b; let s = bi / p.b; let D = p.d * p.e; let off = h * p.e;
  var Lk = p.c; if (p.f == 1u) { Lk = b3[s]; } let sc = 1.0 / sqrt(f32(p.e)); let qb = (s * p.b + i) * D + off; var sco: array<f32, 64>; var mx: f32 = -3.4e38;
  for (var j: u32 = 0u; j < Lk; j = j + 1u) { var dot: f32 = 0.0; let kb = (s * p.c + j) * D + off; for (var e: u32 = 0u; e < p.e; e = e + 1u) { dot = dot + b0[qb + e] * b1[kb + e]; } sco[j] = dot * sc; mx = max(mx, sco[j]); }
  var z: f32 = 0.0; for (var j: u32 = 0u; j < Lk; j = j + 1u) { sco[j] = exp(sco[j] - mx); z = z + sco[j]; }
  var acc: array<f32, 32>; for (var e: u32 = 0u; e < p.e; e = e + 1u) { acc[e] = 0.0; }
  for (var j: u32 = 0u; j < Lk; j = j + 1u) { let w = sco[j] / z; let vb = (s * p.c + j) * D + off; for (var e: u32 = 0u; e < p.e; e = e + 1u) { acc[e] = acc[e] + w * b2[vb + e]; } }
  for (var e: u32 = 0u; e < p.e; e = e + 1u) { b4[(s * p.b + i) * D + off + e] = acc[e]; } b5[(s * p.b + i) * p.d + h] = mx + log(z);`),
    attndq2: K2('px_attndq2', 'rrrrrrTw', `let id = gid1(g); if (id >= p.a * p.b * p.d) { return; } let h = id % p.d; let bi = id / p.d; let i = bi % p.b; let s = bi / p.b; let D = p.d * p.e; let off = h * p.e;
  var Lk = p.c; if (p.f == 1u) { Lk = b6[s]; } let sc = 1.0 / sqrt(f32(p.e)); let qb = (s * p.b + i) * D + off; let lse = b4[(s * p.b + i) * p.d + h]; let dvv = b5[(s * p.b + i) * p.d + h];
  var acc: array<f32, 32>; for (var e: u32 = 0u; e < p.e; e = e + 1u) { acc[e] = 0.0; }
  for (var j: u32 = 0u; j < Lk; j = j + 1u) { let kb = (s * p.c + j) * D + off; var dot: f32 = 0.0; var dp: f32 = 0.0;
    for (var e: u32 = 0u; e < p.e; e = e + 1u) { dot = dot + b1[qb + e] * b2[kb + e]; dp = dp + b0[qb + e] * b3[kb + e]; }
    let w = exp(dot * sc - lse) * (dp - dvv) * sc; for (var e: u32 = 0u; e < p.e; e = e + 1u) { acc[e] = acc[e] + w * b2[kb + e]; } }
  for (var e: u32 = 0u; e < p.e; e = e + 1u) { b7[qb + e] = acc[e]; }`),
    attndk2: K2('px_attndk2', 'rrrrrrTw', `let id = gid1(g); if (id >= p.a * p.c * p.d) { return; } let h = id % p.d; let bj = id / p.d; let j = bj % p.c; let s = bj / p.c; let D = p.d * p.e; let off = h * p.e;
  var Lk = p.c; if (p.f == 1u) { Lk = b6[s]; } let kb = (s * p.c + j) * D + off;
  var acc: array<f32, 32>; for (var e: u32 = 0u; e < p.e; e = e + 1u) { acc[e] = 0.0; }
  if (j < Lk) { let sc = 1.0 / sqrt(f32(p.e));
    for (var i: u32 = 0u; i < p.b; i = i + 1u) { let qb = (s * p.b + i) * D + off; var dot: f32 = 0.0; var dp: f32 = 0.0;
      for (var e: u32 = 0u; e < p.e; e = e + 1u) { dot = dot + b1[qb + e] * b2[kb + e]; dp = dp + b0[qb + e] * b3[kb + e]; }
      let w = exp(dot * sc - b4[(s * p.b + i) * p.d + h]) * (dp - b5[(s * p.b + i) * p.d + h]) * sc; for (var e: u32 = 0u; e < p.e; e = e + 1u) { acc[e] = acc[e] + w * b1[qb + e]; } } }
  for (var e: u32 = 0u; e < p.e; e = e + 1u) { b7[kb + e] = acc[e]; }`),
    attndvv2: K2('px_attndvv2', 'rrrrTw', `let id = gid1(g); if (id >= p.a * p.c * p.d) { return; } let h = id % p.d; let bj = id / p.d; let j = bj % p.c; let s = bj / p.c; let D = p.d * p.e; let off = h * p.e;
  var Lk = p.c; if (p.f == 1u) { Lk = b4[s]; } let kb = (s * p.c + j) * D + off;
  var acc: array<f32, 32>; for (var e: u32 = 0u; e < p.e; e = e + 1u) { acc[e] = 0.0; }
  if (j < Lk) { let sc = 1.0 / sqrt(f32(p.e));
    for (var i: u32 = 0u; i < p.b; i = i + 1u) { let qb = (s * p.b + i) * D + off; var dot: f32 = 0.0; for (var e: u32 = 0u; e < p.e; e = e + 1u) { dot = dot + b1[qb + e] * b2[kb + e]; }
      let w = exp(dot * sc - b3[(s * p.b + i) * p.d + h]); for (var e: u32 = 0u; e < p.e; e = e + 1u) { acc[e] = acc[e] + w * b0[qb + e]; } } }
  for (var e: u32 = 0u; e < p.e; e = e + 1u) { b5[kb + e] = acc[e]; }`),
    // 閘殘差反向：df＝dh·gate；dmod[b,kgate,d] += Σ_i dh·f   （每 (b,d) 一個工作項）a=B b=N c=D d=stride e=kgate f=dmodStride
    gatebwd: K2('px_gatebwd', 'rrrww', `let id = g.x; if (id >= p.a * p.c) { return; } let s = id / p.c; let d = id % p.c; let gate = b2[s * p.d + p.e * p.c + d]; var sum: f32 = 0.0;
  for (var i: u32 = 0u; i < p.b; i = i + 1u) { let k = (s * p.b + i) * p.c + d; b3[k] = b0[k] * gate; sum = sum + b0[k] * b1[k]; } b4[s * p.f + p.e * p.c + d] = b4[s * p.f + p.e * p.c + d] + sum;`),
    // 調變反向：dx＝dy·(1+scale)；dmod[kscale] += Σ dy·xh；dmod[kshift] += Σ dy      a=B b=N c=D d=stride e=kscale f=kshift g=dmodStride
    modbwd: K2('px_modbwd', 'rrrww', `let id = g.x; if (id >= p.a * p.c) { return; } let s = id / p.c; let d = id % p.c; let sc = 1.0 + b2[s * p.d + p.e * p.c + d]; var ds: f32 = 0.0; var dsf: f32 = 0.0;
  for (var i: u32 = 0u; i < p.b; i = i + 1u) { let k = (s * p.b + i) * p.c + d; let gg = b0[k]; b3[k] = gg * sc; ds = ds + gg * b1[k]; dsf = dsf + gg; }
  b4[s * p.g + p.e * p.c + d] = b4[s * p.g + p.e * p.c + d] + ds; b4[s * p.g + p.f * p.c + d] = b4[s * p.g + p.f * p.c + d] + dsf;`),
    // 平方和（單一工作群組）：out[slot] = Σ x²      a=n b=slot
    sumsq: K2('px_sumsq', 'rw', `let t = g.x; var acc: f32 = 0.0; for (var i: u32 = t; i < p.a; i = i + 64u) { acc = acc + b0[i] * b0[i]; }
  sh[t] = acc; workgroupBarrier(); if (t == 0u) { var s: f32 = 0.0; for (var k: u32 = 0u; k < 64u; k = k + 1u) { s = s + sh[k]; } b1[p.b] = s; }`),
    // 損失準備：diff＝out−tgt；dEps＝diff·scale      a=n b=scale(bits)
    lossprep: K2('px_lossprep', 'rrww', `let i = gid1(g); if (i >= p.a) { return; } let d = b0[i] - b1[i]; b2[i] = d; b3[i] = d * ${BF('b')};`),
    // 梯度範數與裁剪係數：hyper[4]＝scale、hyper[5]＝範數；a=nLeaves b=clip(bits)
    clipfin: K2('px_clipfin', 'rw', `if (g.x != 0u) { return; } var t: f32 = 0.0; for (var i: u32 = 0u; i < p.a; i = i + 1u) { t = t + b0[i]; } let gn = sqrt(t); var sc: f32 = 1.0; let clip = ${BF('b')};
  if (clip > 0.0 && gn > clip) { sc = clip / (gn + 1e-6); } b1[4] = sc; b1[5] = gn;`),
    // AdamW：hyper[0]＝lr、[1]＝c1、[2]＝c2、[4]＝梯度縮放；a=n b=b1 c=b2 d=eps e=wd（bits）。綁定 p,m,v,g,hyper
    adamw: K2('px_adamw', 'wwwrr', `let i = gid1(g); if (i >= p.a) { return; } let lr = b4[0]; let gg = b3[i] * b4[4];
  var w = b0[i] * (1.0 - lr * ${BF('e')}); let mi = ${BF('b')} * b1[i] + (1.0 - ${BF('b')}) * gg; let vi = ${BF('c')} * b2[i] + (1.0 - ${BF('c')}) * gg * gg;
  w = w - lr * (mi / b4[1]) / (sqrt(vi / b4[2]) + ${BF('d')}); b0[i] = w; b1[i] = mi; b2[i] = vi;`),
    // EMA：hyper[3]＝1−decay
    ema: K2('px_ema', 'wrr', `let i = gid1(g); if (i >= p.a) { return; } b0[i] = b0[i] - b2[3] * (b0[i] - b1[i]);`),
  };
  // 平鋪版：lin（x·wᵀ＋b）、lindx（dy·w，d＝累加）、lindw（dyᵀ·x，累加進 dW）
  KER.lin_t = MM('px_lin_t', 'rrrw', 'b0[gm * K + gk]', 'b1[gn * K + gk]', 'b3[o] = acc + b2[n];');
  KER.lindx_t = MM('px_lindx_t', 'rrw', 'b0[gm * K + gk]', 'b1[gk * N + gn]', 'if (p.d == 1u) { b2[o] = b2[o] + acc; } else { b2[o] = acc; }');
  KER.lindw_t = MM('px_lindw_t', 'rrw', 'b0[gk * M + gm]', 'b1[gk * N + gn]', 'b2[o] = b2[o] + acc;');
  // 逐欄加總（每欄一個工作群組，64 個工作項分攤列，共用記憶體歸約）：out[off+c] += Σ_r x[r,c]
  KER.colsum2 = K2('px_colsum2', 'rw', 'let c = wg.x; let t = li.x; var acc: f32 = 0.0; for (var r: u32 = t; r < p.a; r = r + 64u) { acc = acc + b0[r * p.b + c]; } sh[t] = acc; workgroupBarrier(); if (t == 0u) { var s: f32 = 0.0; for (var k: u32 = 0u; k < 64u; k = k + 1u) { s = s + sh[k]; } b1[p.c + c] = b1[p.c + c] + s; }').replace('fn main(@builtin(global_invocation_id) g: vec3<u32>)', 'fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>)').replace('@compute @workgroup_size(64)', 'var<workgroup> sh: array<f32, 64>;\n@compute @workgroup_size(64)');
  KER.sumsq = KER.sumsq.replace('@compute @workgroup_size(64)', 'var<workgroup> sh: array<f32, 64>;\n@compute @workgroup_size(64)');

  const USAGE = { MAP_READ: 1, COPY_SRC: 4, COPY_DST: 8, UNIFORM: 64, STORAGE: 128 };
  const f32 = (a) => (a instanceof Float32Array ? a : Float32Array.from(a));
  const BITS = (x) => { const b = new DataView(new ArrayBuffer(4)); b.setFloat32(0, x, true); return b.getUint32(0, true); };

  // 葉陣列名稱（與 pixart_train.leaves 的順序相同）
  function leafNames(W) {
    const top = ['pe_W', 'pe_b', 't_lin1_W', 't_lin1_b', 't_lin2_W', 't_lin2_b', 'ada_W', 'ada_b', 'cap_lin1_W', 'cap_lin1_b', 'cap_lin2_W', 'cap_lin2_b', 'emb_table', 'norm_out_sst', 'proj_out_W', 'proj_out_b'];
    const out = top.slice(); if (W.null_emb) out.push('null_emb');
    const bk = ['sst', 'a1_q_W', 'a1_q_b', 'a1_k_W', 'a1_k_b', 'a1_v_W', 'a1_v_b', 'a1_o_W', 'a1_o_b', 'a2_q_W', 'a2_q_b', 'a2_k_W', 'a2_k_b', 'a2_v_W', 'a2_v_b', 'a2_o_W', 'a2_o_b', 'ff1_W', 'ff1_b', 'ff2_W', 'ff2_b'];
    W.blocks.forEach((_, l) => bk.forEach((k) => out.push('b' + l + '.' + k)));
    return out;
  }

  // 建立步進器。tr：{ W, opt, ema, ... }（pixart_train 的結構，Float64）。回傳 { step, sync, upload, destroy, stats }
  function createStepper(dev, tr, o) {
    const W = tr.W, D = W.D, N = W.N, pd = W.pd, H = W.heads, hd = W.hd, L = W.L, F = 4 * D, V = (W.emb_table.length / D) | 0;
    const names = leafNames(W), leaves = TR.leaves(W), nL = leaves.length;
    const pipes = new Map();
    const pipe = (code) => { let p = pipes.get(code); if (!p) { p = dev.createComputePipeline({ layout: 'auto', compute: { module: dev.createShaderModule({ code: code }), entryPoint: 'main' } }); pipes.set(code, p); } return p; };
    const mk = (size, usage) => dev.createBuffer({ size: Math.max(16, Math.ceil(size / 4) * 4), usage: usage });
    const SB = USAGE.STORAGE | USAGE.COPY_SRC | USAGE.COPY_DST;
    const mkS = (n) => mk(n * 4, SB);
    const stageBuf = (arr) => { const b = mkS(arr.length); dev.queue.writeBuffer(b, 0, f32(arr)); return b; };
    // 常駐狀態
    const Pb = leaves.map((a) => stageBuf(a)), Mb = tr.opt.m.map((a) => stageBuf(a)), Vb = tr.opt.v.map((a) => stageBuf(a));
    const Eb = TR.leaves(tr.ema.shadow).map((a) => stageBuf(a)), Gb = leaves.map((a) => mkS(a.length));
    const posB = stageBuf(W.pos);
    const idx = {}; names.forEach((n, i) => { idx[n] = i; });
    const hyper = mkS(8), slots = mkS(nL), lossB = mkS(4);
    const staging = dev.createBuffer({ size: 64, usage: USAGE.MAP_READ | USAGE.COPY_DST });
    const stats = { graphs: 0, dispatches: 0, steps: 0 };
    const graphs = new Map();

    function makeGraph(B, Lm) {
      const R = B * N, RT = B * Lm, list = [], keep = [];
      const buf = (n) => mkS(n);
      const uni = (vals) => { const b = dev.createBuffer({ size: 32, usage: USAGE.UNIFORM | USAGE.COPY_DST }); const dv = new DataView(new ArrayBuffer(32)); for (let i = 0; i < 8; i++) { const v = vals[i] || 0; if (v && typeof v === 'object') dv.setFloat32(4 * i, v.f, true); else dv.setUint32(4 * i, v >>> 0, true); } dev.queue.writeBuffer(b, 0, dv.buffer); keep.push(b); return b; };
      const fl = (x) => ({ f: x });
      // 派發登記：kernel 名、綁定緩衝區、uniform、執行緒總數（或 {x,y}）
      const D1 = (name, bufs, u, threads, perThread) => {
        const p = pipe(KER[name]); const ent = bufs.map((b, i) => ({ binding: i, resource: { buffer: b } })); ent.push({ binding: bufs.length, resource: { buffer: uni(u) } });
        const bg = dev.createBindGroup({ layout: p.getBindGroupLayout(0), entries: ent });
        const groups = Math.ceil(threads / 64); list.push({ p: p, bg: bg, x: Math.min(groups, 65535), y: Math.ceil(groups / 65535), name: name });
      };
      // 單一工作群組（sumsq、clipfin）
      const D0 = (name, bufs, u) => { const p = pipe(KER[name]); const ent = bufs.map((b, i) => ({ binding: i, resource: { buffer: b } })); ent.push({ binding: bufs.length, resource: { buffer: uni(u) } }); list.push({ p: p, bg: dev.createBindGroup({ layout: p.getBindGroupLayout(0), entries: ent }), x: 1, y: 1, name: name }); };
      const D2 = (name, bufs, u, M, Nn) => { const p = pipe(KER[name]); const ent = bufs.map((b, i) => ({ binding: i, resource: { buffer: b } })); ent.push({ binding: bufs.length, resource: { buffer: uni(u) } }); list.push({ p: p, bg: dev.createBindGroup({ layout: p.getBindGroupLayout(0), entries: ent }), x: Math.ceil(Nn / 16), y: Math.ceil(M / 16), name: name }); };
      const D0g = (name, bufs, u, nGroups) => { const p = pipe(KER[name]); const ent = bufs.map((b, i) => ({ binding: i, resource: { buffer: b } })); ent.push({ binding: bufs.length, resource: { buffer: uni(u) } }); list.push({ p: p, bg: dev.createBindGroup({ layout: p.getBindGroupLayout(0), entries: ent }), x: nGroups, y: 1, name: name }); };
      const tiled = !(o && o.mm === 'naive');
      const clears = [];
      const fastAttn = o && o.attn === 'v1' ? false : (hd <= 32);   // 第二版注意力（Tk 上限 64；自注意力的 N 與文字長度上限都要 ≤ 64）
      const attF = (q, k, v, o_, lse, Tq, Tk, useLen) => { const v2 = fastAttn && Tk <= 64; D1(v2 ? 'attn2' : 'attn', [q, k, v, A.len, o_, lse], [B, Tq, Tk, H, hd, useLen], v2 ? B * Tq * H : B * Tq * D); };
      const attB = (dO, q, k, v, lse, Dv, dq, dk, dv, Tq, Tk, useLen) => { const v2 = fastAttn && Tk <= 64; const th = v2 ? [B * Tq * H, B * Tk * H] : [B * Tq * D, B * Tk * D];
        D1(v2 ? 'attndq2' : 'attndq', [dO, q, k, v, lse, Dv, A.len, dq], [B, Tq, Tk, H, hd, useLen], th[0]); D1(v2 ? 'attndk2' : 'attndk', [dO, q, k, v, lse, Dv, A.len, dk], [B, Tq, Tk, H, hd, useLen], th[1]); D1(v2 ? 'attndvv2' : 'attndvv', [dO, q, k, lse, A.len, dv], [B, Tq, Tk, H, hd, useLen], th[1]); };
      const P = (n) => Pb[idx[n]], G = (n) => Gb[idx[n]];
      // 前向／反向的小封裝
      const lin = (x, Wn, bn, y, Rr, Din, Dout) => (tiled ? D2('lin_t', [x, P(Wn), P(bn), y], [Rr, Dout, Din], Rr, Dout) : D1('lin', [x, P(Wn), P(bn), y], [Rr, Din, Dout], Rr * Dout));
      const linBwd = (dy, x, Wn, bn, Rr, Din, Dout, dx, accDx) => {
        if (dx) { if (tiled) D2('lindx_t', [dy, P(Wn), dx], [Rr, Din, Dout, accDx ? 1 : 0], Rr, Din); else D1('lindx', [dy, P(Wn), dx], [Rr, Din, Dout, accDx ? 1 : 0], Rr * Din); }
        if (tiled) D2('lindw_t', [dy, x, G(Wn)], [Dout, Din, Rr], Dout, Din); else D1('lindw', [dy, x, G(Wn)], [Rr, Din, Dout], Dout * Din);
        if (o && o.colsum === 'naive') D1('colsum', [dy, G(bn)], [Rr, Dout, 0], Dout); else D0g('colsum2', [dy, G(bn)], [Rr, Dout, 0], Dout);
      };
      const A = { // 中間緩衝區
        X: buf(R * pd), TGT: buf(R * pd), eSin: buf(B * 256), tok: dev.createBuffer({ size: Math.max(16, RT * 4), usage: SB }), len: dev.createBuffer({ size: Math.max(16, B * 4), usage: SB }),
        pe: buf(R * D), xpe: buf(R * D), u1: buf(B * D), h1: buf(B * D), e: buf(B * D), sE: buf(B * D), six: buf(B * 6 * D),
        er: buf(RT * D), c1: buf(RT * D), g2: buf(RT * D), text: buf(RT * D), outmod: buf(B * 2 * D), hn: buf(R * D), mO: buf(R * D), eps: buf(R * pd), diff: buf(R * pd), dEps: buf(R * pd),
        dmO: buf(R * D), dhn: buf(R * D), dh: buf(R * D), dO2: buf(B * 2 * D), de: buf(B * D), dsix: buf(B * 6 * D), dtext: buf(RT * D), dmod: buf(B * 6 * D),
        dhpp: buf(R * D), dhp: buf(R * D), dhIn: buf(R * D), df: buf(R * D), dg: buf(R * F), du: buf(R * F), dm3: buf(R * D), dn3: buf(R * D), dA2: buf(R * D), dq2: buf(R * D), dk2: buf(RT * D), dv2: buf(RT * D),
        da1: buf(R * D), dA1: buf(R * D), dq1: buf(R * D), dk1: buf(R * D), dv1: buf(R * D), dm1: buf(R * D), dn1: buf(R * D), dg2: buf(RT * D), dc1: buf(RT * D), der: buf(RT * D),
        dsE: buf(B * D), dE: buf(B * D), dh1: buf(B * D), du1: buf(B * D), dsilu1: buf(B * D), sink: buf(Math.max(R, RT) * D),
        blk: [],
      };
      for (let l = 0; l < L; l++) A.blk.push({ modv: buf(B * 6 * D), n1: buf(R * D), m1: buf(R * D), q1: buf(R * D), k1: buf(R * D), v1: buf(R * D), A1: buf(R * D), lse1: buf(B * N * H), Dv1: buf(B * N * H), a1: buf(R * D), hp: buf(R * D), q2: buf(R * D), k2: buf(RT * D), v2: buf(RT * D), A2: buf(R * D), lse2: buf(B * N * H), Dv2: buf(B * N * H), a2: buf(R * D), hpp: buf(R * D), n3: buf(R * D), m3: buf(R * D), u: buf(R * F), g: buf(R * F), f: buf(R * D), hOut: buf(R * D) });
      const nn = N * D, rD = R * D;
      // ---- 前向 ----
      lin(A.X, 'pe_W', 'pe_b', A.pe, R, pd, D);
      D1('addpos', [A.pe, posB, A.xpe], [rD, D, N], rD);
      lin(A.eSin, 't_lin1_W', 't_lin1_b', A.u1, B, 256, D); D1('silu', [A.u1, A.h1], [B * D], B * D);
      lin(A.h1, 't_lin2_W', 't_lin2_b', A.e, B, D, D); D1('silu', [A.e, A.sE], [B * D], B * D);
      lin(A.sE, 'ada_W', 'ada_b', A.six, B, D, 6 * D);
      D1('gather', [P('emb_table'), W.null_emb ? P('null_emb') : P('emb_table'), A.tok, A.er], [RT, D], RT * D);
      lin(A.er, 'cap_lin1_W', 'cap_lin1_b', A.c1, RT, D, D); D1('gelu', [A.c1, A.g2], [RT * D], RT * D); lin(A.g2, 'cap_lin2_W', 'cap_lin2_b', A.text, RT, D, D);
      let h = A.xpe;
      for (let l = 0; l < L; l++) {
        const b = A.blk[l], pf = 'b' + l + '.';
        D1('modadd', [P(pf + 'sst'), A.six, b.modv], [B * 6 * D, 6 * D], B * 6 * D);
        D1('ln', [h, b.n1], [R, D, BITS(1e-6)], R);
        D1('modul', [b.n1, b.modv, b.m1], [rD, D, N, 6 * D, 1, 0], rD);
        lin(b.m1, pf + 'a1_q_W', pf + 'a1_q_b', b.q1, R, D, D); lin(b.m1, pf + 'a1_k_W', pf + 'a1_k_b', b.k1, R, D, D); lin(b.m1, pf + 'a1_v_W', pf + 'a1_v_b', b.v1, R, D, D);
        attF(b.q1, b.k1, b.v1, b.A1, b.lse1, N, N, 0);
        lin(b.A1, pf + 'a1_o_W', pf + 'a1_o_b', b.a1, R, D, D);
        D1('gres', [h, b.modv, b.a1, b.hp], [rD, D, N, 6 * D, 2], rD);
        lin(b.hp, pf + 'a2_q_W', pf + 'a2_q_b', b.q2, R, D, D); lin(A.text, pf + 'a2_k_W', pf + 'a2_k_b', b.k2, RT, D, D); lin(A.text, pf + 'a2_v_W', pf + 'a2_v_b', b.v2, RT, D, D);
        attF(b.q2, b.k2, b.v2, b.A2, b.lse2, N, Lm, 1);
        lin(b.A2, pf + 'a2_o_W', pf + 'a2_o_b', b.a2, R, D, D);
        D1('add', [b.hp, b.a2, b.hpp], [rD], rD);
        D1('ln', [b.hpp, b.n3], [R, D, BITS(1e-6)], R);
        D1('modul', [b.n3, b.modv, b.m3], [rD, D, N, 6 * D, 4, 3], rD);
        lin(b.m3, pf + 'ff1_W', pf + 'ff1_b', b.u, R, D, F); D1('gelu', [b.u, b.g], [R * F], R * F); lin(b.g, pf + 'ff2_W', pf + 'ff2_b', b.f, R, F, D);
        D1('gres', [b.hpp, b.modv, b.f, b.hOut], [rD, D, N, 6 * D, 5], rD);
        h = b.hOut;
      }
      const hL = h;
      D1('outmod', [P('norm_out_sst'), A.e, A.outmod], [B * 2 * D, D], B * 2 * D);
      D1('ln', [hL, A.hn], [R, D, BITS(1e-6)], R);
      D1('modul', [A.hn, A.outmod, A.mO], [rD, D, N, 2 * D, 1, 0], rD);
      lin(A.mO, 'proj_out_W', 'proj_out_b', A.eps, R, D, pd);
      D1('lossprep', [A.eps, A.TGT, A.diff, A.dEps], [R * pd, BITS(2 / (N * pd * B))], R * pd);
      D0('sumsq', [A.diff, lossB], [R * pd, 0]);
      // ---- 反向 ----
      linBwd(A.dEps, A.mO, 'proj_out_W', 'proj_out_b', R, D, pd, A.dmO, false);
      clears.push(A.dO2, A.dsix, A.dtext);
      D1('modbwd', [A.dmO, A.hn, A.outmod, A.dhn, A.dO2], [B, N, D, 2 * D, 1, 0, 2 * D], B * D);
      D1('lnbwd', [A.dhn, hL, A.dh], [R, D, BITS(1e-6), 0], R);
      D1('colsum', [A.dO2, G('norm_out_sst')], [B, 2 * D, 0], 2 * D);
      D1('desum', [A.dO2, A.de], [B * D, D], B * D);
      let dh = A.dh;
      for (let l = L - 1; l >= 0; l--) {
        const b = A.blk[l], pf = 'b' + l + '.', hIn = l === 0 ? A.xpe : A.blk[l - 1].hOut;
        D1('zero', [A.dmod], [B * 6 * D], B * 6 * D);
        D1('copy', [dh, A.dhpp], [rD], rD);
        D1('gatebwd', [dh, b.f, b.modv, A.df, A.dmod], [B, N, D, 6 * D, 5, 6 * D], B * D);
        linBwd(A.df, b.g, pf + 'ff2_W', pf + 'ff2_b', R, F, D, A.dg, false);
        D1('gelubwd', [A.dg, b.u, A.du], [R * F], R * F);
        linBwd(A.du, b.m3, pf + 'ff1_W', pf + 'ff1_b', R, D, F, A.dm3, false);
        D1('modbwd', [A.dm3, b.n3, b.modv, A.dn3, A.dmod], [B, N, D, 6 * D, 4, 3, 6 * D], B * D);
        D1('lnbwd', [A.dn3, b.hpp, A.dhpp], [R, D, BITS(1e-6), 1], R);
        D1('copy', [A.dhpp, A.dhp], [rD], rD);
        linBwd(A.dhpp, b.A2, pf + 'a2_o_W', pf + 'a2_o_b', R, D, D, A.dA2, false);
        D1('attndv', [A.dA2, b.A2, b.Dv2], [B, N, H, hd], B * N * H);
        attB(A.dA2, b.q2, b.k2, b.v2, b.lse2, b.Dv2, A.dq2, A.dk2, A.dv2, N, Lm, 1);
        linBwd(A.dq2, b.hp, pf + 'a2_q_W', pf + 'a2_q_b', R, D, D, A.dhp, true);
        linBwd(A.dk2, A.text, pf + 'a2_k_W', pf + 'a2_k_b', RT, D, D, A.dtext, true);
        linBwd(A.dv2, A.text, pf + 'a2_v_W', pf + 'a2_v_b', RT, D, D, A.dtext, true);
        D1('copy', [A.dhp, A.dhIn], [rD], rD);
        D1('gatebwd', [A.dhp, b.a1, b.modv, A.da1, A.dmod], [B, N, D, 6 * D, 2, 6 * D], B * D);
        linBwd(A.da1, b.A1, pf + 'a1_o_W', pf + 'a1_o_b', R, D, D, A.dA1, false);
        D1('attndv', [A.dA1, b.A1, b.Dv1], [B, N, H, hd], B * N * H);
        attB(A.dA1, b.q1, b.k1, b.v1, b.lse1, b.Dv1, A.dq1, A.dk1, A.dv1, N, N, 0);
        linBwd(A.dq1, b.m1, pf + 'a1_q_W', pf + 'a1_q_b', R, D, D, A.dm1, false);
        linBwd(A.dk1, b.m1, pf + 'a1_k_W', pf + 'a1_k_b', R, D, D, A.dm1, true);
        linBwd(A.dv1, b.m1, pf + 'a1_v_W', pf + 'a1_v_b', R, D, D, A.dm1, true);
        D1('modbwd', [A.dm1, b.n1, b.modv, A.dn1, A.dmod], [B, N, D, 6 * D, 1, 0, 6 * D], B * D);
        D1('copy', [A.dhIn, A.dh], [rD], rD);
        D1('lnbwd', [A.dn1, hIn, A.dh], [R, D, BITS(1e-6), 1], R);
        dh = A.dh;
        D1('colsum', [A.dmod, G(pf + 'sst')], [B, 6 * D, 0], 6 * D);
        D1('acc', [A.dmod, A.dsix], [B * 6 * D], B * 6 * D);
      }
      linBwd(dh, A.X, 'pe_W', 'pe_b', R, pd, D, null, false);
      linBwd(A.dtext, A.g2, 'cap_lin2_W', 'cap_lin2_b', RT, D, D, A.dg2, false);
      D1('gelubwd', [A.dg2, A.c1, A.dc1], [RT * D], RT * D);
      linBwd(A.dc1, A.er, 'cap_lin1_W', 'cap_lin1_b', RT, D, D, A.der, false);
      D1('scatter', [A.der, A.tok, G('emb_table'), W.null_emb ? G('null_emb') : A.sink], [RT, D], D);
      linBwd(A.dsix, A.sE, 'ada_W', 'ada_b', B, D, 6 * D, A.dsE, false);
      D1('silubwd', [A.dsE, A.e, A.dE], [B * D], B * D);
      D1('acc', [A.de, A.dE], [B * D], B * D);
      linBwd(A.dE, A.h1, 't_lin2_W', 't_lin2_b', B, D, D, A.dh1, false);
      D1('silubwd', [A.dh1, A.u1, A.du1], [B * D], B * D);
      linBwd(A.du1, A.eSin, 't_lin1_W', 't_lin1_b', B, 256, D, null, false);
      // ---- 梯度範數、AdamW、EMA ----
      leaves.forEach((a, i) => D0('sumsq', [Gb[i], slots], [a.length, i]));
      D0('clipfin', [slots, hyper], [nL, BITS(tr.clip == null ? 1 : tr.clip)]);
      leaves.forEach((a, i) => D1('adamw', [Pb[i], Mb[i], Vb[i], Gb[i], hyper], [a.length, BITS(0.9), BITS(0.999), BITS(1e-8), BITS(tr.wd == null ? 0.01 : tr.wd)], a.length));
      leaves.forEach((a, i) => D1('ema', [Eb[i], Pb[i], hyper], [a.length], a.length));
      stats.graphs++;
      return { B: B, Lm: Lm, list: list, A: A, clears: clears, keep: keep };
    }

    const getGraph = (B, Lm) => { const k = B + '|' + Lm; let g = graphs.get(k); if (!g) { g = makeGraph(B, Lm); graphs.set(k, g); } return g; };
    const lossStage = dev.createBuffer({ size: 16, usage: USAGE.MAP_READ | USAGE.COPY_DST });
    const hyperStage = dev.createBuffer({ size: 32, usage: USAGE.MAP_READ | USAGE.COPY_DST });

    // 一個訓練步。items：[{ xt, tgt, tok, t }]；h：{ lr, c1, c2, om }。回傳 { loss, gradNorm }
    async function step(items, hp) {
      const B = items.length; let Lm = 1; items.forEach((it) => { Lm = Math.max(Lm, it.tok.length); });
      Lm = Math.max(8, Math.ceil(Lm / 8) * 8);   // 文字長度上限分桶（8、16、24…），最多幾張圖，避免每種長度各建一張圖
      const g = getGraph(B, Lm), A = g.A, n = N * pd;
      const xt = new Float32Array(B * n), tgt = new Float32Array(B * n), eS = new Float32Array(B * 256), tok = new Uint32Array(B * Lm).fill(0xFFFFFFFF), len = new Uint32Array(B);
      items.forEach((it, b) => { xt.set(it.xt, b * n); tgt.set(it.tgt, b * n); eS.set(PX.timestepSin256(it.t), b * 256); if (it.tok.length === 0) { tok[b * Lm] = 0xFFFFFFFE; len[b] = 1; } else { it.tok.forEach((t, j) => { tok[b * Lm + j] = t; }); len[b] = it.tok.length; } });
      const q = dev.queue;
      q.writeBuffer(A.X, 0, xt); q.writeBuffer(A.TGT, 0, tgt); q.writeBuffer(A.eSin, 0, eS); q.writeBuffer(A.tok, 0, tok); q.writeBuffer(A.len, 0, len);
      q.writeBuffer(hyper, 0, new Float32Array([hp.lr, hp.c1, hp.c2, hp.om, 1, 0, 0, 0]));
      const enc = dev.createCommandEncoder();
      Gb.forEach((b) => enc.clearBuffer(b)); enc.clearBuffer(lossB); g.clears.forEach((b) => enc.clearBuffer(b));
      const pass = enc.beginComputePass();
      for (const d of g.list) { pass.setPipeline(d.p); pass.setBindGroup(0, d.bg); pass.dispatchWorkgroups(d.x, d.y); }
      pass.end();
      enc.copyBufferToBuffer(lossB, 0, lossStage, 0, 4); enc.copyBufferToBuffer(hyper, 0, hyperStage, 0, 32);
      q.submit([enc.finish()]);
      await lossStage.mapAsync(1); const sumsq = new Float32Array(lossStage.getMappedRange().slice(0))[0]; lossStage.unmap();
      await hyperStage.mapAsync(1); const hy = new Float32Array(hyperStage.getMappedRange().slice(0)); hyperStage.unmap();
      stats.steps++; stats.dispatches = g.list.length;
      return { loss: sumsq / (n * B), gradNorm: hy[5] };
    }

    // 與主機交換：upload＝主機 Float64 → GPU；sync＝GPU → 主機 Float64（值為 f32 可表示）
    function upload() {
      const q = dev.queue;
      TR.leaves(tr.W).forEach((a, i) => q.writeBuffer(Pb[i], 0, f32(a))); tr.opt.m.forEach((a, i) => q.writeBuffer(Mb[i], 0, f32(a))); tr.opt.v.forEach((a, i) => q.writeBuffer(Vb[i], 0, f32(a)));
      TR.leaves(tr.ema.shadow).forEach((a, i) => q.writeBuffer(Eb[i], 0, f32(a)));
    }
    async function sync() {
      const sets = [[Pb, TR.leaves(tr.W)], [Mb, tr.opt.m], [Vb, tr.opt.v], [Eb, TR.leaves(tr.ema.shadow)]];
      let total = 0; sets.forEach(([bs, arrs]) => arrs.forEach((a) => { total += a.length; }));
      const stg = dev.createBuffer({ size: total * 4, usage: USAGE.MAP_READ | USAGE.COPY_DST }), enc = dev.createCommandEncoder();
      let off = 0; sets.forEach(([bs, arrs]) => arrs.forEach((a, i) => { enc.copyBufferToBuffer(bs[i], 0, stg, off, a.length * 4); off += a.length * 4; }));
      dev.queue.submit([enc.finish()]); await stg.mapAsync(1);
      const all = new Float32Array(stg.getMappedRange().slice(0)); stg.unmap(); stg.destroy();
      off = 0; sets.forEach(([bs, arrs]) => arrs.forEach((a) => { for (let i = 0; i < a.length; i++) a[i] = all[off + i]; off += a.length; }));
    }
    // 測試用：讀回最近一步的（未裁剪）梯度，{ 葉名: Float32Array }
    async function grads() {
      let total = 0; Gb.forEach((b, i) => { total += leaves[i].length; });
      const stg = dev.createBuffer({ size: total * 4, usage: USAGE.MAP_READ | USAGE.COPY_DST }), enc = dev.createCommandEncoder(); let off = 0;
      Gb.forEach((b, i) => { enc.copyBufferToBuffer(b, 0, stg, off, leaves[i].length * 4); off += leaves[i].length * 4; });
      dev.queue.submit([enc.finish()]); await stg.mapAsync(1); const all = new Float32Array(stg.getMappedRange().slice(0)); stg.unmap(); stg.destroy();
      const out = {}; off = 0; names.forEach((n, i) => { out[n] = all.slice(off, off + leaves[i].length); off += leaves[i].length; }); return out;
    }
    // 診斷：逐個派發各自提交並收集驗證錯誤（哪個核心、哪組綁定出問題），回傳 [{ i, name, error }]
    async function validate(B, Lm) {
      const g = getGraph(B, Lm), bad = [], seen = new Set();
      for (let i = 0; i < g.list.length; i++) {
        const d = g.list[i]; dev.pushErrorScope('validation');
        const enc = dev.createCommandEncoder(), pass = enc.beginComputePass(); pass.setPipeline(d.p); pass.setBindGroup(0, d.bg); pass.dispatchWorkgroups(d.x, d.y); pass.end(); dev.queue.submit([enc.finish()]);
        const err = await dev.popErrorScope(); if (err && !seen.has(d.name)) { seen.add(d.name); bad.push({ i: i, name: d.name, error: String(err.message).slice(0, 300) }); }
      }
      return bad;
    }
    // 診斷：回報最近一個圖中含非有限值的緩衝區（依建立順序）
    async function nanScan(B, Lm) {
      const g = getGraph(B, Lm), ents = []; Object.keys(g.A).forEach((k) => { if (k === 'blk') g.A.blk.forEach((b, l) => Object.keys(b).forEach((kk) => ents.push(['blk' + l + '.' + kk, b[kk]]))); else ents.push([k, g.A[k]]); });
      const bad = [];
      for (const [name, b] of ents) { const stg = dev.createBuffer({ size: b.size, usage: USAGE.MAP_READ | USAGE.COPY_DST }), enc = dev.createCommandEncoder(); enc.copyBufferToBuffer(b, 0, stg, 0, b.size); dev.queue.submit([enc.finish()]); await stg.mapAsync(1); const a = new Float32Array(stg.getMappedRange().slice(0)); stg.unmap(); stg.destroy(); let c = 0, mx = 0; for (const v of a) { if (!Number.isFinite(v)) c++; else mx = Math.max(mx, Math.abs(v)); } if (c) bad.push({ name: name, nonfinite: c, of: a.length }); }
      return bad;
    }
    // 診斷：各核心名稱的總耗時（同名的派發一起提交，重複取最小；在目前狀態上跑，只用在拋棄式步進器）
    async function profile(B, Lm, reps) {
      const g = getGraph(B, Lm), by = {}; g.list.forEach((d) => { (by[d.name] = by[d.name] || []).push(d); });
      const res = {};
      for (const name of Object.keys(by)) {
        let best = 1e9;
        for (let r = 0; r < (reps || 3); r++) {
          const enc = dev.createCommandEncoder(), pass = enc.beginComputePass(); by[name].forEach((d) => { pass.setPipeline(d.p); pass.setBindGroup(0, d.bg); pass.dispatchWorkgroups(d.x, d.y); }); pass.end();
          const t0 = performance.now(); dev.queue.submit([enc.finish()]); await dev.queue.onSubmittedWorkDone(); best = Math.min(best, performance.now() - t0);
        }
        res[name] = { count: by[name].length, ms: Math.round(best * 100) / 100 };
      }
      return res;
    }
    function destroy() { [].concat(Pb, Mb, Vb, Eb, Gb, [posB, hyper, slots, lossB, lossStage, hyperStage, staging]).forEach((b) => { try { b.destroy(); } catch (e) { /* */ } }); }
    return { step, upload, sync, grads, validate, nanScan, profile, destroy, stats, names };
  }

  // 一個完整訓練步（含主機端的步數計數）：tr.opt.t、tr.ema.optimizationStep 在主機端遞增，c1、c2、decay 由主機算好送進 GPU
  async function trainStep(stepper, tr, items, o) {
    const b1 = 0.9, b2 = 0.999;
    tr.opt.t += 1; const c1 = 1 - Math.pow(b1, tr.opt.t), c2 = 1 - Math.pow(b2, tr.opt.t);
    tr.ema.optimizationStep += 1; const decay = TR.emaGetDecay(tr.ema, tr.ema.optimizationStep); tr.ema.curDecay = decay;
    return stepper.step(items, { lr: o.lr, c1: c1, c2: c2, om: 1 - decay });
  }
  return { createStepper, trainStep, leafNames, KER };
}));
