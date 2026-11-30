'use strict';
// 擴散轉換器（DiT）用到、但 nn_ops.js 尚未提供的運算。全部為 CPU 參考實作（Float64 中間計算，輸出 Float32Array，列主序）。
// 還沒有 WebGPU 核心：這些函式是之後 GPU 核心的正確性基準，GPU 版要與這裡逐元素比對。
// 介面：
//   layerNormNoAffineRef(x, T, D, eps) → Float32Array(T×D)     無仿射 LayerNorm（有偏變異數；diffusers 的 norm_out 與 AdaLayerNormZero 用這個）
//   geluTanhRef(x) → Float32Array                              GELU，tanh 近似（diffusers 的 gelu-approximate）
//   mhaNoncausalRef(q, k, v, T, H, hd) → Float32Array(T×H·hd)  非因果多頭注意力；q/k/v 為 T×(H·hd)，頭依序切分（與 reshape(T,H,hd) 相同）
//   addBiasRef(x, R, C, b) → Float32Array(R×C)                 每列加上長度 C 的偏置
//   timestepSinRef(t, dim, flipSinToCos, downscaleFreqShift, maxPeriod) → Float32Array(N×dim)
//                                                              正弦時間步嵌入（同 diffusers.get_timestep_embedding；dim 為奇數時補零）
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.FaNnExtra = factory();
}(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  function layerNormNoAffineRef(x, T, D, eps) {
    const out = new Float32Array(T * D);
    const e = eps === undefined ? 1e-5 : eps;
    for (let t = 0; t < T; t++) {
      let mean = 0;
      for (let i = 0; i < D; i++) mean += x[t * D + i];
      mean /= D;
      let v = 0;
      for (let i = 0; i < D; i++) { const d = x[t * D + i] - mean; v += d * d; }
      v /= D;                       // 有偏變異數（與 torch 的 layer_norm 相同）
      const inv = 1 / Math.sqrt(v + e);
      for (let i = 0; i < D; i++) out[t * D + i] = (x[t * D + i] - mean) * inv;
    }
    return out;
  }

  function geluTanhRef(x) {
    const out = new Float32Array(x.length);
    const c = Math.sqrt(2 / Math.PI);
    for (let i = 0; i < x.length; i++) {
      const v = x[i];
      out[i] = 0.5 * v * (1 + Math.tanh(c * (v + 0.044715 * v * v * v)));
    }
    return out;
  }

  function mhaNoncausalRef(q, k, v, T, H, hd) {
    const D = H * hd;
    const out = new Float32Array(T * D);
    const sc = 1 / Math.sqrt(hd);
    const s = new Float64Array(T);
    for (let h = 0; h < H; h++) {
      const off = h * hd;
      for (let i = 0; i < T; i++) {
        let mx = -Infinity;
        for (let j = 0; j < T; j++) {
          let dot = 0;
          for (let d = 0; d < hd; d++) dot += q[i * D + off + d] * k[j * D + off + d];
          s[j] = dot * sc;
          if (s[j] > mx) mx = s[j];
        }
        let z = 0;
        for (let j = 0; j < T; j++) { s[j] = Math.exp(s[j] - mx); z += s[j]; }
        for (let d = 0; d < hd; d++) {
          let acc = 0;
          for (let j = 0; j < T; j++) acc += (s[j] / z) * v[j * D + off + d];
          out[i * D + off + d] = acc;
        }
      }
    }
    return out;
  }

  function addBiasRef(x, R, C, b) {
    const out = new Float32Array(R * C);
    for (let r = 0; r < R; r++) for (let c = 0; c < C; c++) out[r * C + c] = x[r * C + c] + b[c];
    return out;
  }

  function timestepSinRef(t, dim, flipSinToCos, downscaleFreqShift, maxPeriod) {
    const N = t.length;
    const half = Math.floor(dim / 2);
    const mp = maxPeriod === undefined ? 10000 : maxPeriod;
    const shift = downscaleFreqShift === undefined ? 1 : downscaleFreqShift;
    const out = new Float32Array(N * dim);
    const freq = new Float64Array(half);
    for (let i = 0; i < half; i++) freq[i] = Math.exp(-Math.log(mp) * i / (half - shift));
    for (let n = 0; n < N; n++) {
      const sinPart = new Float64Array(half), cosPart = new Float64Array(half);
      for (let i = 0; i < half; i++) {
        const a = t[n] * freq[i];
        sinPart[i] = Math.sin(a);
        cosPart[i] = Math.cos(a);
      }
      // 順序：flip 為 cos 在前、sin 在後；否則 sin 在前、cos 在後（與 diffusers 相同）
      const first = flipSinToCos ? cosPart : sinPart;
      const second = flipSinToCos ? sinPart : cosPart;
      for (let i = 0; i < half; i++) { out[n * dim + i] = first[i]; out[n * dim + half + i] = second[i]; }
      // 奇數維度：最後一維補零（out 已是零初始化）
    }
    return out;
  }

  return { layerNormNoAffineRef, geluTanhRef, mhaNoncausalRef, addBiasRef, timestepSinRef };
}));
