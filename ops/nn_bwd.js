'use strict';
// 擴散轉換器用到的運算的反向傳播（CPU 參考實作，Float64 中間計算）。與 ops/nn_extra.js 的前向成對。
// 期望值：tools/nn_bwd_fixture.json（PyTorch autograd 產生），由 ops/nn_bwd_test.js 逐元素比對。
// 介面（全部列主序）：
//   linearBwd(dy, x, W, R, Din, Dout) → { dx, dW, db }        y = x·Wᵀ + b（W 為 Dout×Din）
//   siluBwd(dy, x) → dx                                       y = x·σ(x)
//   layerNormNoAffineBwd(dy, x, T, D, eps) → dx               無仿射 LayerNorm（有偏變異數）
//   geluTanhBwd(dy, x) → dx                                   GELU tanh 近似
//   mhaNoncausalBwd(dout, q, k, v, T, H, hd) → { dq, dk, dv } 非因果多頭注意力
//   modulateBwd(dy, xh, s, sh, B, N, D) → { dxh, ds, dsh }    y[b,n,d] = xh·(1+s[b,d]) + sh[b,d]
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.FaNnBwd = factory();
}(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  function linearBwd(dy, x, W, R, Din, Dout) {
    const dx = new Float64Array(R * Din), dW = new Float64Array(Dout * Din), db = new Float64Array(Dout);
    for (let r = 0; r < R; r++) for (let o = 0; o < Dout; o++) {
      const g = dy[r * Dout + o];
      db[o] += g;
      for (let i = 0; i < Din; i++) {
        dx[r * Din + i] += g * W[o * Din + i];
        dW[o * Din + i] += g * x[r * Din + i];
      }
    }
    return { dx, dW, db };
  }

  function siluBwd(dy, x) {
    const dx = new Float64Array(x.length);
    for (let i = 0; i < x.length; i++) {
      const s = 1 / (1 + Math.exp(-x[i]));
      dx[i] = dy[i] * s * (1 + x[i] * (1 - s));
    }
    return dx;
  }

  function layerNormNoAffineBwd(dy, x, T, D, eps) {
    const dx = new Float64Array(T * D);
    const e = eps === undefined ? 1e-5 : eps;
    for (let t = 0; t < T; t++) {
      let mean = 0;
      for (let i = 0; i < D; i++) mean += x[t * D + i];
      mean /= D;
      let v = 0;
      for (let i = 0; i < D; i++) { const d = x[t * D + i] - mean; v += d * d; }
      v /= D;
      const inv = 1 / Math.sqrt(v + e);
      // y = (x − μ)·inv；dx = inv·(dy − mean(dy) − y·mean(dy·y))
      let mdy = 0, mdyy = 0;
      for (let i = 0; i < D; i++) {
        const y = (x[t * D + i] - mean) * inv;
        mdy += dy[t * D + i];
        mdyy += dy[t * D + i] * y;
      }
      mdy /= D; mdyy /= D;
      for (let i = 0; i < D; i++) {
        const y = (x[t * D + i] - mean) * inv;
        dx[t * D + i] = inv * (dy[t * D + i] - mdy - y * mdyy);
      }
    }
    return dx;
  }

  function geluTanhBwd(dy, x) {
    const dx = new Float64Array(x.length);
    const c = Math.sqrt(2 / Math.PI);
    for (let i = 0; i < x.length; i++) {
      const v = x[i];
      const u = c * (v + 0.044715 * v * v * v);
      const th = Math.tanh(u);
      const du = c * (1 + 3 * 0.044715 * v * v);
      const d = 0.5 * (1 + th) + 0.5 * v * (1 - th * th) * du;
      dx[i] = dy[i] * d;
    }
    return dx;
  }

  function mhaNoncausalBwd(dout, q, k, v, T, H, hd) {
    const D = H * hd;
    const dq = new Float64Array(T * D), dk = new Float64Array(T * D), dv = new Float64Array(T * D);
    const sc = 1 / Math.sqrt(hd);
    const P = new Float64Array(T * T), dP = new Float64Array(T * T);
    for (let h = 0; h < H; h++) {
      const off = h * hd;
      // 前向：P（softmax）
      for (let i = 0; i < T; i++) {
        let mx = -Infinity;
        for (let j = 0; j < T; j++) {
          let dot = 0;
          for (let d = 0; d < hd; d++) dot += q[i * D + off + d] * k[j * D + off + d];
          P[i * T + j] = dot * sc;
          if (P[i * T + j] > mx) mx = P[i * T + j];
        }
        let z = 0;
        for (let j = 0; j < T; j++) { P[i * T + j] = Math.exp(P[i * T + j] - mx); z += P[i * T + j]; }
        for (let j = 0; j < T; j++) P[i * T + j] /= z;
      }
      // 反向：out = P·v
      for (let i = 0; i < T; i++) for (let j = 0; j < T; j++) {
        let acc = 0;
        for (let d = 0; d < hd; d++) {
          acc += dout[i * D + off + d] * v[j * D + off + d];
          dv[j * D + off + d] += P[i * T + j] * dout[i * D + off + d];
        }
        dP[i * T + j] = acc;
      }
      // softmax 反向：dS = P ⊙ (dP − Σ_j P·dP)，再乘 sc 得到對 (q·k) 的梯度
      for (let i = 0; i < T; i++) {
        let rowDot = 0;
        for (let j = 0; j < T; j++) rowDot += P[i * T + j] * dP[i * T + j];
        for (let j = 0; j < T; j++) {
          const dS = P[i * T + j] * (dP[i * T + j] - rowDot) * sc;
          for (let d = 0; d < hd; d++) {
            dq[i * D + off + d] += dS * k[j * D + off + d];
            dk[j * D + off + d] += dS * q[i * D + off + d];
          }
        }
      }
    }
    return { dq, dk, dv };
  }

  function modulateBwd(dy, xh, s, sh, B, N, D) {
    const dxh = new Float64Array(B * N * D), ds = new Float64Array(B * D), dsh = new Float64Array(B * D);
    for (let b = 0; b < B; b++) for (let n = 0; n < N; n++) for (let d = 0; d < D; d++) {
      const i = (b * N + n) * D + d;
      dxh[i] = dy[i] * (1 + s[b * D + d]);
      ds[b * D + d] += dy[i] * xh[i];
      dsh[b * D + d] += dy[i];
    }
    return { dxh, ds, dsh };
  }

  return { linearBwd, siluBwd, layerNormNoAffineBwd, geluTanhBwd, mhaNoncausalBwd, modulateBwd };
}));
