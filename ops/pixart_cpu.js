'use strict';
// PixArt 風格文字條件 DiT 的 CPU 參考（Float64 全程計算）。結構與 diffusers 的 PixArtTransformer2DModel（0.35.2）相同：
//   patch 卷積（以矩陣乘實作）＋固定位置嵌入（由 diffusers 的緩衝區給定）
//   時間步：正弦（256 維，flip_sin_to_cos，downscale 0）→ Linear → SiLU → Linear＝e；six＝Linear(SiLU(e))（6D）
//   文字：嵌入表（13×D）→ Linear → GELU(tanh) → Linear（caption projection）
//   區塊：ada_norm_single（每區塊 scale_shift_table＋six 分成 shift/scale/gate 各兩組）
//     自注意力（非因果，有偏置）→ 門控殘差；交叉注意力（q 來自影像、k/v 來自文字，無正規化）→ 殘差；
//     LayerNorm（無仿射，eps 1e-6）→ 調變 → FFN（Linear → GELU(tanh) → Linear）→ 門控殘差
//   輸出：scale_shift_table＋e 得 shift/scale → LayerNorm → 調變 → Linear 到 p·p·C
// token 排列與 diffusers 相同：token n＝py·(W/p)＋px；pd 的順序 (ph·p＋pw)·C＋c。
// 權重格式：PyTorch 的 (out, in) 列主序；期望值與權重見 tools/gen_pixart_fixture.py 產生的 tools/pixart_fixture.json。
// 注意：這裡的模型規模由 fixture 決定（D＝16、2 頭、2 區塊）；沒有反向、WGSL、訓練迴圈，那些是之後的工作。
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.FaPixartCpu = factory();
}(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  // Y[r, o] = Σ_i X[r, i]·W[o, i] + b[o]；X 為 R×Din，W 為 Dout×Din
  function linear(X, R, Din, W, b, Dout) {
    const Y = new Float64Array(R * Dout);
    for (let r = 0; r < R; r++) for (let o = 0; o < Dout; o++) {
      let acc = b ? b[o] : 0;
      for (let i = 0; i < Din; i++) acc += X[r * Din + i] * W[o * Din + i];
      Y[r * Dout + o] = acc;
    }
    return Y;
  }

  function layerNormNoAffine(X, T, D, eps) {
    const Y = new Float64Array(T * D);
    for (let t = 0; t < T; t++) {
      let mean = 0;
      for (let i = 0; i < D; i++) mean += X[t * D + i];
      mean /= D;
      let v = 0;
      for (let i = 0; i < D; i++) { const d = X[t * D + i] - mean; v += d * d; }
      v /= D;
      const inv = 1 / Math.sqrt(v + eps);
      for (let i = 0; i < D; i++) Y[t * D + i] = (X[t * D + i] - mean) * inv;
    }
    return Y;
  }

  function geluTanh(X) {
    const Y = new Float64Array(X.length), c = Math.sqrt(2 / Math.PI);
    for (let i = 0; i < X.length; i++) { const v = X[i]; Y[i] = 0.5 * v * (1 + Math.tanh(c * (v + 0.044715 * v * v * v))); }
    return Y;
  }

  function silu(X) {
    const Y = new Float64Array(X.length);
    for (let i = 0; i < X.length; i++) Y[i] = X[i] / (1 + Math.exp(-X[i]));
    return Y;
  }

  // 多頭注意力（非因果，query 與 key/value 的長度可以不同）。q：Tq×(H·hd)，k、v：Tk×(H·hd)；縮放 1/√hd。
  function attention(q, Tq, k, v, Tk, H, hd) {
    const D = H * hd, out = new Float64Array(Tq * D), sc = 1 / Math.sqrt(hd), s = new Float64Array(Tk);
    for (let h = 0; h < H; h++) {
      const off = h * hd;
      for (let i = 0; i < Tq; i++) {
        let mx = -Infinity;
        for (let j = 0; j < Tk; j++) {
          let dot = 0;
          for (let d = 0; d < hd; d++) dot += q[i * D + off + d] * k[j * D + off + d];
          s[j] = dot * sc;
          if (s[j] > mx) mx = s[j];
        }
        let z = 0;
        for (let j = 0; j < Tk; j++) { s[j] = Math.exp(s[j] - mx); z += s[j]; }
        for (let d = 0; d < hd; d++) {
          let acc = 0;
          for (let j = 0; j < Tk; j++) acc += (s[j] / z) * v[j * D + off + d];
          out[i * D + off + d] = acc;
        }
      }
    }
    return out;
  }

  // 正弦時間步嵌入（256 維，flip_sin_to_cos＝true：cos 在前、sin 在後；downscale 0）。與 diffusers Timesteps 同式，Float64。
  function timestepSin256(t) {
    const half = 128, out = new Float64Array(256);
    for (let i = 0; i < half; i++) {
      const fr = Math.exp(-Math.log(10000) * i / half);
      const a = t * fr;
      out[i] = Math.cos(a);
      out[half + i] = Math.sin(a);
    }
    return out;
  }

  // 前向。W 為 fixture 的權重物件（見 gen_pixart_fixture.py）；xTok 為 N×pd；toks 為 3 個詞元 id；t 為時間步。
  // 回傳所有中間值（供逐層對拍）與最後的 ε（token 排列）。
  function forward(W, xTok, toks, t) {
    const D = W.D, N = W.N, pd = W.pd, H = W.heads, hd = W.hd, L = W.L, Lt = toks.length;
    const r = {};
    // 1. 影像 → token 嵌入（patch 卷積的矩陣乘）＋固定位置
    const pe = linear(xTok, N, pd, W.pe_W, W.pe_b, D);
    const xpe = new Float64Array(N * D);
    for (let i = 0; i < N * D; i++) xpe[i] = pe[i] + W.pos[i];
    r.xpe = xpe;
    // 2. 時間步
    const eSin = timestepSin256(t);
    r.e_sin = eSin;
    const h1 = silu(linear(eSin, 1, 256, W.t_lin1_W, W.t_lin1_b, D));
    const e = linear(h1, 1, D, W.t_lin2_W, W.t_lin2_b, D);
    r.e = e;
    r.six = linear(silu(e), 1, D, W.ada_W, W.ada_b, 6 * D);
    // 3. 文字：嵌入表列 → caption projection
    const embRows = new Float64Array(Lt * D);
    for (let j = 0; j < Lt; j++) for (let d = 0; d < D; d++) embRows[j * D + d] = W.emb_table[toks[j] * D + d];
    const text = linear(geluTanh(linear(embRows, Lt, D, W.cap_lin1_W, W.cap_lin1_b, D)), Lt, D, W.cap_lin2_W, W.cap_lin2_b, D);
    r.text = text;
    // 4. 區塊
    let h = Float64Array.from(xpe);   // 複製：h 會被區塊原地更新，r.xpe 必須保留嵌入後的值
    r.blk_out = [];
    for (let l = 0; l < L; l++) {
      const B = W.blocks[l];
      // 調變：sst[k][d] + six[k·D + d]，k＝0..5 依序為 shift_msa、scale_msa、gate_msa、shift_mlp、scale_mlp、gate_mlp
      const mod = new Float64Array(6 * D);
      for (let i = 0; i < 6 * D; i++) mod[i] = B.sst[i] + r.six[i];
      const sh = (k) => mod.subarray(k * D, (k + 1) * D);
      // 自注意力
      const n1 = layerNormNoAffine(h, N, D, 1e-6);
      for (let i = 0; i < N; i++) for (let d = 0; d < D; d++) n1[i * D + d] = n1[i * D + d] * (1 + sh(1)[d]) + sh(0)[d];
      const q1 = linear(n1, N, D, B.a1_q_W, B.a1_q_b, D), k1 = linear(n1, N, D, B.a1_k_W, B.a1_k_b, D), v1 = linear(n1, N, D, B.a1_v_W, B.a1_v_b, D);
      const a1 = linear(attention(q1, N, k1, v1, N, H, hd), N, D, B.a1_o_W, B.a1_o_b, D);
      for (let i = 0; i < N; i++) for (let d = 0; d < D; d++) h[i * D + d] += sh(2)[d] * a1[i * D + d];
      // 交叉注意力（無前置正規化）
      const q2 = linear(h, N, D, B.a2_q_W, B.a2_q_b, D), k2 = linear(text, Lt, D, B.a2_k_W, B.a2_k_b, D), v2 = linear(text, Lt, D, B.a2_v_W, B.a2_v_b, D);
      const a2 = linear(attention(q2, N, k2, v2, Lt, H, hd), N, D, B.a2_o_W, B.a2_o_b, D);
      for (let i = 0; i < N * D; i++) h[i] += a2[i];
      // FFN
      const n3 = layerNormNoAffine(h, N, D, 1e-6);
      for (let i = 0; i < N; i++) for (let d = 0; d < D; d++) n3[i * D + d] = n3[i * D + d] * (1 + sh(4)[d]) + sh(3)[d];
      const f = linear(geluTanh(linear(n3, N, D, B.ff1_W, B.ff1_b, 4 * D)), N, 4 * D, B.ff2_W, B.ff2_b, D);
      for (let i = 0; i < N; i++) for (let d = 0; d < D; d++) h[i * D + d] += sh(5)[d] * f[i * D + d];
      r.blk_out.push(Float64Array.from(h));
    }
    // 5. 輸出
    const shiftO = new Float64Array(D), scaleO = new Float64Array(D);
    for (let d = 0; d < D; d++) { shiftO[d] = W.norm_out_sst[d] + e[d]; scaleO[d] = W.norm_out_sst[D + d] + e[d]; }
    const hn = layerNormNoAffine(h, N, D, 1e-6);
    for (let i = 0; i < N; i++) for (let d = 0; d < D; d++) hn[i * D + d] = hn[i * D + d] * (1 + scaleO[d]) + shiftO[d];
    r.eps_tok = linear(hn, N, D, W.proj_out_W, W.proj_out_b, pd);
    return r;
  }

  return { forward, linear, layerNormNoAffine, geluTanh, silu, attention, timestepSin256 };
}));
