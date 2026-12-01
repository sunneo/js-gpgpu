'use strict';
// 移植自 diffusers v0.35.2 的 PixArtTransformer2DModel（huggingface/diffusers，Apache-2.0）。
// 來源（模組路徑）與對應：
//   前向本體：models/transformers/pixart_transformer_2d.py  PixArtTransformer2DModel.forward
//   區塊：    models/attention.py  BasicTransformerBlock.forward（norm_type＝ada_norm_single 分支）
//   注意力：  models/attention_processor.py（AttnProcessor2_0：縮放點積，縮放 1/√hd，非因果）
//   patch 嵌入與時間步：models/embeddings.py  PatchEmbed.forward、Timesteps（flip_sin_to_cos、downscale 0、256 維）、
//            TimestepEmbedding（linear_1 → SiLU → linear_2）、PixArtAlphaTextProjection（linear_1 → GELU(tanh) → linear_2）
//   AdaLayerNormSingle：models/normalization.py（SiLU → Linear 到 6D）
//   FeedForward：models/attention.py（GELU approximate="tanh"）
// 與 diffusers 的已知差異（逐項列出）：
//   1. 時間步正弦在 Float64 計算（diffusers 的 Timesteps 用 float32）。差異約 1e-8 級（fixture 檢查 e_sin 差 3.6e-15 是對 Float64 手算式，另外對 diffusers 的 float32 路徑只允許 1e-5）。
//   2. 位置表 pos_embed.pos_embed 由呼叫端提供（diffusers 以 get_2d_sincos_pos_embed 算出、存為非持久緩衝區）；尚未移植 get_2d_sincos_pos_embed。
//   3. 只實作前向；沒有 dropout（diffusers 的訓練模式 dropout 為 0）、沒有 attention_mask、沒有 gradient checkpointing。
// 資料排列：token n＝py·(W/p)＋px；pd 的順序 (ph·p＋pw)·C＋c（與 diffusers 的 unpatchify 相同）。權重為 PyTorch 的 (out, in) 列主序。
// 權重載入：ops/pixart_load.js（diffusers state_dict 鍵名 → 參數）。期望值與權重來源：tools/gen_pixart_fixture.py。
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.FaPixartCpu = factory();
}(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  // 對應 torch.nn.functional.linear（nn.Linear）：Y[r, o] = Σ_i X[r, i]·W[o, i] + b[o]；X 為 R×Din，W 為 Dout×Din
  function linear(X, R, Din, W, b, Dout) {
    const Y = new Float64Array(R * Dout);
    for (let r = 0; r < R; r++) for (let o = 0; o < Dout; o++) {
      let acc = b ? b[o] : 0;
      for (let i = 0; i < Din; i++) acc += X[r * Din + i] * W[o * Din + i];
      Y[r * Dout + o] = acc;
    }
    return Y;
  }

  // 對應 nn.LayerNorm(normalized_shape, elementwise_affine=False, eps)：有偏變異數；diffusers 的 norm1、norm2、norm_out 都用 eps 1e-6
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

  // 對應 nn.GELU(approximate="tanh")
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

  // 對應 AttnProcessor2_0（scaled_dot_product_attention，非因果，無 mask）；頭依序切分，與 diffusers 的 view(B, -1, heads, hd) 相同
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

  // 對應 models/embeddings.py Timesteps＋get_timestep_embedding（num_channels 256、flip_sin_to_cos＝true、downscale_freq_shift 0、max_period 10000）；Float64（與 diffusers 的差異見檔頭第 1 點）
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
