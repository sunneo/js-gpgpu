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
//   1. 時間步正弦以 float32 運算（Math.fround，與 diffusers 的 float32 Timesteps 相同）；殘留差異來自 sin、cos、exp 的實作（見 timestepSin256 的註解）。
//   2. 位置表 pos_embed.pos_embed 由呼叫端提供（diffusers 以 get_2d_sincos_pos_embed 算出、存為非持久緩衝區）；尚未移植 get_2d_sincos_pos_embed。
//   3. 沒有 dropout（diffusers 的 dropout 設為 0）、沒有 attention_mask、沒有 gradient checkpointing。
// 資料排列：token n＝py·(W/p)＋px；pd 的順序 (ph·p＋pw)·C＋c（與 diffusers 的 unpatchify 相同）。權重為 PyTorch 的 (out, in) 列主序。
// 權重載入：ops/pixart_load.js（diffusers state_dict 鍵名 → 參數）。反向：ops/pixart_grad.js。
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

  // 對應 nn.SiLU（torch.nn.functional.silu）
  function silu(X) {
    const Y = new Float64Array(X.length);
    for (let i = 0; i < X.length; i++) Y[i] = X[i] / (1 + Math.exp(-X[i]));
    return Y;
  }

  // 對應 AttnProcessor2_0（scaled_dot_product_attention，非因果，無 mask）；頭依序切分，與 diffusers 的 view(B, -1, heads, hd) 相同
  // q：Tq×(H·hd)，k、v：Tk×(H·hd)，縮放 1/√hd。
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

  // 對應 models/embeddings.py Timesteps＋get_timestep_embedding（num_channels 256、flip_sin_to_cos＝true、downscale_freq_shift 0、max_period 10000）
  // diffusers 預設以 float32 計算：這裡每個運算後都用 Math.fround 取到 float32（與 torch 的 float32 運算順序相同：指數、時間步乘積、sin、cos）。
  // 殘留差異：torch 的 sin、cos、exp 是向量化實作，最後一位可能不同（見 tools 的對拍：損失相對差 2e-8 級）。
  function timestepSin256(t) {
    const half = 128, out = new Float64Array(256), f = Math.fround;
    const tf = f(t);
    for (let i = 0; i < half; i++) {
      const fr = f(Math.exp(f(f(-Math.log(10000)) * f(i)) / half));
      const a = f(tf * fr);
      out[i] = f(Math.cos(a));
      out[half + i] = f(Math.sin(a));
    }
    return out;
  }

  // 前向（單一樣本）。回傳 { eps：N×pd，cache：反向需要的中間值 }。
  // 對應 PixArtTransformer2DModel.forward：
  //   pos_embed（PatchEmbed）→ adaln_single（時間步＋AdaLayerNormSingle）→ caption_projection（文字）
  //   → transformer_blocks（BasicTransformerBlock，ada_norm_single）→ norm_out＋scale_shift_table → proj_out
  function forward(W, xTok, toks, t) {
    const D = W.D, N = W.N, pd = W.pd, H = W.heads, hd = W.hd, L = W.L;
    // 空 caption（沒有位元組詞元）用可學習的 null 嵌入當作長度 1 的文字序列（對應 PixArt 原作的無條件嵌入；與 diffusers 的偏離見 CHANGELOG）
    const useNull = toks.length === 0, Lt = useNull ? 1 : toks.length;
    if (useNull && !W.null_emb) throw new Error('空 caption 需要 W.null_emb（文字 null 嵌入）');
    const C = {};
    C.xTok = Float64Array.from(xTok); C.toks = toks.slice(); C.t = t;
    // 1. patch 嵌入＋固定位置
    const pe = linear(xTok, N, pd, W.pe_W, W.pe_b, D);
    const xpe = new Float64Array(N * D);
    for (let i = 0; i < N * D; i++) xpe[i] = pe[i] + W.pos[i];
    C.xpe = xpe;
    // 2. 時間步：e＝Linear(SiLU(Linear(sin)))；six＝Linear(SiLU(e))
    C.eSin = timestepSin256(t);
    C.u1 = linear(C.eSin, 1, 256, W.t_lin1_W, W.t_lin1_b, D);
    C.h1 = silu(C.u1);
    C.e = linear(C.h1, 1, D, W.t_lin2_W, W.t_lin2_b, D);
    C.sE = silu(C.e);
    C.six = linear(C.sE, 1, D, W.ada_W, W.ada_b, 6 * D);
    // 3. 文字：嵌入表列 → Linear → GELU(tanh) → Linear
    C.useNull = useNull;
    C.er = new Float64Array(Lt * D);
    if (useNull) { for (let d = 0; d < D; d++) C.er[d] = W.null_emb[d]; }
    else for (let j = 0; j < Lt; j++) for (let d = 0; d < D; d++) C.er[j * D + d] = W.emb_table[toks[j] * D + d];
    C.c1 = linear(C.er, Lt, D, W.cap_lin1_W, W.cap_lin1_b, D);
    C.g2 = geluTanh(C.c1);
    C.text = linear(C.g2, Lt, D, W.cap_lin2_W, W.cap_lin2_b, D);
    // 4. 區塊
    let h = Float64Array.from(xpe);
    C.blocks = [];
    for (let l = 0; l < L; l++) {
      const B = W.blocks[l], b = {};
      b.hIn = Float64Array.from(h);
      // scale_shift_table[None] + timestep.reshape(B, 6, D)：mod＝sst＋six（6 段依序 shift_msa、scale_msa、gate_msa、shift_mlp、scale_mlp、gate_mlp）
      b.mod = new Float64Array(6 * D);
      for (let i = 0; i < 6 * D; i++) b.mod[i] = B.sst[i] + C.six[i];
      const sh = (k) => b.mod.subarray(k * D, (k + 1) * D);
      // 自注意力（norm1 無仿射 → 調變 → attn1 → 門控殘差）
      b.n1 = layerNormNoAffine(h, N, D, 1e-6);
      b.m1 = new Float64Array(N * D);
      for (let i = 0; i < N; i++) for (let d = 0; d < D; d++) b.m1[i * D + d] = b.n1[i * D + d] * (1 + sh(1)[d]) + sh(0)[d];
      b.q1 = linear(b.m1, N, D, B.a1_q_W, B.a1_q_b, D);
      b.k1 = linear(b.m1, N, D, B.a1_k_W, B.a1_k_b, D);
      b.v1 = linear(b.m1, N, D, B.a1_v_W, B.a1_v_b, D);
      b.A1 = attention(b.q1, N, b.k1, b.v1, N, H, hd);
      b.a1 = linear(b.A1, N, D, B.a1_o_W, B.a1_o_b, D);
      b.hp = new Float64Array(N * D);
      for (let i = 0; i < N; i++) for (let d = 0; d < D; d++) b.hp[i * D + d] = h[i * D + d] + sh(2)[d] * b.a1[i * D + d];
      // 交叉注意力（attn2：無前置正規化；q 來自影像側，k/v 來自文字側）
      b.q2 = linear(b.hp, N, D, B.a2_q_W, B.a2_q_b, D);
      b.k2 = linear(C.text, Lt, D, B.a2_k_W, B.a2_k_b, D);
      b.v2 = linear(C.text, Lt, D, B.a2_v_W, B.a2_v_b, D);
      b.A2 = attention(b.q2, N, b.k2, b.v2, Lt, H, hd);
      b.a2 = linear(b.A2, N, D, B.a2_o_W, B.a2_o_b, D);
      b.hpp = new Float64Array(N * D);
      for (let i = 0; i < N * D; i++) b.hpp[i] = b.hp[i] + b.a2[i];
      // FFN（norm2 無仿射 → 調變 → Linear → GELU(tanh) → Linear → 門控殘差）
      b.n3 = layerNormNoAffine(b.hpp, N, D, 1e-6);
      b.m3 = new Float64Array(N * D);
      for (let i = 0; i < N; i++) for (let d = 0; d < D; d++) b.m3[i * D + d] = b.n3[i * D + d] * (1 + sh(4)[d]) + sh(3)[d];
      b.u = linear(b.m3, N, D, B.ff1_W, B.ff1_b, 4 * D);
      b.g = geluTanh(b.u);
      b.f = linear(b.g, N, 4 * D, B.ff2_W, B.ff2_b, D);
      h = new Float64Array(N * D);
      for (let i = 0; i < N; i++) for (let d = 0; d < D; d++) h[i * D + d] = b.hpp[i * D + d] + sh(5)[d] * b.f[i * D + d];
      b.hOut = h;
      C.blocks.push(b);
    }
    // 5. 輸出：shift、scale＝scale_shift_table＋e；LayerNorm → 調變 → proj_out
    C.shiftO = new Float64Array(D); C.scaleO = new Float64Array(D);
    for (let d = 0; d < D; d++) { C.shiftO[d] = W.norm_out_sst[d] + C.e[d]; C.scaleO[d] = W.norm_out_sst[D + d] + C.e[d]; }
    C.hL = h;
    C.hn = layerNormNoAffine(h, N, D, 1e-6);
    C.mO = new Float64Array(N * D);
    for (let i = 0; i < N; i++) for (let d = 0; d < D; d++) C.mO[i * D + d] = C.hn[i * D + d] * (1 + C.scaleO[d]) + C.shiftO[d];
    const eps = linear(C.mO, N, D, W.proj_out_W, W.proj_out_b, pd);
    C.N = N; C.D = D; C.pd = pd; C.H = H; C.hd = hd; C.L = L; C.Lt = Lt;
    return { eps: eps, cache: C };
  }

  return { forward, linear, layerNormNoAffine, geluTanh, silu, attention, timestepSin256 };
}));
