'use strict';
// 擴散轉換器（DiT，diffusers 的 DiTTransformer2DModel 小版本）的 CPU 前向，用 nn_extra.js 的運算組起來。
// 只為了 B 層對拍：逐層輸出要與 PyTorch／diffusers 一致。線性層目前是普通 JS 矩陣乘（不是 js-gpgpu 的 matmul）。
// 權重佈局與 torch 相同（Linear 為 [out, in]，Conv2d 為 [out, in, kh, kw]，列主序）。
// 介面：
//   ditForward(W, cfg, x, t, labels) → { patch_pos, cond, block0, block1, ..., out }
//     W：權重字典（名稱同 state_dict，值為 Float32Array；另有 "pos_embed.pos_embed"）
//     cfg：{ num_heads, head_dim, num_layers, in_channels, out_channels, patch, H, W, num_classes, eps_norm, eps_out }
//     x：B×C×H×W（Float32Array，CHW 逐樣本）；t：長度 B 的時間步；labels：長度 B 的類別
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory(require('./nn_extra.js'));
  else root.FaDitCpu = factory(root.FaNnExtra);
}(typeof self !== 'undefined' ? self : this, function (NX) {
  'use strict';

  // y[r, o] = Σ_i x[r, i] W[o, i] + b[o]（W 為 [out, in]）
  function linear(x, R, Din, W, b, Dout) {
    const y = new Float32Array(R * Dout);
    for (let r = 0; r < R; r++) {
      for (let o = 0; o < Dout; o++) {
        let acc = b ? b[o] : 0;
        const wo = o * Din;
        const xo = r * Din;
        for (let i = 0; i < Din; i++) acc += x[xo + i] * W[wo + i];
        y[r * Dout + o] = acc;
      }
    }
    return y;
  }

  function silu(x) {
    const y = new Float32Array(x.length);
    for (let i = 0; i < x.length; i++) y[i] = x[i] / (1 + Math.exp(-x[i]));
    return y;
  }

  // 分組 chunk：把 R×(k·D) 切成 k 個 R×D（與 torch.chunk(dim=1) 相同）
  function chunkCols(x, R, k, D) {
    const out = [];
    for (let j = 0; j < k; j++) {
      const y = new Float32Array(R * D);
      for (let r = 0; r < R; r++) for (let d = 0; d < D; d++) y[r * D + d] = x[r * k * D + j * D + d];
      out.push(y);
    }
    return out;
  }

  // 每個樣本的條件向量 c[b, :] 逐 token 廣播：y[b, n, d] = x[b, n, d] * s[b, d] + sh[b, d]（modulate）
  function modulate(x, B, N, D, shift, scale) {
    const y = new Float32Array(B * N * D);
    for (let b = 0; b < B; b++) for (let n = 0; n < N; n++) for (let d = 0; d < D; d++) {
      y[(b * N + n) * D + d] = x[(b * N + n) * D + d] * (1 + scale[b * D + d]) + shift[b * D + d];
    }
    return y;
  }

  // 逐 token 的門控殘差：x += gate[b, :] * y
  function gatedAdd(x, y, B, N, D, gate) {
    const out = new Float32Array(x.length);
    for (let b = 0; b < B; b++) for (let n = 0; n < N; n++) for (let d = 0; d < D; d++) {
      const i = (b * N + n) * D + d;
      out[i] = x[i] + gate[b * D + d] * y[i];
    }
    return out;
  }

  // 條件嵌入：TimestepEmbedding（256 → D 的 linear_1、SiLU、linear_2）＋ 類別嵌入（embedding_table 的列）
  function condEmbed(W, prefix, t, labels, B, D) {
    const sin = NX.timestepSinRef(t, 256, true, 1);
    const h1 = linear(sin, B, 256, W[prefix + 'timestep_embedder.linear_1.weight'], W[prefix + 'timestep_embedder.linear_1.bias'], D);
    const h2 = linear(silu(h1), B, D, W[prefix + 'timestep_embedder.linear_2.weight'], W[prefix + 'timestep_embedder.linear_2.bias'], D);
    const table = W[prefix + 'class_embedder.embedding_table.weight'];
    const out = new Float32Array(B * D);
    for (let b = 0; b < B; b++) for (let d = 0; d < D; d++) out[b * D + d] = h2[b * D + d] + table[labels[b] * D + d];
    return out;
  }

  // AdaLayerNormZero：linear(silu(cond)) → 六段；x_norm = LN(x)（無仿射，eps＝1e-6）* (1 + scale_msa) + shift_msa
  function adaLayerNormZero(W, prefix, x, cond, B, N, D) {
    const e = linear(silu(cond), B, D, W[prefix + 'norm1.linear.weight'], W[prefix + 'norm1.linear.bias'], 6 * D);
    const [shiftMsa, scaleMsa, gateMsa, shiftMlp, scaleMlp, gateMlp] = chunkCols(e, B, 6, D);
    const ln = NX.layerNormNoAffineRef(x, B * N, D, 1e-6);
    return { xn: modulate(ln, B, N, D, shiftMsa, scaleMsa), gateMsa, shiftMlp, scaleMlp, gateMlp };
  }

  // 非因果多頭注意力：q、k、v 線性層（有偏置）→ 多頭 → 輸出線性層（to_out.0）
  function attention(W, prefix, xn, B, N, D, H, hd) {
    const out = new Float32Array(B * N * D);
    for (let b = 0; b < B; b++) {
      const xs = xn.subarray(b * N * D, (b + 1) * N * D);
      const q = linear(xs, N, D, W[prefix + 'attn1.to_q.weight'], W[prefix + 'attn1.to_q.bias'], D);
      const k = linear(xs, N, D, W[prefix + 'attn1.to_k.weight'], W[prefix + 'attn1.to_k.bias'], D);
      const v = linear(xs, N, D, W[prefix + 'attn1.to_v.weight'], W[prefix + 'attn1.to_v.bias'], D);
      const a = NX.mhaNoncausalRef(q, k, v, N, H, hd);
      const o = linear(a, N, D, W[prefix + 'attn1.to_out.0.weight'], W[prefix + 'attn1.to_out.0.bias'], D);
      out.set(o, b * N * D);
    }
    return out;
  }

  // 前饋：linear(D→4D)（ff.net.0.proj）→ GELU tanh → linear(4D→D)（ff.net.2）
  function feedForward(W, prefix, xn, R, D) {
    const h = linear(xn, R, D, W[prefix + 'ff.net.0.proj.weight'], W[prefix + 'ff.net.0.proj.bias'], 4 * D);
    const g = NX.geluTanhRef(h);
    return linear(g, R, 4 * D, W[prefix + 'ff.net.2.weight'], W[prefix + 'ff.net.2.bias'], D);
  }

  function block(W, cfg, l, x, t, labels, B, N, D) {
    const prefix = 'transformer_blocks.' + l + '.';
    const H = cfg.num_heads, hd = cfg.head_dim;
    const condL = condEmbed(W, prefix + 'norm1.emb.', t, labels, B, D);
    const a = adaLayerNormZero(W, prefix, x, condL, B, N, D);
    const attnOut = attention(W, prefix, a.xn, B, N, D, H, hd);
    let h = gatedAdd(x, attnOut, B, N, D, a.gateMsa);
    // norm2：LayerNorm 無仿射、eps＝norm_eps（1e-5），再接 scale_mlp／shift_mlp
    const ln2 = NX.layerNormNoAffineRef(h, B * N, D, cfg.eps_norm);
    const xn2 = modulate(ln2, B, N, D, a.shiftMlp, a.scaleMlp);
    const ff = feedForward(W, prefix, xn2, B * N, D);
    h = gatedAdd(h, ff, B, N, D, a.gateMlp);
    return h;
  }

  function unpatchify(tok, B, cfg) {
    // tok：B×(h·w)×(p·p·C)，每個 token 的向量排列為 (ph, pw, c)（與 diffusers 的 einsum nhwpqc->nchpwq 相同）
    const p = cfg.patch, C = cfg.out_channels, hh = cfg.H / p, ww = cfg.W / p;
    const out = new Float32Array(B * C * cfg.H * cfg.W);
    for (let b = 0; b < B; b++) for (let py = 0; py < hh; py++) for (let px = 0; px < ww; px++) {
      const tokIdx = py * ww + px;
      for (let ph = 0; ph < p; ph++) for (let pw = 0; pw < p; pw++) for (let c = 0; c < C; c++) {
        const v = tok[(b * hh * ww + tokIdx) * (p * p * C) + (ph * p + pw) * C + c];
        out[(b * C + c) * cfg.H * cfg.W + (py * p + ph) * cfg.W + (px * p + pw)] = v;
      }
    }
    return out;
  }

  function ditForward(W, cfg, x, t, labels) {
    const B = t.length, p = cfg.patch, C = cfg.in_channels, D = cfg.num_heads * cfg.head_dim;
    const hh = cfg.H / p, ww = cfg.W / p, N = hh * ww;
    const acts = {};
    // 1. PatchEmbed：Conv2d（kernel＝stride＝p）→ 展平成 N×D → 加上固定的 2D 正弦位置表
    const cw = W['pos_embed.proj.weight'], cb = W['pos_embed.proj.bias'], pos = W['pos_embed.pos_embed'];
    const tok = new Float32Array(B * N * D);
    for (let b = 0; b < B; b++) for (let py = 0; py < hh; py++) for (let px = 0; px < ww; px++) {
      const n = py * ww + px;
      for (let o = 0; o < D; o++) {
        let acc = cb[o];
        for (let c = 0; c < C; c++) for (let ky = 0; ky < p; ky++) for (let kx = 0; kx < p; kx++) {
          const xi = ((b * C + c) * cfg.H + (py * p + ky)) * cfg.W + (px * p + kx);
          acc += x[xi] * cw[((o * C + c) * p + ky) * p + kx];
        }
        tok[(b * N + n) * D + o] = acc + pos[n * D + o];
      }
    }
    acts.patch_pos = tok;
    // 2. 每層的條件嵌入（各層有各自的 norm1.emb 權重）；最後的輸出層用第 0 層的條件（與 diffusers 相同）
    let h = tok;
    for (let l = 0; l < cfg.num_layers; l++) {
      if (l === 0) acts.cond = condEmbed(W, 'transformer_blocks.0.norm1.emb.', t, labels, B, D);
      h = block(W, cfg, l, h, t, labels, B, N, D);
      acts['block' + l] = h;
    }
    // 3. 輸出：proj_out_1(silu(cond0)) 切成 shift、scale → LN（無仿射，eps＝1e-6）→ modulate → proj_out_2 → unpatchify
    const c0 = acts.cond;
    const e = linear(silu(c0), B, D, W['proj_out_1.weight'], W['proj_out_1.bias'], 2 * D);
    const [shift, scale] = chunkCols(e, B, 2, D);
    const lnOut = NX.layerNormNoAffineRef(h, B * N, D, cfg.eps_out);
    const xo = modulate(lnOut, B, N, D, shift, scale);
    const tokOut = linear(xo, B * N, D, W['proj_out_2.weight'], W['proj_out_2.bias'], p * p * cfg.out_channels);
    acts.out = unpatchify(tokOut, B, cfg);
    return acts;
  }

  return { ditForward };
}));
