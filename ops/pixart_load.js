'use strict';
// 載入器：diffusers（移植來源：huggingface/diffusers v0.35.2，PixArtTransformer2DModel，Apache-2.0）的 state_dict → ops/pixart_cpu.js 的參數。
// 鍵名就是 diffusers 的 state_dict 鍵名（例如 transformer_blocks.0.attn1.to_q.weight），不是自定的名稱；每個張量都檢查形狀，對不上就丟錯。
// 對應表（diffusers 鍵 → 參數）：
//   pos_embed.proj.weight［D,C,P,P］→ pe_W［D,pd］（重排：pd 的順序為 (ph·P＋pw)·C＋c，與 token 排列相同）
//   pos_embed.proj.bias → pe_b；pos_embed.pos_embed（非持久緩衝區，不在 state_dict 內）→ pos［N,D］
//   adaln_single.emb.timestep_embedder.linear_1／linear_2 → t_lin1_*／t_lin2_*
//   adaln_single.linear → ada_*（6D×D）
//   caption_projection.linear_1／linear_2 → cap_lin1_*／cap_lin2_*
//   text_emb.weight（本實驗的文字嵌入表，不屬於 diffusers 的 PixArt 轉換器）→ emb_table
//   scale_shift_table（2×D，輸出層）→ norm_out_sst；proj_out.weight／bias → proj_out_W／b
//   transformer_blocks.l.scale_shift_table → blocks[l].sst；attn1/attn2 的 to_q、to_k、to_v、to_out.0；ff.net.0.proj、ff.net.2
// 已知缺口：pos_embed.pos_embed 在 diffusers 是非持久緩衝區（由 get_2d_sincos_pos_embed 算出），本載入器要求呼叫端另外給它（目前來自 diffusers 的緩衝區）。
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.FaPixartLoad = factory();
}(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  // sd：{ 鍵名: { shape: [...], data: [...] } }；meta：{ D, heads, hd, L, C, P, N, pos? }
  function loadPixart(sd, meta) {
    const need = (k) => { if (!sd[k]) throw new Error('state_dict 缺少鍵：' + k); return sd[k]; };
    const arr = (k, shape) => {
      const e = need(k);
      if (shape && (e.shape.length !== shape.length || e.shape.some((v, i) => v !== shape[i]))) {
        throw new Error('形狀不符：' + k + ' 為 [' + e.shape + ']，預期 [' + shape + ']');
      }
      return Float64Array.from(e.data);
    };
    const D = meta.D, C = meta.C, P = meta.P, L = meta.L, pd = P * P * C, F = 4 * D;
    const W = { D: D, N: meta.N, pd: pd, heads: meta.heads, hd: meta.hd, L: L, C: C, P: P, vocab: meta.vocab || 13 };
    // patch 卷積權重 [D,C,P,P] → [D,pd]（pd 的順序 (ph·P＋pw)·C＋c）
    const pw = arr('pos_embed.proj.weight', [D, C, P, P]);
    const peW = new Float64Array(D * pd);
    for (let d = 0; d < D; d++) for (let c = 0; c < C; c++) for (let ph = 0; ph < P; ph++) for (let pw2 = 0; pw2 < P; pw2++) {
      peW[d * pd + (ph * P + pw2) * C + c] = pw[((d * C + c) * P + ph) * P + pw2];
    }
    W.pe_W = peW;
    W.pe_b = arr('pos_embed.proj.bias', [D]);
    // 位置表：非持久緩衝區，由呼叫端給（meta.pos，形狀 [N,D]）
    if (!meta.pos) throw new Error('缺少位置表 meta.pos（pos_embed.pos_embed 不在 state_dict 內）');
    W.pos = Float64Array.from(meta.pos);
    if (W.pos.length !== meta.N * D) throw new Error('位置表長度不符');
    W.t_lin1_W = arr('adaln_single.emb.timestep_embedder.linear_1.weight', [D, 256]);
    W.t_lin1_b = arr('adaln_single.emb.timestep_embedder.linear_1.bias', [D]);
    W.t_lin2_W = arr('adaln_single.emb.timestep_embedder.linear_2.weight', [D, D]);
    W.t_lin2_b = arr('adaln_single.emb.timestep_embedder.linear_2.bias', [D]);
    W.ada_W = arr('adaln_single.linear.weight', [6 * D, D]);
    W.ada_b = arr('adaln_single.linear.bias', [6 * D]);
    W.cap_lin1_W = arr('caption_projection.linear_1.weight', [D, D]);
    W.cap_lin1_b = arr('caption_projection.linear_1.bias', [D]);
    W.cap_lin2_W = arr('caption_projection.linear_2.weight', [D, D]);
    W.cap_lin2_b = arr('caption_projection.linear_2.bias', [D]);
    W.emb_table = arr('text_emb.weight', [meta.vocab || 13, D]);
    // 空 caption 的 null 嵌入（可選；本專案的偏離，見 ops/pixart_cpu.js）
    if (sd['text_null_emb']) W.null_emb = arr('text_null_emb', [D]);
    W.norm_out_sst = arr('scale_shift_table', [2, D]);
    W.proj_out_W = arr('proj_out.weight', [pd, D]);
    W.proj_out_b = arr('proj_out.bias', [pd]);
    W.blocks = [];
    for (let l = 0; l < L; l++) {
      const p = 'transformer_blocks.' + l + '.';
      const b = {};
      b.sst = arr(p + 'scale_shift_table', [6, D]);
      ['a1', 'a2'].forEach((tag, i) => {
        const a = 'attn' + (i + 1) + '.';
        b[tag + '_q_W'] = arr(p + a + 'to_q.weight', [D, D]); b[tag + '_q_b'] = arr(p + a + 'to_q.bias', [D]);
        b[tag + '_k_W'] = arr(p + a + 'to_k.weight', [D, D]); b[tag + '_k_b'] = arr(p + a + 'to_k.bias', [D]);
        b[tag + '_v_W'] = arr(p + a + 'to_v.weight', [D, D]); b[tag + '_v_b'] = arr(p + a + 'to_v.bias', [D]);
        b[tag + '_o_W'] = arr(p + a + 'to_out.0.weight', [D, D]); b[tag + '_o_b'] = arr(p + a + 'to_out.0.bias', [D]);
      });
      b.ff1_W = arr(p + 'ff.net.0.proj.weight', [F, D]); b.ff1_b = arr(p + 'ff.net.0.proj.bias', [F]);
      b.ff2_W = arr(p + 'ff.net.2.weight', [D, F]); b.ff2_b = arr(p + 'ff.net.2.bias', [D]);
      W.blocks.push(b);
    }
    return W;
  }

  // 反向載入（loadPixart 的逆）：W 或梯度物件 G → { diffusers 鍵名: { shape, data } }（與 diffusers state_dict 的排列相同）
  // 用來和 diffusers 的權重、梯度逐名比對。pos 不輸出（非持久緩衝區）。
  function unloadPixart(W) {
    const out = {};
    const put = (name, shape, data) => { out[name] = { shape: shape, data: Array.from(data) }; };
    const D = W.D, C = W.C, P = W.P, pd = P * P * C, F = 4 * D;
    // pe_W［D,pd］→ 卷積權重［D,C,P,P］
    const pe = new Float64Array(D * C * P * P);
    for (let d = 0; d < D; d++) for (let c = 0; c < C; c++) for (let ph = 0; ph < P; ph++) for (let pw = 0; pw < P; pw++) {
      pe[((d * C + c) * P + ph) * P + pw] = W.pe_W[d * pd + (ph * P + pw) * C + c];
    }
    put('pos_embed.proj.weight', [D, C, P, P], pe);
    put('pos_embed.proj.bias', [D], W.pe_b);
    put('adaln_single.emb.timestep_embedder.linear_1.weight', [D, 256], W.t_lin1_W);
    put('adaln_single.emb.timestep_embedder.linear_1.bias', [D], W.t_lin1_b);
    put('adaln_single.emb.timestep_embedder.linear_2.weight', [D, D], W.t_lin2_W);
    put('adaln_single.emb.timestep_embedder.linear_2.bias', [D], W.t_lin2_b);
    put('adaln_single.linear.weight', [6 * D, D], W.ada_W);
    put('adaln_single.linear.bias', [6 * D], W.ada_b);
    put('caption_projection.linear_1.weight', [D, D], W.cap_lin1_W);
    put('caption_projection.linear_1.bias', [D], W.cap_lin1_b);
    put('caption_projection.linear_2.weight', [D, D], W.cap_lin2_W);
    put('caption_projection.linear_2.bias', [D], W.cap_lin2_b);
    put('text_emb.weight', [W.vocab || 13, D], W.emb_table);
    if (W.null_emb) put('text_null_emb', [D], W.null_emb);
    put('scale_shift_table', [2, D], W.norm_out_sst);
    put('proj_out.weight', [pd, D], W.proj_out_W);
    put('proj_out.bias', [pd], W.proj_out_b);
    W.blocks.forEach((b, l) => {
      const p = 'transformer_blocks.' + l + '.';
      put(p + 'scale_shift_table', [6, D], b.sst);
      ['a1', 'a2'].forEach((tag, i) => {
        const a = 'attn' + (i + 1) + '.';
        put(p + a + 'to_q.weight', [D, D], b[tag + '_q_W']); put(p + a + 'to_q.bias', [D], b[tag + '_q_b']);
        put(p + a + 'to_k.weight', [D, D], b[tag + '_k_W']); put(p + a + 'to_k.bias', [D], b[tag + '_k_b']);
        put(p + a + 'to_v.weight', [D, D], b[tag + '_v_W']); put(p + a + 'to_v.bias', [D], b[tag + '_v_b']);
        put(p + a + 'to_out.0.weight', [D, D], b[tag + '_o_W']); put(p + a + 'to_out.0.bias', [D], b[tag + '_o_b']);
      });
      put(p + 'ff.net.0.proj.weight', [F, D], b.ff1_W); put(p + 'ff.net.0.proj.bias', [F], b.ff1_b);
      put(p + 'ff.net.2.weight', [D, F], b.ff2_W); put(p + 'ff.net.2.bias', [D], b.ff2_b);
    });
    return out;
  }

  return { loadPixart, unloadPixart };
}));
