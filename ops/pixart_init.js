'use strict';
// 移植自 diffusers v0.35.2 的 PixArtTransformer2DModel（Apache-2.0）：位置表與初始化。
// 來源與對應：
//   位置表  ↔ models/embeddings.py  get_2d_sincos_pos_embed（output_type＝"pt"）／get_2d_sincos_pos_embed_from_grid／get_1d_sincos_pos_embed_from_grid，
//             PatchEmbed 的呼叫參數：grid_size＝樣本邊長／patch，base_size＝grid_size，interpolation_scale＝max(sample_size//64, 1)（PixArtTransformer2DModel.__init__）。
//   初始化  ↔ PixArtTransformer2DModel.__init__：diffusers 的 PixArt 類別沒有自訂的 _init_weights，各層用 torch 的預設初始化：
//             nn.Linear／nn.Conv2d：權重與偏置都是 U(−1/√fan_in, 1/√fan_in)（kaiming_uniform_(a=√5) 與 bias 的 uniform(−1/√fan_in, 1/√fan_in)）；
//             scale_shift_table（輸出層 [2,D]、各區塊 [6,D]）：randn / √D。沒有 adaLN 零初始化（那是原作 PixArt-alpha 倉庫的 initialize_weights，不在 diffusers 的這個類別裡）。
// 與 diffusers 的差異（寫進 CHANGELOG 偏離清單）：
//   1. JS 無法位元相同重現 torch 的亂數，所以只保證「形狀與分布」一致；要逐元素一致時，由 python 端以種子產生權重再匯出載入（studio tests/fixtures 的 oracle）。
//   2. 文字嵌入表 text_emb.weight（位元組詞元，vocab 256）與 text_null_emb 不屬於 diffusers 的 PixArt 轉換器：N(0, 0.1²)。
// 輸出：{ sd, pos }：sd 為 diffusers state_dict 鍵名的 { shape, data }（可直接給 ops/pixart_load.js），pos 為 [N·D] 位置表（非持久緩衝區）。
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.FaPixartInit = factory();
}(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  const f32 = Math.fround;

  // 1D 正弦位置（get_1d_sincos_pos_embed_from_grid，flip_sin_to_cos＝false）：[sin | cos]，omega 為 float64
  function sincos1d(embedDim, pos) {
    const half = embedDim / 2, M = pos.length, out = new Float64Array(M * embedDim);
    for (let m = 0; m < M; m++) for (let i = 0; i < half; i++) {
      const omega = 1.0 / Math.pow(10000, i / half);
      const a = pos[m] * omega;
      out[m * embedDim + i] = Math.sin(a);
      out[m * embedDim + half + i] = Math.cos(a);
    }
    return out;
  }
  // get_2d_sincos_pos_embed（torch 路徑）：格點座標為 float32：arange(n)/(n/base)/interp。
  // diffusers 的 meshgrid「w 在前」：grid[0] 沿欄（x）變化、grid[1] 沿列（y）變化；前半維用 grid[0]（欄索引 px），後半維用 grid[1]（列索引 py）。token 順序 n＝py·gx＋px。
  function pos2dSincos(embedDim, gridH, gridW, baseSize, interpolationScale) {
    if (embedDim % 2 !== 0) throw new Error('embed_dim 必須是偶數');
    const s = interpolationScale == null ? 1 : interpolationScale;
    const gh = new Float64Array(gridH), gw = new Float64Array(gridW);
    for (let i = 0; i < gridH; i++) gh[i] = f32(f32(f32(i) / f32(gridH / baseSize)) / s);
    for (let i = 0; i < gridW; i++) gw[i] = f32(f32(f32(i) / f32(gridW / baseSize)) / s);
    const N = gridH * gridW, xs = new Float64Array(N), ys = new Float64Array(N);
    for (let py = 0; py < gridH; py++) for (let px = 0; px < gridW; px++) { xs[py * gridW + px] = gw[px]; ys[py * gridW + px] = gh[py]; }
    const eh = sincos1d(embedDim / 2, xs), ew = sincos1d(embedDim / 2, ys);
    const out = new Float64Array(N * embedDim), h = embedDim / 2;
    for (let n = 0; n < N; n++) for (let j = 0; j < h; j++) { out[n * embedDim + j] = eh[n * h + j]; out[n * embedDim + h + j] = ew[n * h + j]; }
    return out;
  }
  // PixArtTransformer2DModel 的位置表：sample_size＝邊長 H（方形），patch P，嵌入維 D
  function pixartPos(D, sampleSize, P) {
    const g = sampleSize / P, interp = Math.max(Math.floor(sampleSize / 64), 1);
    return pos2dSincos(D, g, g, g, interp);   // base_size＝height // patch_size
  }

  // 確定性亂數（mulberry32＋Box–Muller）
  function rngOf(seed) {
    let a = seed >>> 0;
    const u01 = () => { a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
    return {
      uniform(lo, hi) { return lo + (hi - lo) * u01(); },
      normal() { let u = 0; while (u === 0) u = u01(); const v = u01(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); },
    };
  }

  // 全部可訓練張量的名稱、形狀、初始化種類（鍵名同 diffusers state_dict）。kind：'lin'（U(±1/√fanIn)）、'sst'（randn/√D）、'emb'（N(0, 0.1²)）
  function specList(meta) {
    const D = meta.D, C = meta.C, P = meta.P, L = meta.L, pd = P * P * C, F = 4 * D, V = meta.vocab || 256;
    const sp = [];
    const lin = (n, out, inn, fan) => { sp.push({ n: n + '.weight', shape: [out, inn], kind: 'lin', fan: fan || inn }); sp.push({ n: n + '.bias', shape: [out], kind: 'lin', fan: fan || inn }); };
    sp.push({ n: 'pos_embed.proj.weight', shape: [D, C, P, P], kind: 'lin', fan: C * P * P });
    sp.push({ n: 'pos_embed.proj.bias', shape: [D], kind: 'lin', fan: C * P * P });
    lin('adaln_single.emb.timestep_embedder.linear_1', D, 256);
    lin('adaln_single.emb.timestep_embedder.linear_2', D, D);
    lin('adaln_single.linear', 6 * D, D);
    lin('caption_projection.linear_1', D, D);
    lin('caption_projection.linear_2', D, D);
    sp.push({ n: 'text_emb.weight', shape: [V, D], kind: 'emb' });
    sp.push({ n: 'text_null_emb', shape: [D], kind: 'emb' });
    sp.push({ n: 'scale_shift_table', shape: [2, D], kind: 'sst', fan: D });
    lin('proj_out', pd, D);
    for (let l = 0; l < L; l++) {
      const p = 'transformer_blocks.' + l + '.';
      sp.push({ n: p + 'scale_shift_table', shape: [6, D], kind: 'sst', fan: D });
      ['attn1', 'attn2'].forEach((a) => { ['to_q', 'to_k', 'to_v', 'to_out.0'].forEach((k) => lin(p + a + '.' + k, D, D)); });
      lin(p + 'ff.net.0.proj', F, D);
      lin(p + 'ff.net.2', D, F);
    }
    return sp;
  }

  // meta：{ D, heads, hd, L, C, P, N, vocab? }（與 loadPixart 的 meta 同）；sampleSize＝邊長 H。回傳 { sd, pos, spec }
  function initPixart(meta, sampleSize, seed) {
    const rng = rngOf(seed);
    const sd = {};
    const spec = specList(meta);
    spec.forEach((s) => {
      let n = 1; s.shape.forEach((v) => { n *= v; });
      const data = new Array(n);
      if (s.kind === 'lin') { const b = 1 / Math.sqrt(s.fan); for (let i = 0; i < n; i++) data[i] = rng.uniform(-b, b); }
      else if (s.kind === 'sst') { const sc = 1 / Math.sqrt(s.fan); for (let i = 0; i < n; i++) data[i] = rng.normal() * sc; }
      else { for (let i = 0; i < n; i++) data[i] = 0.1 * rng.normal(); }
      sd[s.n] = { shape: s.shape.slice(), data: data };
    });
    return { sd: sd, pos: pixartPos(meta.D, sampleSize, meta.P), spec: spec };
  }

  return { sincos1d, pos2dSincos, pixartPos, specList, initPixart, rngOf };
}));
