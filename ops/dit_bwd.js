'use strict';
// DiT 前向（帶快取）與反向傳播，全部 Float64。計算圖與 diffusers 的 DiTTransformer2DModel 相同（見 ops/dit_cpu.js 與 tools/gen_dit_layerB_fixture.py）。
// 運算的反向取自 ops/nn_bwd.js，前向取自 ops/nn_extra.js 的同式（這裡用 Float64 版本，避免 float32 有限差分誤差）。
// 介面：
//   ditForward64(W, cfg, x, t, labels) → { out, cache }
//   ditBackward64(W, cfg, cache, dOut) → { params: { 名稱: Float64Array }, dx }
//   lossAndGrads(W, cfg, noisy, t, labels, eps) → { loss, grads }   loss＝MSE(model(noisy), eps)
//   W：{ 名稱: Float64Array }（與 state_dict 同名；另有 "pos_embed.pos_embed" 固定位置表）
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory(require('./nn_bwd.js'));
  else root.FaDitBwd = factory(root.FaNnBwd);
}(typeof self !== 'undefined' ? self : this, function (NB) {
  'use strict';

  function linear(x, R, Din, Wt, b, Dout) {
    const y = new Float64Array(R * Dout);
    for (let r = 0; r < R; r++) for (let o = 0; o < Dout; o++) {
      let acc = b[o];
      for (let i = 0; i < Din; i++) acc += x[r * Din + i] * Wt[o * Din + i];
      y[r * Dout + o] = acc;
    }
    return y;
  }
  function silu(x) { const y = new Float64Array(x.length); for (let i = 0; i < x.length; i++) y[i] = x[i] / (1 + Math.exp(-x[i])); return y; }
  function gelu(x) { const y = new Float64Array(x.length); const c = Math.sqrt(2 / Math.PI); for (let i = 0; i < x.length; i++) { const v = x[i]; y[i] = 0.5 * v * (1 + Math.tanh(c * (v + 0.044715 * v * v * v))); } return y; }
  function ln(x, T, D, eps) { const y = new Float64Array(T * D); for (let t = 0; t < T; t++) { let m = 0; for (let i = 0; i < D; i++) m += x[t * D + i]; m /= D; let v = 0; for (let i = 0; i < D; i++) { const d = x[t * D + i] - m; v += d * d; } v /= D; const inv = 1 / Math.sqrt(v + eps); for (let i = 0; i < D; i++) y[t * D + i] = (x[t * D + i] - m) * inv; } return y; }
  function modulate(xh, B, N, D, s, sh) { const y = new Float64Array(B * N * D); for (let b = 0; b < B; b++) for (let n = 0; n < N; n++) for (let d = 0; d < D; d++) { const i = (b * N + n) * D + d; y[i] = xh[i] * (1 + s[b * D + d]) + sh[b * D + d]; } return y; }
  function gatedAdd(x, y, B, N, D, g) { const out = new Float64Array(x.length); for (let b = 0; b < B; b++) for (let n = 0; n < N; n++) for (let d = 0; d < D; d++) { const i = (b * N + n) * D + d; out[i] = x[i] + g[b * D + d] * y[i]; } return out; }
  function chunk(e, B, k, D) { const out = []; for (let j = 0; j < k; j++) { const y = new Float64Array(B * D); for (let b = 0; b < B; b++) for (let d = 0; d < D; d++) y[b * D + d] = e[b * k * D + j * D + d]; out.push(y); } return out; }
  function sinEmb(t, dim) {
    const B = t.length, half = dim / 2, out = new Float64Array(B * dim);
    for (let b = 0; b < B; b++) for (let i = 0; i < half; i++) {
      const f = Math.exp(-Math.log(10000) * i / (half - 1));
      const a = t[b] * f;
      out[b * dim + i] = Math.cos(a);          // flip_sin_to_cos：cos 在前
      out[b * dim + half + i] = Math.sin(a);
    }
    return out;
  }

  // ---- 條件嵌入（每層有自己的 norm1.emb）----
  function condFwd(W, prefix, t, labels, B, D) {
    const s = sinEmb(t, 256);
    const h1 = linear(s, B, 256, W[prefix + 'timestep_embedder.linear_1.weight'], W[prefix + 'timestep_embedder.linear_1.bias'], D);
    const a1 = silu(h1);
    const h2 = linear(a1, B, D, W[prefix + 'timestep_embedder.linear_2.weight'], W[prefix + 'timestep_embedder.linear_2.bias'], D);
    const tab = W[prefix + 'class_embedder.embedding_table.weight'];
    const cond = new Float64Array(B * D);
    for (let b = 0; b < B; b++) for (let d = 0; d < D; d++) cond[b * D + d] = h2[b * D + d] + tab[labels[b] * D + d];
    return { s, h1, a1, h2, cond };
  }

  function forwardCache(W, cfg, x, t, labels) {
    const B = t.length, p = cfg.patch, C = cfg.in_channels, Cout = cfg.out_channels, D = cfg.num_heads * cfg.head_dim, H = cfg.num_heads, hd = cfg.head_dim;
    const hh = cfg.H / p, ww = cfg.W / p, N = hh * ww, BN = B * N;
    const cache = { B, N, D, H, hd, t, labels, blocks: [], cfg };
    // 1. patch 嵌入：P[b,n,k]，k＝(c·p＋ky)·p＋kx；tok＝P·cwᵀ＋cb＋pos
    const pdIn = C * p * p;
    const P = new Float64Array(BN * pdIn);
    for (let b = 0; b < B; b++) for (let py = 0; py < hh; py++) for (let px = 0; px < ww; px++) {
      const n = py * ww + px;
      for (let c = 0; c < C; c++) for (let ky = 0; ky < p; ky++) for (let kx = 0; kx < p; kx++) {
        P[(b * N + n) * pdIn + (c * p + ky) * p + kx] = x[((b * C + c) * cfg.H + (py * p + ky)) * cfg.W + (px * p + kx)];
      }
    }
    const cw = W['pos_embed.proj.weight'], cb = W['pos_embed.proj.bias'], pos = W['pos_embed.pos_embed'];
    let h = linear(P, BN, pdIn, cw, cb, D);
    for (let b = 0; b < B; b++) for (let n = 0; n < N; n++) for (let d = 0; d < D; d++) h[(b * N + n) * D + d] += pos[n * D + d];
    cache.P = P; cache.pdIn = pdIn;
    // 2. 區塊
    for (let l = 0; l < cfg.num_layers; l++) {
      const pre = 'transformer_blocks.' + l + '.';
      const bc = { xin: h };
      const cd = condFwd(W, pre + 'norm1.emb.', t, labels, B, D);
      bc.cond = cd;
      const e = linear(silu(cd.cond), B, D, W[pre + 'norm1.linear.weight'], W[pre + 'norm1.linear.bias'], 6 * D);
      const [shMsa, scMsa, gMsa, shMlp, scMlp, gMlp] = chunk(e, B, 6, D);
      Object.assign(bc, { shMsa, scMsa, gMsa, shMlp, scMlp, gMlp });
      bc.ln1 = ln(h, BN, D, 1e-6);
      bc.xn1 = modulate(bc.ln1, B, N, D, scMsa, shMsa);
      const q = linear(bc.xn1, BN, D, W[pre + 'attn1.to_q.weight'], W[pre + 'attn1.to_q.bias'], D);
      const k = linear(bc.xn1, BN, D, W[pre + 'attn1.to_k.weight'], W[pre + 'attn1.to_k.bias'], D);
      const v = linear(bc.xn1, BN, D, W[pre + 'attn1.to_v.weight'], W[pre + 'attn1.to_v.bias'], D);
      bc.q = q; bc.k = k; bc.v = v;
      const att = new Float64Array(BN * D);
      for (let b = 0; b < B; b++) {
        const sl = (a) => a.subarray(b * N * D, (b + 1) * N * D);
        att.set(mhaFwd(sl(q), sl(k), sl(v), N, H, hd), b * N * D);
      }
      bc.att = att;
      const o = linear(att, BN, D, W[pre + 'attn1.to_out.0.weight'], W[pre + 'attn1.to_out.0.bias'], D);
      const h1r = gatedAdd(h, o, B, N, D, gMsa);
      bc.h1r = h1r;
      bc.ln2 = ln(h1r, BN, D, cfg.eps_norm);
      bc.xn2 = modulate(bc.ln2, B, N, D, scMlp, shMlp);
      const f1 = linear(bc.xn2, BN, D, W[pre + 'ff.net.0.proj.weight'], W[pre + 'ff.net.0.proj.bias'], 4 * D);
      const g = gelu(f1);
      const f2 = linear(g, BN, 4 * D, W[pre + 'ff.net.2.weight'], W[pre + 'ff.net.2.bias'], D);
      bc.f1 = f1; bc.g = g; bc.f2 = f2;
      h = gatedAdd(h1r, f2, B, N, D, gMlp);
      cache.blocks.push(bc);
    }
    // 3. 輸出
    const c0 = cache.blocks[0].cond.cond;
    const e2 = linear(silu(c0), B, D, W['proj_out_1.weight'], W['proj_out_1.bias'], 2 * D);
    const [shF, scF] = chunk(e2, B, 2, D);
    const lnF = ln(h, BN, D, cfg.eps_out);
    const xnF = modulate(lnF, B, N, D, scF, shF);
    const tokOut = linear(xnF, BN, D, W['proj_out_2.weight'], W['proj_out_2.bias'], p * p * Cout);
    const out = new Float64Array(B * Cout * cfg.H * cfg.W);
    for (let b = 0; b < B; b++) for (let py = 0; py < hh; py++) for (let px = 0; px < ww; px++) {
      const n = py * ww + px;
      for (let ph = 0; ph < p; ph++) for (let pw = 0; pw < p; pw++) for (let c = 0; c < Cout; c++) {
        out[((b * Cout + c) * cfg.H + (py * p + ph)) * cfg.W + (px * p + pw)] = tokOut[(b * N + n) * (p * p * Cout) + (ph * p + pw) * Cout + c];
      }
    }
    Object.assign(cache, { hL: h, lnF, xnF, shF, scF, e2, c0, out });
    return { out, cache };
  }

  function mhaFwd(q, k, v, T, H, hd) {
    const D = H * hd, out = new Float64Array(T * D), sc = 1 / Math.sqrt(hd), s = new Float64Array(T);
    for (let h = 0; h < H; h++) {
      const off = h * hd;
      for (let i = 0; i < T; i++) {
        let mx = -Infinity;
        for (let j = 0; j < T; j++) { let dot = 0; for (let d = 0; d < hd; d++) dot += q[i * D + off + d] * k[j * D + off + d]; s[j] = dot * sc; if (s[j] > mx) mx = s[j]; }
        let z = 0; for (let j = 0; j < T; j++) { s[j] = Math.exp(s[j] - mx); z += s[j]; }
        for (let d = 0; d < hd; d++) { let acc = 0; for (let j = 0; j < T; j++) acc += (s[j] / z) * v[j * D + off + d]; out[i * D + off + d] = acc; }
      }
    }
    return out;
  }

  function forwardOnly(W, cfg, x, t, labels) { return forwardCache(W, cfg, x, t, labels).out; }

  function ditBackward64(W, cfg, cache, dOut) {
    const B = cache.B, N = cache.N, D = cache.D, H = cache.H, hd = cache.hd, BN = B * N, p = cfg.patch, C = cfg.in_channels, Cout = cfg.out_channels;
    const hh = cfg.H / p, ww = cfg.W / p;
    const G = {};
    const acc = (name, arr) => { if (!G[name]) G[name] = new Float64Array(arr.length); const g = G[name]; for (let i = 0; i < arr.length; i++) g[i] += arr[i]; };
    // dOut（B×Cout×H×W）→ dTok（BN×p²·Cout），unpatchify 的逆
    const dTok = new Float64Array(BN * p * p * Cout);
    for (let b = 0; b < B; b++) for (let py = 0; py < hh; py++) for (let px = 0; px < ww; px++) {
      const n = py * ww + px;
      for (let ph = 0; ph < p; ph++) for (let pw = 0; pw < p; pw++) for (let c = 0; c < Cout; c++) {
        dTok[(b * N + n) * (p * p * Cout) + (ph * p + pw) * Cout + c] = dOut[((b * Cout + c) * cfg.H + (py * p + ph)) * cfg.W + (px * p + pw)];
      }
    }
    // proj_out_2
    const r2 = NB.linearBwd(dTok, cache.xnF, W['proj_out_2.weight'], BN, D, p * p * Cout);
    acc('proj_out_2.weight', r2.dW); acc('proj_out_2.bias', r2.db);
    const mF = NB.modulateBwd(r2.dx, cache.lnF, cache.scF, cache.shF, B, N, D);
    let dh = NB.layerNormNoAffineBwd(mF.dxh, cache.hL, BN, D, cfg.eps_out);
    // proj_out_1：e2 = [shF | scF]
    const de2 = new Float64Array(B * 2 * D);
    for (let b = 0; b < B; b++) for (let d = 0; d < D; d++) { de2[b * 2 * D + d] = mF.dsh[b * D + d]; de2[b * 2 * D + D + d] = mF.ds[b * D + d]; }
    const r1 = NB.linearBwd(de2, silu(cache.c0), W['proj_out_1.weight'], B, D, 2 * D);
    acc('proj_out_1.weight', r1.dW); acc('proj_out_1.bias', r1.db);
    let dCond0 = NB.siluBwd(r1.dx, cache.c0);   // 來自輸出層的條件梯度，加到第 0 層條件上

    for (let l = cfg.num_layers - 1; l >= 0; l--) {
      const bc = cache.blocks[l], pre = 'transformer_blocks.' + l + '.';
      // 門控 MLP 殘差：h2r＝h1r＋gMlp·f2
      const dgMlp = new Float64Array(B * D), df2 = new Float64Array(BN * D);
      for (let b = 0; b < B; b++) for (let n = 0; n < N; n++) for (let d = 0; d < D; d++) {
        const i = (b * N + n) * D + d;
        df2[i] = dh[i] * bc.gMlp[b * D + d];
        dgMlp[b * D + d] += dh[i] * bc.f2[i];
      }
      const rf2 = NB.linearBwd(df2, bc.g, W[pre + 'ff.net.2.weight'], BN, 4 * D, D);
      acc(pre + 'ff.net.2.weight', rf2.dW); acc(pre + 'ff.net.2.bias', rf2.db);
      const df1 = NB.geluTanhBwd(rf2.dx, bc.f1);
      const rf1 = NB.linearBwd(df1, bc.xn2, W[pre + 'ff.net.0.proj.weight'], BN, D, 4 * D);
      acc(pre + 'ff.net.0.proj.weight', rf1.dW); acc(pre + 'ff.net.0.proj.bias', rf1.db);
      const m2 = NB.modulateBwd(rf1.dx, bc.ln2, bc.scMlp, bc.shMlp, B, N, D);
      const dh1r = NB.layerNormNoAffineBwd(m2.dxh, bc.h1r, BN, D, cfg.eps_norm);
      for (let i = 0; i < dh1r.length; i++) dh1r[i] += dh[i];   // 殘差
      // 門控 MSA 殘差：h1r＝xin＋gMsa·o
      const dgMsa = new Float64Array(B * D), dO = new Float64Array(BN * D);
      for (let b = 0; b < B; b++) for (let n = 0; n < N; n++) for (let d = 0; d < D; d++) {
        const i = (b * N + n) * D + d;
        dO[i] = dh1r[i] * bc.gMsa[b * D + d];
      }
      // dgMsa 需要 o＝linear(att)，由快取的 att 重算
      const oFwd = linear(bc.att, BN, D, W[pre + 'attn1.to_out.0.weight'], W[pre + 'attn1.to_out.0.bias'], D);
      for (let b = 0; b < B; b++) for (let n = 0; n < N; n++) for (let d = 0; d < D; d++) {
        const i = (b * N + n) * D + d;
        dgMsa[b * D + d] += dh1r[i] * oFwd[i];
      }
      const ro = NB.linearBwd(dO, bc.att, W[pre + 'attn1.to_out.0.weight'], BN, D, D);
      acc(pre + 'attn1.to_out.0.weight', ro.dW); acc(pre + 'attn1.to_out.0.bias', ro.db);
      // 注意力反向（逐樣本）
      const dq = new Float64Array(BN * D), dk = new Float64Array(BN * D), dv = new Float64Array(BN * D);
      for (let b = 0; b < B; b++) {
        const sl = (a) => a.subarray(b * N * D, (b + 1) * N * D);
        const g3 = NB.mhaNoncausalBwd(ro.dx.subarray(b * N * D, (b + 1) * N * D), sl(bc.q), sl(bc.k), sl(bc.v), N, H, hd);
        dq.set(g3.dq, b * N * D); dk.set(g3.dk, b * N * D); dv.set(g3.dv, b * N * D);
      }
      const xn1Grad = new Float64Array(BN * D);
      for (const [nm, dd] of [['attn1.to_q', dq], ['attn1.to_k', dk], ['attn1.to_v', dv]]) {
        const r = NB.linearBwd(dd, bc.xn1, W[pre + nm + '.weight'], BN, D, D);
        acc(pre + nm + '.weight', r.dW); acc(pre + nm + '.bias', r.db);
        for (let i = 0; i < xn1Grad.length; i++) xn1Grad[i] += r.dx[i];
      }
      const m1 = NB.modulateBwd(xn1Grad, bc.ln1, bc.scMsa, bc.shMsa, B, N, D);
      const dxin = NB.layerNormNoAffineBwd(m1.dxh, bc.xin, BN, D, 1e-6);
      for (let i = 0; i < dxin.length; i++) dxin[i] += dh1r[i];   // 殘差
      // norm1 的 linear：e＝linear(silu(cond))，六段順序 shMsa, scMsa, gMsa, shMlp, scMlp, gMlp
      const de = new Float64Array(B * 6 * D);
      const parts = [m1.dsh, m1.ds, dgMsa, m2.dsh, m2.ds, dgMlp];
      for (let b = 0; b < B; b++) for (let j = 0; j < 6; j++) for (let d = 0; d < D; d++) de[b * 6 * D + j * D + d] = parts[j][b * D + d];
      const rn = NB.linearBwd(de, silu(bc.cond.cond), W[pre + 'norm1.linear.weight'], B, D, 6 * D);
      acc(pre + 'norm1.linear.weight', rn.dW); acc(pre + 'norm1.linear.bias', rn.db);
      let dcond = NB.siluBwd(rn.dx, bc.cond.cond);
      if (l === 0) for (let i = 0; i < dcond.length; i++) dcond[i] += dCond0[i];
      // cond ＝ h2 ＋ table[labels]
      const cdp = pre + 'norm1.emb.';
      const dtab = new Float64Array(W[cdp + 'class_embedder.embedding_table.weight'].length);
      for (let b = 0; b < B; b++) for (let d = 0; d < D; d++) dtab[cache.labels[b] * D + d] += dcond[b * D + d];
      acc(cdp + 'class_embedder.embedding_table.weight', dtab);
      const r2e = NB.linearBwd(dcond, bc.cond.a1, W[cdp + 'timestep_embedder.linear_2.weight'], B, D, D);
      acc(cdp + 'timestep_embedder.linear_2.weight', r2e.dW); acc(cdp + 'timestep_embedder.linear_2.bias', r2e.db);
      const dh1e = NB.siluBwd(r2e.dx, bc.cond.h1);
      const r1e = NB.linearBwd(dh1e, bc.cond.s, W[cdp + 'timestep_embedder.linear_1.weight'], B, 256, D);
      acc(cdp + 'timestep_embedder.linear_1.weight', r1e.dW); acc(cdp + 'timestep_embedder.linear_1.bias', r1e.db);
      dh = dxin;
    }
    // patch 嵌入反向：tok＝P·cwᵀ＋cb＋pos
    const dtok = dh;
    const pdIn = cache.pdIn, P = cache.P;
    const dcw = new Float64Array(D * pdIn), dcb = new Float64Array(D), dP = new Float64Array(BN * pdIn);
    const cw = W['pos_embed.proj.weight'];
    for (let r = 0; r < BN; r++) for (let o = 0; o < D; o++) {
      const g = dtok[r * D + o];
      dcb[o] += g;
      for (let k = 0; k < pdIn; k++) { dcw[o * pdIn + k] += g * P[r * pdIn + k]; dP[r * pdIn + k] += g * cw[o * pdIn + k]; }
    }
    acc('pos_embed.proj.weight', dcw); acc('pos_embed.proj.bias', dcb);
    const dx = new Float64Array(B * C * cfg.H * cfg.W);
    for (let b = 0; b < B; b++) for (let py = 0; py < hh; py++) for (let px = 0; px < ww; px++) {
      const n = py * ww + px;
      for (let c = 0; c < C; c++) for (let ky = 0; ky < p; ky++) for (let kx = 0; kx < p; kx++) {
        dx[((b * C + c) * cfg.H + (py * p + ky)) * cfg.W + (px * p + kx)] = dP[(b * N + n) * pdIn + (c * p + ky) * p + kx];
      }
    }
    return { params: G, dx };
  }

  function lossAndGrads(W, cfg, noisy, t, labels, eps) {
    const { out, cache } = forwardCache(W, cfg, noisy, t, labels);
    let loss = 0;
    const dOut = new Float64Array(out.length);
    const n = out.length;
    for (let i = 0; i < n; i++) { const d = out[i] - eps[i]; loss += d * d; dOut[i] = 2 * d / n; }
    loss /= n;
    const bw = ditBackward64(W, cfg, cache, dOut);
    return { loss, grads: bw.params, dx: bw.dx };
  }

  return { forwardCache, forwardOnly, ditBackward64, lossAndGrads, mhaFwd };
}));
