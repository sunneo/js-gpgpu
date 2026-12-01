'use strict';
// PixArt 移植的反向（手推，逐運算對應 diffusers 前向在 PyTorch autograd 下的梯度）。移植自 diffusers v0.35.2（Apache-2.0）。
// 對應的前向與快取見 ops/pixart_cpu.js（forward 回傳的 cache）。結構與 W 相同的梯度物件 G 由 zerosLike(W) 建立；backward 累加到 G。
// 每個函式的對應（diffusers 模組與函式）：
//   linBwd        ↔ nn.Linear 的 autograd（dX＝dY·W，dW＝dYᵀ·X，db＝Σ dY）
//   lnBwd         ↔ nn.LayerNorm(elementwise_affine=False) 的 autograd（有偏變異數）
//   geluBwd       ↔ nn.GELU(approximate="tanh") 的 autograd
//   siluBwd       ↔ nn.SiLU 的 autograd
//   attnBwd       ↔ AttnProcessor2_0（scaled_dot_product_attention）的 autograd，非因果，縮放 1/√hd
//   backward      ↔ PixArtTransformer2DModel.forward ＋ BasicTransformerBlock.forward（ada_norm_single）的 autograd
// 損失與目標由呼叫端決定（ops/pixart_train.js）：dEps 為 ∂L/∂ε。
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory(require('./pixart_cpu.js'));
  else root.FaPixartGrad = factory(root.FaPixartCpu);
}(typeof self !== 'undefined' ? self : this, function (PX) {
  'use strict';

  // Y = X·Wᵀ + b 的反向。X：R×Din，W：Dout×Din，dY：R×Dout。
  function linBwd(dY, R, Dout, X, Din, W) {
    const dX = new Float64Array(R * Din), dW = new Float64Array(Dout * Din), db = new Float64Array(Dout);
    for (let r = 0; r < R; r++) for (let o = 0; o < Dout; o++) {
      const g = dY[r * Dout + o];
      if (g === 0) continue;
      db[o] += g;
      for (let i = 0; i < Din; i++) {
        dX[r * Din + i] += g * W[o * Din + i];
        dW[o * Din + i] += g * X[r * Din + i];
      }
    }
    return { dX: dX, dW: dW, db: db };
  }

  // 無仿射 LayerNorm 反向：y＝(x−μ)·inv，dx＝inv·(dy − mean(dy) − y·mean(dy·y))（T 列，每列 D 維）
  function lnBwd(dy, x, T, D, eps) {
    const dx = new Float64Array(T * D);
    for (let t = 0; t < T; t++) {
      let mean = 0;
      for (let i = 0; i < D; i++) mean += x[t * D + i];
      mean /= D;
      let v = 0;
      for (let i = 0; i < D; i++) { const d = x[t * D + i] - mean; v += d * d; }
      v /= D;
      const inv = 1 / Math.sqrt(v + eps);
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

  // GELU（tanh 近似）反向：d/dx [0.5x(1+tanh(c(x+0.044715x³)))]
  function geluBwd(dy, x) {
    const dx = new Float64Array(x.length), c = Math.sqrt(2 / Math.PI);
    for (let i = 0; i < x.length; i++) {
      const v = x[i];
      const u = c * (v + 0.044715 * v * v * v);
      const t = Math.tanh(u);
      const du = c * (1 + 3 * 0.044715 * v * v);
      dx[i] = dy[i] * (0.5 * (1 + t) + 0.5 * v * (1 - t * t) * du);
    }
    return dx;
  }

  // SiLU 反向：dx＝dy·σ(x)·(1 + x·(1 − σ(x)))
  function siluBwd(dy, x) {
    const dx = new Float64Array(x.length);
    for (let i = 0; i < x.length; i++) {
      const s = 1 / (1 + Math.exp(-x[i]));
      dx[i] = dy[i] * s * (1 + x[i] * (1 - s));
    }
    return dx;
  }

  // 注意力反向（與 ops/pixart_cpu.js 的 attention 同式；Tq 與 Tk 可以不同）
  function attnBwd(dO, q, Tq, k, v, Tk, H, hd) {
    const D = H * hd, sc = 1 / Math.sqrt(hd);
    const dq = new Float64Array(Tq * D), dk = new Float64Array(Tk * D), dv = new Float64Array(Tk * D);
    const P = new Float64Array(Tk), dP = new Float64Array(Tk);
    for (let h = 0; h < H; h++) {
      const off = h * hd;
      for (let i = 0; i < Tq; i++) {
        let mx = -Infinity;
        for (let j = 0; j < Tk; j++) {
          let dot = 0;
          for (let d = 0; d < hd; d++) dot += q[i * D + off + d] * k[j * D + off + d];
          P[j] = dot * sc;
          if (P[j] > mx) mx = P[j];
        }
        let z = 0;
        for (let j = 0; j < Tk; j++) { P[j] = Math.exp(P[j] - mx); z += P[j]; }
        for (let j = 0; j < Tk; j++) P[j] /= z;
        let rowDot = 0;
        for (let j = 0; j < Tk; j++) {
          let acc = 0;
          for (let d = 0; d < hd; d++) acc += dO[i * D + off + d] * v[j * D + off + d];
          dP[j] = acc;
          rowDot += P[j] * acc;
        }
        for (let j = 0; j < Tk; j++) {
          // dv_j += P_ij · dO_i
          for (let d = 0; d < hd; d++) dv[j * D + off + d] += P[j] * dO[i * D + off + d];
          // dS_ij＝P_ij(dP_ij − Σ P·dP)，再乘縮放
          const dS = P[j] * (dP[j] - rowDot) * sc;
          for (let d = 0; d < hd; d++) {
            dq[i * D + off + d] += dS * k[j * D + off + d];
            dk[j * D + off + d] += dS * q[i * D + off + d];
          }
        }
      }
    }
    return { dq: dq, dk: dk, dv: dv };
  }

  // 結構與 W 相同、全為零的梯度物件
  function zerosLike(W) {
    const G = {};
    Object.keys(W).forEach((k) => {
      const v = W[k];
      if (typeof v === 'number') G[k] = v;
      else if (Array.isArray(v)) G[k] = v.map((b) => { const o = {}; Object.keys(b).forEach((kk) => { o[kk] = new Float64Array(b[kk].length); }); return o; });
      else G[k] = new Float64Array(v.length);
    });
    return G;
  }

  function acc(dst, src) { for (let i = 0; i < dst.length; i++) dst[i] += src[i]; }

  // 反向。W：參數；C：forward 的 cache；dEps：∂L/∂ε（N×pd，已含損失的係數）；G：梯度累加目標（與 W 同結構）。
  function backward(W, C, dEps, G) {
    const N = C.N, D = C.D, pd = C.pd, H = C.H, hd = C.hd, L = C.L, Lt = C.Lt, F = 4 * D;
    // 輸出層：eps＝Linear(mO)
    let r = linBwd(dEps, N, pd, C.mO, D, W.proj_out_W);
    acc(G.proj_out_W, r.dW); acc(G.proj_out_b, r.db);
    const dmO = r.dX;
    // mO＝hn·(1＋scaleO)＋shiftO
    const dhn = new Float64Array(N * D), dsc = new Float64Array(D), dsh = new Float64Array(D);
    for (let i = 0; i < N; i++) for (let d = 0; d < D; d++) {
      const g = dmO[i * D + d];
      dhn[i * D + d] = g * (1 + C.scaleO[d]);
      dsc[d] += g * C.hn[i * D + d];
      dsh[d] += g;
    }
    let dh = lnBwd(dhn, C.hL, N, D, 1e-6);
    // shiftO＝sst[0]＋e，scaleO＝sst[1]＋e
    for (let d = 0; d < D; d++) { G.norm_out_sst[d] += dsh[d]; G.norm_out_sst[D + d] += dsc[d]; }
    const de = new Float64Array(D);
    for (let d = 0; d < D; d++) de[d] = dsc[d] + dsh[d];
    const dsix = new Float64Array(6 * D);
    const dtext = new Float64Array(Lt * D);

    for (let l = L - 1; l >= 0; l--) {
      const B = W.blocks[l], b = C.blocks[l], Gb = G.blocks[l];
      const sh = (k) => b.mod.subarray(k * D, (k + 1) * D);
      const dmod = new Float64Array(6 * D);
      // hOut＝hpp＋gate_mlp·f（gate_mlp＝mod[5]）
      const dhpp = Float64Array.from(dh);
      const df = new Float64Array(N * D);
      for (let d = 0; d < D; d++) {
        const gate = sh(5)[d];
        let s = 0;
        for (let i = 0; i < N; i++) { s += dh[i * D + d] * b.f[i * D + d]; df[i * D + d] = dh[i * D + d] * gate; }
        dmod[5 * D + d] += s;
      }
      // f＝Linear(g)（ff2）
      r = linBwd(df, N, D, b.g, F, B.ff2_W); acc(Gb.ff2_W, r.dW); acc(Gb.ff2_b, r.db);
      const du = geluBwd(r.dX, b.u);
      // u＝Linear(m3)（ff1）
      r = linBwd(du, N, F, b.m3, D, B.ff1_W); acc(Gb.ff1_W, r.dW); acc(Gb.ff1_b, r.db);
      const dm3 = r.dX;
      // m3＝n3·(1＋scale_mlp)＋shift_mlp（scale＝mod[4]，shift＝mod[3]）
      const dn3 = new Float64Array(N * D);
      for (let d = 0; d < D; d++) {
        const scale = sh(4)[d];
        let ds = 0, dsf = 0;
        for (let i = 0; i < N; i++) {
          const g = dm3[i * D + d];
          dn3[i * D + d] = g * (1 + scale);
          ds += g * b.n3[i * D + d];
          dsf += g;
        }
        dmod[4 * D + d] += ds;
        dmod[3 * D + d] += dsf;
      }
      const dlnFfn = lnBwd(dn3, b.hpp, N, D, 1e-6);
      for (let i = 0; i < N * D; i++) dhpp[i] += dlnFfn[i];
      // hpp＝hp＋a2
      const dhp = Float64Array.from(dhpp);
      // a2＝Linear(A2)（attn2 的輸出投影）
      r = linBwd(dhpp, N, D, b.A2, D, B.a2_o_W); acc(Gb.a2_o_W, r.dW); acc(Gb.a2_o_b, r.db);
      const at2 = attnBwd(r.dX, b.q2, N, b.k2, b.v2, Lt, H, hd);
      // q2＝Linear(hp)
      r = linBwd(at2.dq, N, D, b.hp, D, B.a2_q_W); acc(Gb.a2_q_W, r.dW); acc(Gb.a2_q_b, r.db);
      for (let i = 0; i < N * D; i++) dhp[i] += r.dX[i];
      // k2、v2＝Linear(text)（文字側梯度累加到 dtext）
      r = linBwd(at2.dk, Lt, D, C.text, D, B.a2_k_W); acc(Gb.a2_k_W, r.dW); acc(Gb.a2_k_b, r.db);
      for (let i = 0; i < Lt * D; i++) dtext[i] += r.dX[i];
      r = linBwd(at2.dv, Lt, D, C.text, D, B.a2_v_W); acc(Gb.a2_v_W, r.dW); acc(Gb.a2_v_b, r.db);
      for (let i = 0; i < Lt * D; i++) dtext[i] += r.dX[i];
      // hp＝hIn＋gate_msa·a1（gate_msa＝mod[2]）
      const dhIn = Float64Array.from(dhp);
      const da1 = new Float64Array(N * D);
      for (let d = 0; d < D; d++) {
        const gate = sh(2)[d];
        let s = 0;
        for (let i = 0; i < N; i++) { s += dhp[i * D + d] * b.a1[i * D + d]; da1[i * D + d] = dhp[i * D + d] * gate; }
        dmod[2 * D + d] += s;
      }
      // a1＝Linear(A1)（attn1 的輸出投影）
      r = linBwd(da1, N, D, b.A1, D, B.a1_o_W); acc(Gb.a1_o_W, r.dW); acc(Gb.a1_o_b, r.db);
      const at1 = attnBwd(r.dX, b.q1, N, b.k1, b.v1, N, H, hd);
      // q1、k1、v1＝Linear(m1)
      const dm1 = new Float64Array(N * D);
      r = linBwd(at1.dq, N, D, b.m1, D, B.a1_q_W); acc(Gb.a1_q_W, r.dW); acc(Gb.a1_q_b, r.db); for (let i = 0; i < N * D; i++) dm1[i] += r.dX[i];
      r = linBwd(at1.dk, N, D, b.m1, D, B.a1_k_W); acc(Gb.a1_k_W, r.dW); acc(Gb.a1_k_b, r.db); for (let i = 0; i < N * D; i++) dm1[i] += r.dX[i];
      r = linBwd(at1.dv, N, D, b.m1, D, B.a1_v_W); acc(Gb.a1_v_W, r.dW); acc(Gb.a1_v_b, r.db); for (let i = 0; i < N * D; i++) dm1[i] += r.dX[i];
      // m1＝n1·(1＋scale_msa)＋shift_msa（scale＝mod[1]，shift＝mod[0]）
      const dn1 = new Float64Array(N * D);
      for (let d = 0; d < D; d++) {
        const scale = sh(1)[d];
        let ds = 0, dsf = 0;
        for (let i = 0; i < N; i++) {
          const g = dm1[i * D + d];
          dn1[i * D + d] = g * (1 + scale);
          ds += g * b.n1[i * D + d];
          dsf += g;
        }
        dmod[1 * D + d] += ds;
        dmod[0 * D + d] += dsf;
      }
      const dlnAttn = lnBwd(dn1, b.hIn, N, D, 1e-6);
      dh = new Float64Array(N * D);
      for (let i = 0; i < N * D; i++) dh[i] = dhIn[i] + dlnAttn[i];
      // mod＝sst＋six
      for (let i = 0; i < 6 * D; i++) { Gb.sst[i] += dmod[i]; dsix[i] += dmod[i]; }
    }
    // patch 嵌入（xpe＝Linear(xTok)＋pos；pos 是緩衝區，沒有梯度）
    r = linBwd(dh, N, D, C.xTok, pd, W.pe_W); acc(G.pe_W, r.dW); acc(G.pe_b, r.db);
    // 文字：text＝Linear(g2)（cap_lin2），g2＝GELU(c1)，c1＝Linear(er)（cap_lin1）
    r = linBwd(dtext, Lt, D, C.g2, D, W.cap_lin2_W); acc(G.cap_lin2_W, r.dW); acc(G.cap_lin2_b, r.db);
    const dc1 = geluBwd(r.dX, C.c1);
    r = linBwd(dc1, Lt, D, C.er, D, W.cap_lin1_W); acc(G.cap_lin1_W, r.dW); acc(G.cap_lin1_b, r.db);
    if (C.useNull) {
      for (let d = 0; d < D; d++) G.null_emb[d] += r.dX[d];
    } else {
      for (let j = 0; j < Lt; j++) {
        const tok = C.toks[j];
        for (let d = 0; d < D; d++) G.emb_table[tok * D + d] += r.dX[j * D + d];
      }
    }
    // six＝Linear(sE)（ada），sE＝SiLU(e)
    r = linBwd(dsix, 1, 6 * D, C.sE, D, W.ada_W); acc(G.ada_W, r.dW); acc(G.ada_b, r.db);
    const dE = siluBwd(r.dX, C.e);
    for (let d = 0; d < D; d++) dE[d] += de[d];
    // e＝Linear(h1)（t_lin2），h1＝SiLU(u1)，u1＝Linear(eSin)（t_lin1）
    r = linBwd(dE, 1, D, C.h1, D, W.t_lin2_W); acc(G.t_lin2_W, r.dW); acc(G.t_lin2_b, r.db);
    const du1 = siluBwd(r.dX, C.u1);
    r = linBwd(du1, 1, D, C.eSin, 256, W.t_lin1_W); acc(G.t_lin1_W, r.dW); acc(G.t_lin1_b, r.db);
  }

  return { linBwd, lnBwd, geluBwd, siluBwd, attnBwd, backward, zerosLike, acc };
}));
