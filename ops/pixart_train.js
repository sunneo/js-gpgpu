'use strict';
// PixArt 移植的訓練與取樣元件（CPU 參考，Float64）。移植來源（diffusers v0.35.2，Apache-2.0）：
//   AdamW                ↔ torch.optim.AdamW（decoupled weight decay：p ← p·(1 − lr·wd)；預設 β 0.9/0.999、ε 1e-8、wd 0.01）
//   EMA                  ↔ diffusers.training_utils.EMAModel（get_decay、step；use_ema_warmup＝false 時仍用 (1+step)/(10+step) 暖身式）
//   DDPM add_noise       ↔ schedulers/scheduling_ddpm.py DDPMScheduler.add_noise（sqrt(ᾱ)·x0 ＋ sqrt(1−ᾱ)·ε）
//   DDPM 排程            ↔ DDPMScheduler（beta_schedule＝linear：β＝linspace(beta_start, beta_end, T)，ᾱ＝cumprod(1−β)）
//   DDIM step（η＝0）    ↔ schedulers/scheduling_ddim.py DDIMScheduler.step（prediction_type＝epsilon、clip 關閉）
//   DDIM timesteps       ↔ DDIMScheduler.set_timesteps（step_ratio＝T // steps；timesteps＝(arange(steps)·step_ratio) 反向；steps_offset 0）
// 與 diffusers 的已知差異：β 的 linspace 在 Float64 計算（diffusers 的 DDPMScheduler 用 float32，差約 1e-8）。
// 參數與梯度以「葉陣列」列表的方式走訪（順序由 leafPairs 決定，與 W、G 的結構一致；pos 是緩衝區，不在列表中）。
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory(require('./pixart_grad.js'), require('./pixart_cpu.js'));
  else root.FaPixartTrain = factory(root.FaPixartGrad, root.FaPixartCpu);
}(typeof self !== 'undefined' ? self : this, function (GR, PX) {
  'use strict';

  // 走訪 W 的所有可訓練葉陣列（略過 pos 與數值欄位）。回傳 [陣列, ...]，順序固定。
  function leaves(W) {
    const out = [];
    const top = ['pe_W', 'pe_b', 't_lin1_W', 't_lin1_b', 't_lin2_W', 't_lin2_b', 'ada_W', 'ada_b', 'cap_lin1_W', 'cap_lin1_b', 'cap_lin2_W', 'cap_lin2_b', 'emb_table', 'norm_out_sst', 'proj_out_W', 'proj_out_b'];
    top.forEach((k) => out.push(W[k]));
    if (W.null_emb) out.push(W.null_emb);   // 只有載入了 null 嵌入才是可訓練葉（舊 fixture 沒有）
    W.blocks.forEach((b) => { ['sst', 'a1_q_W', 'a1_q_b', 'a1_k_W', 'a1_k_b', 'a1_v_W', 'a1_v_b', 'a1_o_W', 'a1_o_b',
      'a2_q_W', 'a2_q_b', 'a2_k_W', 'a2_k_b', 'a2_v_W', 'a2_v_b', 'a2_o_W', 'a2_o_b', 'ff1_W', 'ff1_b', 'ff2_W', 'ff2_b'].forEach((k) => out.push(b[k])); });
    return out;
  }

  // AdamW（逐元素，與 torch.optim.AdamW 相同的運算順序：先衰減、再更新）
  function adamwInit(W) {
    const ls = leaves(W);
    return { t: 0, m: ls.map((a) => new Float64Array(a.length)), v: ls.map((a) => new Float64Array(a.length)) };
  }
  function adamwStep(W, G, st, o) {
    const lr = o.lr, b1 = o.b1 === undefined ? 0.9 : o.b1, b2 = o.b2 === undefined ? 0.999 : o.b2, eps = o.eps === undefined ? 1e-8 : o.eps, wd = o.wd === undefined ? 0.01 : o.wd;
    st.t += 1;
    const c1 = 1 - Math.pow(b1, st.t), c2 = 1 - Math.pow(b2, st.t);
    const P = leaves(W), Gs = leaves(G);
    for (let k = 0; k < P.length; k++) {
      const p = P[k], g = Gs[k], m = st.m[k], v = st.v[k];
      for (let i = 0; i < p.length; i++) {
        p[i] = p[i] * (1 - lr * wd);
        m[i] = b1 * m[i] + (1 - b1) * g[i];
        v[i] = b2 * v[i] + (1 - b2) * g[i] * g[i];
        const mh = m[i] / c1, vh = v[i] / c2;
        p[i] = p[i] - lr * mh / (Math.sqrt(vh) + eps);
      }
    }
  }

  // EMA（diffusers EMAModel：shadow ← shadow − (1 − decay)·(shadow − param)）
  // shadow 與 W 同結構（深複製）；emaStep 逐葉陣列更新
  function cloneStruct(W) {
    const G = {};
    Object.keys(W).forEach((k) => {
      const v = W[k];
      if (typeof v === 'number' || typeof v === 'string') G[k] = v;
      else if (Array.isArray(v)) G[k] = v.map((b) => { const o = {}; Object.keys(b).forEach((kk) => { o[kk] = Float64Array.from(b[kk]); }); return o; });
      else G[k] = Float64Array.from(v);
    });
    return G;
  }
  // EMAModel（diffusers.training_utils.EMAModel，use_ema_warmup＝false 的預設值）：
  //   get_decay(opt_step)：step＝max(0, opt_step − update_after_step − 1)；step≤0 → 0；否則 (1+step)/(10+step)，再取 min(·, decay)、max(·, min_decay)
  //   step()：opt_step += 1；decay＝get_decay(opt_step)；shadow ← shadow − (1 − decay)·(shadow − param)
  // 注意：use_ema_warmup＝false 時 diffusers 仍用 (1+step)/(10+step) 的暖身式（不是固定衰減），前三步的衰減為 0、2/11、3/12（decay＝0.9 時）。
  function emaInit(W, o) {
    const opt = o || {};
    return {
      shadow: cloneStruct(W), decay: opt.decay === undefined ? 0.9 : opt.decay,
      updateAfterStep: opt.updateAfterStep || 0, minDecay: opt.minDecay || 0, optimizationStep: 0, curDecay: 0,
    };
  }
  function emaGetDecay(st, optimizationStep) {
    const step = Math.max(0, optimizationStep - st.updateAfterStep - 1);
    if (step <= 0) return 0.0;
    let cur = (1 + step) / (10 + step);
    cur = Math.min(cur, st.decay);
    cur = Math.max(cur, st.minDecay);
    return cur;
  }
  function emaStep(st, W) {
    st.optimizationStep += 1;
    const decay = emaGetDecay(st, st.optimizationStep);
    st.curDecay = decay;
    const oneMinus = 1 - decay;
    const S = leaves(st.shadow), P = leaves(W);
    for (let k = 0; k < P.length; k++) {
      const s = S[k], p = P[k];
      for (let i = 0; i < p.length; i++) s[i] -= oneMinus * (s[i] - p[i]);
    }
  }

  // DDPM（linear）：β 與 ᾱ
  function ddpmAlphasCumprod(T, betaStart, betaEnd) {
    const ac = new Float64Array(T);
    let prod = 1;
    for (let i = 0; i < T; i++) {
      const beta = betaStart + (betaEnd - betaStart) * i / (T - 1);   // torch.linspace 的定義
      prod *= (1 - beta);
      ac[i] = prod;
    }
    return ac;
  }
  // add_noise（逐元素；x0、noise 為同長度陣列）
  function ddpmAddNoise(x0, noise, abar) {
    const sa = Math.sqrt(abar), sb = Math.sqrt(1 - abar), out = new Float64Array(x0.length);
    for (let i = 0; i < x0.length; i++) out[i] = sa * x0[i] + sb * noise[i];
    return out;
  }
  // DDIM timesteps（set_timesteps，steps_offset 0）：[ (steps−1)·ratio, …, 0 ]
  function ddimTimesteps(T, steps) {
    const ratio = Math.floor(T / steps), ts = [];
    for (let i = 0; i < steps; i++) ts.push(i * ratio);
    return ts.reverse();
  }
  // DDIM step（η＝0，prediction_type＝epsilon，set_alpha_to_one＝false → final_alpha_cumprod＝ᾱ[0]）
  function ddimStep(xt, eps, t, steps, ac, T) {
    const ratio = Math.floor(T / steps);
    const prev = t - ratio;
    const aT = ac[t], aPrev = prev >= 0 ? ac[prev] : ac[0];
    const sT = Math.sqrt(1 - aT), n = xt.length, out = new Float64Array(n);
    const dir = Math.sqrt(1 - aPrev);
    for (let i = 0; i < n; i++) {
      const x0 = (xt[i] - sT * eps[i]) / Math.sqrt(aT);
      out[i] = Math.sqrt(aPrev) * x0 + dir * eps[i];
    }
    return out;
  }

  // DDPM 祖先取樣的一步（對應 DDPMScheduler.step，prediction_type＝epsilon，variance_type＝fixed_small，clip_sample＝false）。
  // noise：與 diffusers 相同的標準常態雜訊（t＞0 才加入；由呼叫端提供，確保可重現）。
  // 式子：pred_x0＝(x_t − √(1−ᾱ_t)·ε)/√ᾱ_t；係數 √ᾱ_{t−1}·β_t/(1−ᾱ_t) 與 √α_t·(1−ᾱ_{t−1})/(1−ᾱ_t)；
  //       方差 β̃_t＝(1−ᾱ_{t−1})/(1−ᾱ_t)·β_t（下限 1e-20），pred_prev 加上 √β̃_t·noise。
  function ddpmStep(xt, eps, t, ac, noise) {
    const prev = t - 1;
    const aT = ac[t], aPrev = prev >= 0 ? ac[prev] : 1.0;
    const bT = 1 - aT, bPrev = 1 - aPrev;
    const alphaT = aT / aPrev, betaT = 1 - alphaT;
    const n = xt.length, out = new Float64Array(n);
    const cx0 = Math.sqrt(aPrev) * betaT / bT, cxt = Math.sqrt(alphaT) * bPrev / bT;
    const variance = Math.max(bPrev / bT * betaT, 1e-20);
    const std = t > 0 ? Math.sqrt(variance) : 0;
    for (let i = 0; i < n; i++) {
      const x0 = (xt[i] - Math.sqrt(bT) * eps[i]) / Math.sqrt(aT);
      out[i] = cx0 * x0 + cxt * xt[i] + (t > 0 ? std * noise[i] : 0);
    }
    return out;
  }

  return { leaves, cloneStruct, ddpmStep, adamwInit, adamwStep, emaInit, emaStep, emaGetDecay, ddpmAlphasCumprod, ddpmAddNoise, ddimTimesteps, ddimStep };
}));
