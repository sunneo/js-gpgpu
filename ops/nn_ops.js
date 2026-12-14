// nn_ops.js — 訓練步用的 cudaweb 核心（DESIGN.webgpu-cuda.md §12.4，第三階段後段）。
// 每個操作三層：T1 = WGSL（WebGPU）、T3 = WebGL2（尚未實作，會寫明）、cpu-js = CPU 參考版。
// 目前已完成的操作：RMSNorm。之後依序加入 softmax、SiLU、RoPE、AdamW。
// 注意：WGSL 原始碼在真 WebGPU 上尚未驗證；測試的假裝置用 CPU 參考版執行，只驗證主機端的綁定、回讀與降級流程。
'use strict';
const core = require('../core/gpu_core.js');
const GP = require('../core/gpu_pool.js');
const MMG = require('../core/mm_geom.js');

const USAGE = { MAP_READ: 0x0001, COPY_SRC: 0x0004, COPY_DST: 0x0008, UNIFORM: 0x0040, STORAGE: 0x0080 };
// WebGL2 常數（用數字，因為假 WebGL2 上下文沒有這些符號）
const GLC = { VERTEX: 0x8B31, FRAG: 0x8B30, COMPILE: 0x8B81, LINK: 0x8B82, TEX2D: 0x0DE1, RGBA32F: 0x8814, RGBA: 0x1908, FLOAT: 0x1406,
  FB: 0x8D40, COLOR0: 0x8CE0, FB_OK: 0x8CD5, UNIT0: 0x84C0, TRIANGLES: 0x0004, NEAREST: 0x2600, MIN_F: 0x2801, MAG_F: 0x2800, MAX_TEX: 0x0D33 };
const NOTE_T3 = 'WebGL2 版尚未實作';  // 僅供舊測試參照；新版降級原因以實際狀態為準

// 取得 WebGL2 上下文：opts.gl 可注入（測試用）；瀏覽器用 OffscreenCanvas；沒有就 null
// 一個執行環境只開一個上下文：瀏覽器同時只容許十幾個 WebGL 上下文，每次運算都新開會一直擠掉舊的、洗版警告，而且很慢
let glCached = null, glCtor = null;
function getGl(opts) {
  const o = opts || {};
  if (o.gl !== undefined) return o.gl;
  if (typeof OffscreenCanvas === 'undefined') return null;
  const lost = !!(glCached && glCached.isContextLost && glCached.isContextLost());
  if (glCtor !== OffscreenCanvas || lost) {
    glCtor = OffscreenCanvas;
    try { glCached = new OffscreenCanvas(1, 1).getContext('webgl2'); } catch (e) { glCached = null; }
  }
  return glCached;
}
// WebGL2 可用性：需要上下文，且需要 EXT_color_buffer_float（浮點渲染目標）。沒有編碼退路（RGBA8 打包未實作）。
function glSupport(gl) {
  if (!gl) return { ok: false, reason: 'WebGL2 上下文不可用' };
  if (!gl.getExtension('EXT_color_buffer_float')) return { ok: false, reason: 'WebGL2 沒有 EXT_color_buffer_float（浮點渲染目標），無法寫入 f32 結果；RGBA8 編碼退路尚未實作' };
  return { ok: true, reason: '' };
}

// 全螢幕三角形（用 gl_VertexID，不需要頂點緩衝區）
const VS_FULL = '#version 300 es\nvoid main(){ vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2)); gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0); }\n';

// 把長度 len 的陣列打包成 W×H 的 RGBA32F 紋理（只用 R 通道）
function packTex(gl, arr, W, H) {
  const px = new Float32Array(W * H * 4);
  for (let i = 0; i < arr.length; i++) px[i * 4] = arr[i];
  const tex = gl.createTexture();
  gl.bindTexture(GLC.TEX2D, tex); // 呼叫端已先選好 texture unit
  gl.texParameteri(GLC.TEX2D, GLC.MIN_F, GLC.NEAREST);
  gl.texParameteri(GLC.TEX2D, GLC.MAG_F, GLC.NEAREST);
  gl.texStorage2D(GLC.TEX2D, 1, GLC.RGBA32F, W, H);
  gl.texSubImage2D(GLC.TEX2D, 0, 0, 0, W, H, GLC.RGBA, GLC.FLOAT, px);
  return tex;
}

// 單趟繪製：ins = [Float32Array]（依序綁定 uniform sampler uIn0、uIn1…，在 shader 裡宣告）；
// uni = { i: {名稱: 整數}, f: {名稱: 浮點} }；n = 輸出長度。shader 的 uW 由這裡自動給（所有紋理共用寬度）。
// 回傳 Float32Array(n)：第 k 個元素在紋理的 (k % W, floor(k / W))，取 R 通道。
function glRun(gl, fsSrc, ins, uni, n, samplerNames) {
  const maxTex = gl.getParameter(GLC.MAX_TEX) || 4096;
  const longest = Math.max(n, ...ins.map((a) => a.length));
  const W = Math.max(1, Math.min(maxTex, longest));
  const outH = Math.ceil(n / W), inH = Math.ceil(longest / W);
  if (outH > maxTex) throw new Error('WebGL2：輸出 ' + n + ' 個元素超過紋理上限（寬 ' + W + '、高 ' + outH + '），需要分塊（尚未實作）');
  const vs = gl.createShader(GLC.VERTEX); gl.shaderSource(vs, VS_FULL); gl.compileShader(vs);
  const fs = gl.createShader(GLC.FRAG); gl.shaderSource(fs, fsSrc); gl.compileShader(fs);
  if (!gl.getShaderParameter(fs, GLC.COMPILE)) throw new Error('WebGL2 片段著色器編譯失敗：' + gl.getShaderInfoLog(fs));
  const prog = gl.createProgram(); gl.attachShader(prog, vs); gl.attachShader(prog, fs); gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, GLC.LINK)) throw new Error('WebGL2 程式連結失敗：' + gl.getProgramInfoLog(prog));
  gl.useProgram(prog);
  const texs = [];
  ins.forEach((a, k) => {
    gl.activeTexture(GLC.UNIT0 + k);
    texs.push(packTex(gl, a, W, inH));
    gl.uniform1i(gl.getUniformLocation(prog, samplerNames[k]), k);
  });
  const uOut = ins.length;
  const outTex = gl.createTexture();
  gl.activeTexture(GLC.UNIT0 + uOut); gl.bindTexture(GLC.TEX2D, outTex);
  gl.texParameteri(GLC.TEX2D, GLC.MIN_F, GLC.NEAREST); gl.texParameteri(GLC.TEX2D, GLC.MAG_F, GLC.NEAREST);
  gl.texStorage2D(GLC.TEX2D, 1, GLC.RGBA32F, W, outH);
  const fb = gl.createFramebuffer();
  gl.bindFramebuffer(GLC.FB, fb);
  gl.framebufferTexture2D(GLC.FB, GLC.COLOR0, GLC.TEX2D, outTex, 0);
  if (gl.checkFramebufferStatus(GLC.FB) !== GLC.FB_OK) throw new Error('WebGL2 幀緩衝不完整（可能不支援浮點渲染目標）');
  gl.uniform1i(gl.getUniformLocation(prog, 'uW'), W);
  for (const k of Object.keys(uni.i || {})) gl.uniform1i(gl.getUniformLocation(prog, k), uni.i[k]);
  for (const k of Object.keys(uni.f || {})) gl.uniform1f(gl.getUniformLocation(prog, k), uni.f[k]);
  gl.viewport(0, 0, W, outH);
  gl.drawArrays(GLC.TRIANGLES, 0, 3);
  const px = new Float32Array(W * outH * 4);
  gl.readPixels(0, 0, W, outH, GLC.RGBA, GLC.FLOAT, px);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = px[i * 4];
  // 釋放（假上下文不一定有全部方法，逐一檢查）
  [...texs, outTex].forEach((t) => { if (gl.deleteTexture) gl.deleteTexture(t); });
  if (gl.deleteFramebuffer) gl.deleteFramebuffer(fb);
  if (gl.deleteProgram) gl.deleteProgram(prog);
  if (gl.deleteShader) { gl.deleteShader(vs); gl.deleteShader(fs); }
  return out;
}

// 三層的實際狀態：供 backend_info 與測試使用。ops 只列這個檔案實作的核心。
const NN_OPS = ['rmsnorm', 'softmax', 'silu', 'rope', 'adamw'];
async function nnBackendInfo(opts) {
  const o = opts || {};
  const nav = o.navigator !== undefined ? o.navigator : (typeof navigator !== 'undefined' ? navigator : undefined);
  const g = await getDevice(nav);
  const gs = glSupport(getGl(o));
  const ops = {};
  for (const op of NN_OPS) ops[op] = { t1: g.dev ? 'native' : 'missing', t3: gs.ok ? 'native' : 'missing', cpu: 'native' };
  return { webgpu: { available: !!g.dev, reason: g.reason || '' }, webgl2: { available: gs.ok, reason: gs.reason }, ops: ops };
}

// ---------- GPU 獨占：同一程序內，基準、變體競賽、屋頂量測都要乾淨的 GPU，一次只能有一個在跑 ----------
// requestExclusiveGpu(reason, { signal }) → Promise<release>：排隊依序取得；signal（AbortSignal）可在排隊中取消（reject，不佔鎖）。
// 授予前依註冊順序呼叫所有「閒置 GPU 持有者」的 release()（模型引擎用 registerIdleGpuHolder 註冊）。
//   某個 release 丟錯：記在 release.failures（{ name, error }），仍然授予（後續持有者照常釋放）；呼叫端自己決定這次量測能不能信。
// release() 可重複呼叫，只釋放一次。持有者被釋放後不必恢復，下次使用時自行重載。
const idleGpuHolders = [];   // { name, release }
function registerIdleGpuHolder(name, release) {
  const h = { name: String(name || 'unnamed'), release: release };
  idleGpuHolders.push(h);
  return function unregister() { const i = idleGpuHolders.indexOf(h); if (i >= 0) idleGpuHolders.splice(i, 1); };
}
let exclChain = Promise.resolve();
let exclPending = 0;      // 排隊中（尚未授予）
let exclHeld = false;     // 目前有人持有
let exclHolderReason = '';
function requestExclusiveGpu(reason, opts) {
  const o = opts || {};
  const sig = o.signal || null;
  const why = String(reason || 'gpu');
  if (sig && sig.aborted) { const e = new Error('已取消排隊中的 GPU 獨占（' + why + '）'); e.name = 'AbortError'; return Promise.reject(e); }
  exclPending++;
  return new Promise((resolve, reject) => {
    let done = false;   // true＝已取消或已授予（之後的事件不再處理）
    if (sig && typeof sig.addEventListener === 'function') {
      sig.addEventListener('abort', () => {
        if (done) return;
        done = true; exclPending--;
        const e = new Error('已取消排隊中的 GPU 獨占（' + why + '）'); e.name = 'AbortError'; reject(e);
      }, { once: true });
    }
    exclChain = exclChain.then(() => {
      if (done) return;            // 已取消：不佔鎖，鏈照常往下走
      done = true; exclPending--;
      return grantExclusive(why, resolve);   // 鏈等到 release() 被呼叫才往下
    });
  });
}
// 授予：先釋放閒置持有者，再把 release 交給呼叫端；鏈上的這一格要等 release() 被呼叫後才結束
async function grantExclusive(why, resolve) {
  exclHeld = true; exclHolderReason = why;
  const failures = [];
  for (const h of idleGpuHolders.slice()) {
    try { await h.release(); } catch (e) { failures.push({ name: h.name, error: String((e && e.message) || e).slice(0, 160) }); }
  }
  let releasedOnce = false, resolveGate = null;
  const gate = new Promise((r) => { resolveGate = r; });
  const release = () => { if (releasedOnce) return; releasedOnce = true; exclHeld = false; exclHolderReason = ''; resolveGate(); };
  release.failures = failures;
  resolve(release);
  return gate;
}
// 量測的包裝：拿獨占後執行 fn({ releaseFailures })；opts.background：有獨占在跑或排隊就跳過（回傳 skipped），不排隊
function withMeasureLock(fn, opts) {
  const o = opts || {};
  if (o.background && (exclHeld || exclPending > 0)) {
    return Promise.resolve({ skipped: true, reason: '有 GPU 獨占在跑或排隊，背景競賽暫停' });
  }
  return requestExclusiveGpu(o.reason || 'measure').then(async (release) => {
    try { return await fn({ releaseFailures: release.failures }); } finally { release(); }
  });
}
function measureLockState() { return { running: exclHeld, pending: exclPending, holder: exclHolderReason }; }

// 取得 WebGPU 裝置（每個 navigator 只要一次）。沒有就回傳 dev:null 與原因。
const devCache = new Map();
function getDevice(nav) {
  if (!nav || !nav.gpu) return Promise.resolve({ dev: null, reason: 'WebGPU 不可用（navigator.gpu 不存在）' });
  // 裝置一旦遺失（Windows 顯示驅動逾時、DXGI_ERROR_DEVICE_HUNG 等）就不再拿壞掉的裝置做事：直接回報原因，呼叫端退回 WASM／CPU
  if (core.deviceLostInfo()) return Promise.resolve({ dev: null, reason: 'GPU 裝置已遺失，之後不再使用 GPU：' + core.deviceLostText() });
  if (!devCache.has(nav)) {
    devCache.set(nav, (async () => {
      try {
        const pa = await core.probeAdapter(nav);
        if (!pa.adapter) return { dev: null, reason: 'WebGPU 沒有可用的介面卡' + (pa.probe && pa.probe.reason ? '（' + pa.probe.reason + '）' : '') };
        // 只有介面卡真的有 shader-f16 才要求這個功能（沒有就不要求，f16 核心不會被選到）
        const feats = pa.adapter.features;
        const wantF16 = !!(feats && (typeof feats.has === 'function' ? feats.has('shader-f16') : false));
        // subgroups 同理：有才要求（子群組核心 mm_subgroup 需要；沒有時 kernel_select 不會選它）
        const wantSg = !!(feats && typeof feats.has === 'function' && feats.has('subgroups'));
        const reqF = [].concat(wantF16 ? ['shader-f16'] : [], wantSg ? ['subgroups'] : []);
        const dev = await pa.adapter.requestDevice(reqF.length ? { requiredFeatures: reqF } : undefined);
        try { dev.lost.then((i) => { core.noteDeviceLost(i); devCache.delete(nav); console.warn('[gpu] 裝置遺失（' + i.reason + '）：' + String(i.message).slice(0, 200) + '；最近的 GPU 工作：' + (globalThis.__faGpuLast || '未知')); }); } catch (_) { /* 診斷用，失敗不影響 */ }
        return { dev: dev, reason: null };
      } catch (e) { return { dev: null, reason: 'WebGPU 初始化失敗：' + String((e && e.message) || e) }; }
    })());
  }
  return devCache.get(nav);
}

// ---- 分批派發（防止 Windows 顯示驅動逾時）----
// 實測（Demucs 走 GPU）：單次提交的 GPU 工作跑超過約 2 秒，Windows 會判定顯示卡卡死（DXGI_ERROR_DEVICE_HUNG），整個畫面變黑。
// 因此扁平索引的核心（conv／mm：一格一個 invocation、64 格一群）不再一次派發：每批只派 chunk 個 invocation，批與批之間等 GPU 做完（onSubmittedWorkDone），
// 並讓出時間給顯示。批量自適應：單批太快就加倍、太慢（超過 CHUNK_SLOW_MS）就減半，上限 CHUNK_MAX（65536 格），每份 WGSL 記住學到的批量。
const CHUNK_WG = 64;                 // 只有 64 格一群的扁平核心才能切（與 idx = gid.x + gid.y·4194240 的假設一致）
const CHUNK_START = 4096, CHUNK_MIN = 64, CHUNK_MAX = 65536;
// 目標每批約 100 到 300 毫秒：低於 100 就加倍（批數少、往返少），高於 300 就減半（離 2 秒的逾時還很遠）
const CHUNK_FAST_MS = 100, CHUNK_SLOW_MS = 300;
const chunkHint = new Map();         // WGSL 原文 → 下次起跑的批量（invocation 數）
const FLAT_IDX_RE = /let idx = gid\.x \+ gid\.y \* 4194240u;/;
function nowMs() { return (typeof performance !== 'undefined' && performance.now) ? performance.now() : Date.now(); }
// 只有「扁平索引＋64 格一群」的核心能切：其他核心（注意力、正規化等）仍一次派發（見 report）
function flatChunkable(code) {
  return FLAT_IDX_RE.test(code) && /@workgroup_size\(64\)/.test(code);
}
// 注入批次參數：新增一個 uniform 綁定 __fa_chunk（x＝批次起點、y＝本批格數）；超出本批的格直接返回
// 注意：WGSL 保留以 __ 開頭的識別字；這裡的名稱不能用 __ 開頭（否則著色器編譯失敗，派發變成無聲的空操作，輸出全 0）
function chunkedCode(code, bindIdx) {
  const at = code.indexOf('@compute');
  const decl = '@group(0) @binding(' + bindIdx + ') var<uniform> fa_chunk: vec2<u32>;\n';
  return code.slice(0, at) + decl + code.slice(at).replace(FLAT_IDX_RE,
    'let fa_loc = gid.x + gid.y * 4194240u; if (fa_loc >= fa_chunk.y) { return; } let idx = fa_loc + fa_chunk.x;');
}
// 逐批提交：每批 writeBuffer 批次參數 → 派發 → 提交 → 等完成 → 依耗時調整下一批的大小
async function dispatchChunks(dev, pipe, entries, cb, cbBind, code, totalInv) {
  let cnt = Math.min(totalInv, chunkHint.get(code) || CHUNK_START), base = 0;
  const hasDone = !!(dev.queue && typeof dev.queue.onSubmittedWorkDone === 'function');
  while (base < totalInv) {
    const n = Math.min(cnt, totalInv - base), g = Math.ceil(n / CHUNK_WG);
    dev.queue.writeBuffer(cb, 0, new Uint32Array([base, n, 0, 0]));
    const bg = dev.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: entries.concat([{ binding: cbBind, resource: { buffer: cb } }]) });
    const enc = dev.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(pipe); pass.setBindGroup(0, bg);
    if (g > 65535) pass.dispatchWorkgroups(65535, Math.ceil(g / 65535)); else pass.dispatchWorkgroups(g);
    pass.end();
    const t0 = nowMs();
    dev.queue.submit([enc.finish()]);
    if (hasDone) await dev.queue.onSubmittedWorkDone();
    const dt = nowMs() - t0;
    // 量測用（評測檔讀）：批數與單批最長耗時
    const st = globalThis.__faGpuChunkStat || (globalThis.__faGpuChunkStat = { batches: 0, maxMs: 0 });
    st.batches++; if (dt > st.maxMs) st.maxMs = dt;
    base += n;
    if (dt < CHUNK_FAST_MS && cnt < CHUNK_MAX) cnt = Math.min(CHUNK_MAX, cnt * 2);
    else if (dt > CHUNK_SLOW_MS && cnt > CHUNK_MIN) cnt = Math.max(CHUNK_MIN, Math.floor(cnt / 2));
    chunkHint.set(code, cnt);
    if (base < totalInv) await new Promise((r) => setTimeout(r, 0));   // 讓出時間給顯示與其他工作
  }
}

// 通用的單次分派：bufs = [{data: Float32Array, out: bool}]，依序綁定 0..n-1；uniform 綁在最後一個索引
async function runWgsl(dev, code, bufs, uniform, groups) {
  globalThis.__faGpuLast = 'runWgsl:' + ((/@kernel (\w+)/.exec(code) || [])[1] || (/fn (\w+)/.exec(code) || [])[1] || '?');
  // 標 cache:true 的輸入（權重）常駐在 GPU：以 typed array 物件為鍵（WeakMap），同一份權重只上傳一次
  const rc = dev.__cudawebRes || (dev.__cudawebRes = new WeakMap());
  const objs = bufs.map((b) => {
    if (b.cache) { const hit = rc.get(b.data); if (hit) return hit; }
    const buf = dev.createBuffer({ size: b.data.byteLength, usage: USAGE.STORAGE | USAGE.COPY_SRC | USAGE.COPY_DST });
    dev.queue.writeBuffer(buf, 0, b.data);
    if (b.cache) rc.set(b.data, buf);
    return buf;
  });
  const ub = dev.createBuffer({ size: Math.max(16, Math.ceil(uniform.byteLength / 16) * 16), usage: USAGE.UNIFORM | USAGE.COPY_DST });
  dev.queue.writeBuffer(ub, 0, uniform);
  // 扁平索引的核心（64 格一群，conv／mm）改分批派發：每批一次提交、等 GPU 做完再下一批（見下方 CHUNK_* 說明）；其餘形狀照舊一次派發
  const chunked = typeof groups === 'number' && flatChunkable(code);
  // pipeline 快取（同一份 WGSL 只建一次；原本每次呼叫都重建，是注意力比 CPU 慢的主因之一）
  const useCode = chunked ? chunkedCode(code, bufs.length + 1) : code;
  const pc = dev.__cudawebPipes || (dev.__cudawebPipes = new Map());
  let pipe = pc.get(useCode);
  if (!pipe) { const module = dev.createShaderModule({ code: useCode }); pipe = dev.createComputePipeline({ layout: 'auto', compute: { module: module, entryPoint: 'main' } }); pc.set(useCode, pipe); }
  const entries = objs.map((buf, i) => ({ binding: i, resource: { buffer: buf } }));
  entries.push({ binding: bufs.length, resource: { buffer: ub } });
  const rb = bufs.map((b) => (b.out ? dev.createBuffer({ size: b.data.byteLength, usage: USAGE.MAP_READ | USAGE.COPY_DST }) : null));
  if (chunked) {
    const cb = dev.createBuffer({ size: 16, usage: USAGE.UNIFORM | USAGE.COPY_DST });
    await dispatchChunks(dev, pipe, entries, cb, bufs.length + 1, code, groups * CHUNK_WG);
    if (cb.destroy) cb.destroy();
    const enc = dev.createCommandEncoder();
    bufs.forEach((b, i) => { if (b.out) enc.copyBufferToBuffer(objs[i], 0, rb[i], 0, b.data.byteLength); });
    dev.queue.submit([enc.finish()]);
  } else {
    const bg = dev.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: entries });
    const enc = dev.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(pipe); pass.setBindGroup(0, bg);
    // 超過單維 65535 個工作群組時改二維派發；著色器以 gid.x + gid.y·4194240（=65535×64）還原扁平索引
    // groups 給陣列 [x, y, z] 時照三維派發（平鋪矩陣乘用：x 是欄方向的平鋪、y 是列方向、z 是批次）
    if (Array.isArray(groups)) pass.dispatchWorkgroups(groups[0], groups[1] || 1, groups[2] || 1);
    else if (groups > 65535) pass.dispatchWorkgroups(65535, Math.ceil(groups / 65535)); else pass.dispatchWorkgroups(groups);
    pass.end();
    bufs.forEach((b, i) => { if (b.out) enc.copyBufferToBuffer(objs[i], 0, rb[i], 0, b.data.byteLength); });
    dev.queue.submit([enc.finish()]);
  }
  const outs = [];
  for (let i = 0; i < bufs.length; i++) {
    if (!bufs[i].out) continue;
    await rb[i].mapAsync(1);
    outs.push(new (bufs[i].data.constructor === Int32Array ? Int32Array : Float32Array)(rb[i].getMappedRange().slice(0)));
    rb[i].unmap(); if (rb[i].destroy) rb[i].destroy();
  }
  objs.forEach((buf, i) => { if (!bufs[i].cache && buf.destroy) buf.destroy(); });
  if (ub.destroy) ub.destroy();
  return outs;
}

// 先試 T1；沒有 WebGPU、或執行失敗就退到 CPU 參考版，原因照實寫進 info
// 三層：T1（WGSL）→ T3（WebGL2）→ cpu-js。每一層失敗都把原因接到 reason。
async function tryLayers(name, opts, gpuFn, glFn, refFn) {
  const o = opts || {};
  const nav = o.navigator !== undefined ? o.navigator : (typeof navigator !== 'undefined' ? navigator : undefined);
  const notes = [];
  const glAvail = !!glFn && glSupport(getGl(o)).ok ? 'native' : 'missing';  // webgl2 欄位回報「這個核心的 WebGL2 層是否可用」；沒有 WebGL2 版就不必開上下文
  const g = await getDevice(nav);
  if (g.dev) {
    try { return { result: await gpuFn(g.dev), info: layerInfo(name, 'T1', '', glAvail) }; }
    catch (e) { notes.push('WGSL 執行失敗：' + String((e && e.message) || e)); }
  } else notes.push(g.reason);
  const gl = getGl(o);
  const gs = glSupport(gl);
  let glState = 'missing';
  if (gs.ok && glFn) {
    glState = 'native';
    try { return { result: glFn(gl), info: layerInfo(name, 'T3', notes.join('；'), 'native') }; }
    catch (e) { glState = 'failed'; notes.push('WebGL2 執行失敗：' + String((e && e.message) || e)); }
  } else if (!gs.ok) notes.push(gs.reason);
  else notes.push('WebGL2 版尚未實作（此核心）');
  // refFn 可以是非同步的（例如純 CPU 池）：這裡一律 await，同步的參考實作照常
  return { result: await refFn(), info: layerInfo(name, 'cpu-js', notes.join('；'), glState) };
}
function layerInfo(op, layer, reason, webgl2) {
  return { lib: 'cudaweb-nn', op: op, layer: layer, reason: reason || '', webgl2: webgl2 };
}

// ---------- RMSNorm ----------
// y[t,i] = x[t,i] · g[i] / sqrt(mean_i(x[t,·]²) + eps)；x 為 T×d 列主序
function rmsnormRef(x, g, T, d, eps) {
  if (x.length !== T * d) throw new Error('rmsnorm：x 的長度 ' + x.length + ' 與 T×d=' + (T * d) + ' 不符');
  if (g.length !== d) throw new Error('rmsnorm：g 的長度 ' + g.length + ' 與 d=' + d + ' 不符');
  const y = new Float64Array(T * d);
  for (let t = 0; t < T; t++) {
    let s = 0;
    for (let i = 0; i < d; i++) s += x[t * d + i] * x[t * d + i];
    const inv = 1 / Math.sqrt(s / d + eps);
    for (let i = 0; i < d; i++) y[t * d + i] = x[t * d + i] * inv * g[i];
  }
  return y;
}

const WGSL_RMSNORM = `
struct P { rows: u32, d: u32, eps: f32, pad: u32 }
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> g: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> p: P;
// 一個工作群組一列（P1c-3）：64 執行緒跨步累加平方和、共用記憶體樹狀歸約，相鄰執行緒讀相鄰元素（合併存取）。
// 舊版一執行緒一列：相鄰執行緒相隔 d 個元素，微基準掉到連續複製的 26%；L 只有 T=128 列時佔用率也低。
var<workgroup> sh: array<f32, 64>;
// @kernel rmsnorm
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) w: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
  let r = w.x; let t = l.x;
  if (r >= p.rows) { return; }   // 工作群組內所有執行緒的 r 相同，這裡的提前返回是一致的（不會跳過屏障）
  var s: f32 = 0.0;
  for (var i: u32 = t; i < p.d; i = i + 64u) { let v = x[r * p.d + i]; s = s + v * v; }
  sh[t] = s;
  workgroupBarrier();
  for (var st: u32 = 32u; st > 0u; st = st >> 1u) { if (t < st) { sh[t] = sh[t] + sh[t + st]; } workgroupBarrier(); }
  let inv = 1.0 / sqrt(sh[0] / f32(p.d) + p.eps);
  for (var i: u32 = t; i < p.d; i = i + 64u) { y[r * p.d + i] = x[r * p.d + i] * inv * g[i]; }
}
`;

// WebGL2 片段著色器：每個輸出像素算自己那一列的平方和（單趟、不用多趟縮減；列長度小時成本可接受，大列再改多趟）
const FS_RMSNORM = `#version 300 es
precision highp float;
precision highp int;
// @kernel rmsnorm
uniform highp sampler2D uX;
uniform highp sampler2D uG;
uniform int uW;
uniform int uRows;
uniform int uD;
uniform float uEps;
out vec4 fragColor;
float fetchX(int i) { return texelFetch(uX, ivec2(i % uW, i / uW), 0).r; }
float fetchG(int i) { return texelFetch(uG, ivec2(i % uW, i / uW), 0).r; }
void main() {
  int idx = int(gl_FragCoord.y) * uW + int(gl_FragCoord.x);
  if (idx >= uRows * uD) { fragColor = vec4(0.0); return; }
  int row = idx / uD;
  int i = idx - row * uD;
  float s = 0.0;
  for (int j = 0; j < uD; j++) { float v = fetchX(row * uD + j); s += v * v; }
  float inv = 1.0 / sqrt(s / float(uD) + uEps);
  fragColor = vec4(fetchX(idx) * inv * fetchG(i), 0.0, 0.0, 1.0);
}
`;

async function rmsnorm(x, g, T, d, eps, opts) {
  const xf = Float32Array.from(x), gf = Float32Array.from(g);
  return tryLayers('rmsnorm', opts,
    async (dev) => {
      const uni = new ArrayBuffer(16);
      new Uint32Array(uni, 0, 2).set([T, d]);
      new Float32Array(uni, 8, 1)[0] = eps;
      const outs = await runWgsl(dev, WGSL_RMSNORM,
        [{ data: xf, out: false }, { data: gf, out: false }, { data: new Float32Array(T * d), out: true }],
        uni, T);   // 一列一個工作群組（見 WGSL_RMSNORM）
      return outs[0];
    },
    (gl) => glRun(gl, FS_RMSNORM, [xf, gf], { i: { uRows: T, uD: d }, f: { uEps: eps } }, T * d, ['uX', 'uG']),
    () => rmsnormRef(xf, gf, T, d, eps));
}

// ---------- softmax（沿最後一維，數值穩定：先減最大值）----------
// x 為 rows×cols 列主序；每列獨立
function softmaxRef(x, rows, cols) {
  if (x.length !== rows * cols) throw new Error('softmax：x 的長度 ' + x.length + ' 與 rows×cols=' + (rows * cols) + ' 不符');
  const y = new Float64Array(rows * cols);
  for (let r = 0; r < rows; r++) {
    let mx = -Infinity;
    for (let c = 0; c < cols; c++) if (x[r * cols + c] > mx) mx = x[r * cols + c];
    let s = 0;
    for (let c = 0; c < cols; c++) { const e = Math.exp(x[r * cols + c] - mx); y[r * cols + c] = e; s += e; }
    for (let c = 0; c < cols; c++) y[r * cols + c] /= s;
  }
  return y;
}

const WGSL_SOFTMAX = `
struct P { rows: u32, cols: u32, pad0: u32, pad1: u32 }
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@group(0) @binding(2) var<uniform> p: P;
// 一個工作群組一列（P1c-3 修法）：64 執行緒跨步取最大值、共用記憶體歸約，再跨步算指數與和，相鄰執行緒讀相鄰元素（合併存取）。
var<workgroup> sh: array<f32, 64>;
// @kernel softmax
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) w: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
  let r = w.x; let t = l.x;
  if (r >= p.rows) { return; }   // 工作群組內所有執行緒的 r 相同，提前返回一致（不會跳過屏障）
  var mx: f32 = -3.0e38;
  for (var c: u32 = t; c < p.cols; c = c + 64u) { mx = max(mx, x[r * p.cols + c]); }
  sh[t] = mx;
  workgroupBarrier();
  for (var st: u32 = 32u; st > 0u; st = st >> 1u) { if (t < st) { sh[t] = max(sh[t], sh[t + st]); } workgroupBarrier(); }
  let rmax = sh[0];
  workgroupBarrier();
  var s: f32 = 0.0;
  for (var c: u32 = t; c < p.cols; c = c + 64u) { let e = exp(x[r * p.cols + c] - rmax); y[r * p.cols + c] = e; s = s + e; }
  sh[t] = s;
  workgroupBarrier();
  for (var st: u32 = 32u; st > 0u; st = st >> 1u) { if (t < st) { sh[t] = sh[t] + sh[t + st]; } workgroupBarrier(); }
  let total = sh[0];
  for (var c: u32 = t; c < p.cols; c = c + 64u) { y[r * p.cols + c] = y[r * p.cols + c] / total; }
}
`;

// WebGL2 片段著色器：每個輸出像素對自己那一列取最大值與指數和（單趟）
const FS_SOFTMAX = `#version 300 es
precision highp float;
precision highp int;
// @kernel softmax
uniform highp sampler2D uX;
uniform int uW;
uniform int uRows;
uniform int uCols;
out vec4 fragColor;
float fetchX(int i) { return texelFetch(uX, ivec2(i % uW, i / uW), 0).r; }
void main() {
  int idx = int(gl_FragCoord.y) * uW + int(gl_FragCoord.x);
  if (idx >= uRows * uCols) { fragColor = vec4(0.0); return; }
  int row = idx / uCols;
  float mx = fetchX(row * uCols);
  for (int c = 1; c < uCols; c++) mx = max(mx, fetchX(row * uCols + c));
  float s = 0.0;
  for (int c = 0; c < uCols; c++) s += exp(fetchX(row * uCols + c) - mx);
  fragColor = vec4(exp(fetchX(idx) - mx) / s, 0.0, 0.0, 1.0);
}
`;

async function softmax(x, rows, cols, opts) {
  const xf = Float32Array.from(x);
  return tryLayers('softmax', opts,
    async (dev) => {
      const uni = new ArrayBuffer(16);
      new Uint32Array(uni, 0, 2).set([rows, cols]);
      const outs = await runWgsl(dev, WGSL_SOFTMAX,
        [{ data: xf, out: false }, { data: new Float32Array(rows * cols), out: true }],
        uni, rows);   // 一列一個工作群組（見 WGSL_SOFTMAX）
      return outs[0];
    },
    (gl) => glRun(gl, FS_SOFTMAX, [xf], { i: { uRows: rows, uCols: cols } }, rows * cols, ['uX']),
    () => softmaxRef(xf, rows, cols));
}

// ---------- SiLU（逐元素）：y = x · sigmoid(x) = x / (1 + e^(−x)) ----------
function siluRef(x) {
  const y = new Float64Array(x.length);
  for (let i = 0; i < x.length; i++) y[i] = x[i] / (1 + Math.exp(-x[i]));
  return y;
}

const WGSL_SILU = `
struct P { n: u32, pad0: u32, pad1: u32, pad2: u32 }
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@group(0) @binding(2) var<uniform> p: P;
// @kernel silu
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= p.n) { return; }
  let v = x[i];
  y[i] = v / (1.0 + exp(-v));
}
`;

// WebGL2 片段著色器：逐元素 x / (1 + e^(−x))
const FS_SILU = `#version 300 es
precision highp float;
precision highp int;
// @kernel silu
uniform highp sampler2D uX;
uniform int uW;
uniform int uN;
out vec4 fragColor;
void main() {
  int idx = int(gl_FragCoord.y) * uW + int(gl_FragCoord.x);
  if (idx >= uN) { fragColor = vec4(0.0); return; }
  float v = texelFetch(uX, ivec2(idx % uW, idx / uW), 0).r;
  fragColor = vec4(v / (1.0 + exp(-v)), 0.0, 0.0, 1.0);
}
`;

async function silu(x, opts) {
  const xf = Float32Array.from(x);
  return tryLayers('silu', opts,
    async (dev) => {
      const uni = new ArrayBuffer(16);
      new Uint32Array(uni, 0, 1).set([xf.length]);
      const outs = await runWgsl(dev, WGSL_SILU,
        [{ data: xf, out: false }, { data: new Float32Array(xf.length), out: true }],
        uni, Math.ceil(xf.length / 64));
      return outs[0];
    },
    (gl) => glRun(gl, FS_SILU, [xf], { i: { uN: xf.length } }, xf.length, ['uX']),
    () => siluRef(xf));
}

// ---------- RoPE（旋轉位置編碼）----------
// x 為 T×(H·hd) 列主序；每個 head 內相鄰兩維一組，角度 θ = t · 10000^(−2i/hd)；dir=−1 為反向（轉置旋轉）
// 慣例：rotate-half（與 llm_scratch.py 的 rot_half、Qwen 推論 qwen_decode.js 一致）。每個 head 內第 i 維與第 i+hd/2 維成一對，
// θ_i = t · 10000^(−2i/hd)；y_i = x_i·cos − x_{i+h}·sin，y_{i+h} = x_{i+h}·cos + x_i·sin（sin 乘 dir；dir=−1 為反向）。
// 舊版是交錯成對（2i、2i+1），與推論不一致；LoRA 檢查點以 ROPE_CONVENTION 標記版本，舊版拒絕載入（見 backend_cudaweb.js、lora_ref_train.js）。
const ROPE_CONVENTION = 'rotate-half-v1';
function ropeRef(x, T, H, hd, dir) {
  if (x.length !== T * H * hd) throw new Error('rope：x 的長度 ' + x.length + ' 與 T×H×hd=' + (T * H * hd) + ' 不符');
  if (hd % 2 !== 0) throw new Error('rope：hd 必須是偶數（收到 ' + hd + '）');
  const y = new Float64Array(x.length), d = H * hd, half = hd / 2;
  for (let t = 0; t < T; t++) for (let h = 0; h < H; h++) for (let i = 0; i < half; i++) {
    const th = t * Math.pow(10000, -2 * i / hd), c = Math.cos(th), s = dir * Math.sin(th);
    const o = t * d + h * hd;
    const a = x[o + i], b = x[o + i + half];
    y[o + i] = a * c - b * s;
    y[o + i + half] = b * c + a * s;
  }
  return y;
}

const WGSL_ROPE = `
struct P { T: u32, H: u32, hd: u32, dir: f32 }
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@group(0) @binding(2) var<uniform> p: P;
// @kernel rope
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let half = p.hd / 2u;
  let total = p.T * p.H * half;
  let k = gid.x;
  if (k >= total) { return; }
  let i = k % half;
  let h = (k / half) % p.H;
  let t = k / (half * p.H);
  let d = p.H * p.hd;
  let th = f32(t) * pow(10000.0, -2.0 * f32(i) / f32(p.hd));
  let c = cos(th);
  let s = p.dir * sin(th);
  let o = t * d + h * p.hd + i;
  let a = x[o];
  let b = x[o + half];
  y[o] = a * c - b * s;
  y[o + half] = b * c + a * s;
}
`;

// WebGL2 片段著色器：每個輸出元素依自己在 (t, h, 維) 中的位置，取出自己與配對維（i±hd/2）做旋轉
const FS_ROPE = `#version 300 es
precision highp float;
precision highp int;
// @kernel rope
uniform highp sampler2D uX;
uniform int uW;
uniform int uT;
uniform int uH;
uniform int uHd;
uniform float uDir;
out vec4 fragColor;
float fetchX(int i) { return texelFetch(uX, ivec2(i % uW, i / uW), 0).r; }
void main() {
  int idx = int(gl_FragCoord.y) * uW + int(gl_FragCoord.x);
  int d = uH * uHd;
  if (idx >= uT * d) { fragColor = vec4(0.0); return; }
  int t = idx / d;
  int rem = idx - t * d;
  int r = rem % uHd;
  int half = uHd / 2;
  int i = r < half ? r : r - half;
  int partner = r < half ? idx + half : idx - half;
  float th = float(t) * pow(10000.0, -2.0 * float(i) / float(uHd));
  float c = cos(th);
  float s = uDir * sin(th);
  float self = fetchX(idx);
  float other = fetchX(partner);
  float v = (r < half) ? (self * c - other * s) : (self * c + other * s);
  fragColor = vec4(v, 0.0, 0.0, 1.0);
}
`;

async function rope(x, T, H, hd, dir, opts) {
  const xf = Float32Array.from(x);
  return tryLayers('rope', opts,
    async (dev) => {
      const uni = new ArrayBuffer(16);
      new Uint32Array(uni, 0, 3).set([T, H, hd]);
      new Float32Array(uni, 12, 1)[0] = dir;
      const outs = await runWgsl(dev, WGSL_ROPE,
        [{ data: xf, out: false }, { data: new Float32Array(xf.length), out: true }],
        uni, Math.ceil(T * H * (hd / 2) / 64));
      return outs[0];
    },
    (gl) => glRun(gl, FS_ROPE, [xf], { i: { uT: T, uH: H, uHd: hd }, f: { uDir: dir } }, xf.length, ['uX']),
    () => ropeRef(xf, T, H, hd, dir));
}

// ---------- AdamW（逐元素，解耦權重衰減）----------
// m ← b1·m + (1−b1)·g；v ← b2·v + (1−b2)·g²；p ← p − lr·wd·p − lr·(m/c1)/(sqrt(v/c2)+eps)
// c1 = 1−b1^t、c2 = 1−b2^t 由主機算好傳入。wd=0 時與 lora_ref_train.js 的 adamStep 相同公式。
function adamwCore(p, g, m, v, lr, b1, b2, eps, wd, c1, c2) {
  const n = p.length, P2 = new Float64Array(n), M2 = new Float64Array(n), V2 = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    M2[i] = b1 * m[i] + (1 - b1) * g[i];
    V2[i] = b2 * v[i] + (1 - b2) * g[i] * g[i];
    P2[i] = p[i] - lr * wd * p[i] - lr * (M2[i] / c1) / (Math.sqrt(V2[i] / c2) + eps);
  }
  return { p: P2, m: M2, v: V2 };
}
function adamwRef(p, g, m, v, t, lr, b1, b2, eps, wd) {
  if (p.length !== g.length || p.length !== m.length || p.length !== v.length) throw new Error('adamw：p、g、m、v 長度不同');
  return adamwCore(p, g, m, v, lr, b1, b2, eps, wd, 1 - Math.pow(b1, t), 1 - Math.pow(b2, t));
}

const WGSL_ADAMW = `
struct P { n: u32, lr: f32, b1: f32, b2: f32, eps: f32, wd: f32, c1: f32, c2: f32 }
@group(0) @binding(0) var<storage, read_write> pp: array<f32>;
@group(0) @binding(1) var<storage, read> gg: array<f32>;
@group(0) @binding(2) var<storage, read_write> mm: array<f32>;
@group(0) @binding(3) var<storage, read_write> vv: array<f32>;
@group(0) @binding(4) var<uniform> u: P;
// @kernel adamw
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= u.n) { return; }
  let g = gg[i];
  let m2 = u.b1 * mm[i] + (1.0 - u.b1) * g;
  let v2 = u.b2 * vv[i] + (1.0 - u.b2) * g * g;
  let p0 = pp[i];
  mm[i] = m2;
  vv[i] = v2;
  pp[i] = p0 - u.lr * u.wd * p0 - u.lr * (m2 / u.c1) / (sqrt(v2 / u.c2) + u.eps);
}
`;

// WebGL2：AdamW 三個輸出各一趟（不用多個 draw buffer）。每趟都從四個輸入重算 m2、v2，所以三趟互不依賴。
function fsAdamw(tag, outExpr) {
  return `#version 300 es
precision highp float;
precision highp int;
// @kernel ${tag}
uniform highp sampler2D uP;
uniform highp sampler2D uG;
uniform highp sampler2D uM;
uniform highp sampler2D uV;
uniform int uW;
uniform int uN;
uniform float uLr;
uniform float uB1;
uniform float uB2;
uniform float uEps;
uniform float uWd;
uniform float uC1;
uniform float uC2;
out vec4 fragColor;
float fetch(sampler2D t, int i) { return texelFetch(t, ivec2(i % uW, i / uW), 0).r; }
void main() {
  int idx = int(gl_FragCoord.y) * uW + int(gl_FragCoord.x);
  if (idx >= uN) { fragColor = vec4(0.0); return; }
  float p = fetch(uP, idx);
  float g = fetch(uG, idx);
  float m = fetch(uM, idx);
  float v = fetch(uV, idx);
  float m2 = uB1 * m + (1.0 - uB1) * g;
  float v2 = uB2 * v + (1.0 - uB2) * g * g;
  fragColor = vec4(${outExpr}, 0.0, 0.0, 1.0);
}
`;
}
const FS_ADAMW_P = fsAdamw('adamw_p', 'p - uLr * uWd * p - uLr * (m2 / uC1) / (sqrt(v2 / uC2) + uEps)');
const FS_ADAMW_M = fsAdamw('adamw_m', 'm2');
const FS_ADAMW_V = fsAdamw('adamw_v', 'v2');

async function adamw(p, g, m, v, t, lr, b1, b2, eps, wd, opts) {
  const pf = Float32Array.from(p), gf = Float32Array.from(g), mf = Float32Array.from(m), vf = Float32Array.from(v);
  const n = pf.length;
  return tryLayers('adamw', opts,
    async (dev) => {
      const c1 = 1 - Math.pow(b1, t), c2 = 1 - Math.pow(b2, t);
      const uni = new ArrayBuffer(32);
      new Uint32Array(uni, 0, 1)[0] = n;
      const fl = new Float32Array(uni, 4, 7);
      fl.set([lr, b1, b2, eps, wd, c1, c2]);
      const outs = await runWgsl(dev, WGSL_ADAMW,
        [{ data: pf, out: true }, { data: gf, out: false }, { data: mf, out: true }, { data: vf, out: true }],
        uni, Math.ceil(n / 64));
      return { p: outs[0], m: outs[1], v: outs[2] };
    },
    (gl) => {
      const c1 = 1 - Math.pow(b1, t), c2 = 1 - Math.pow(b2, t);
      const ins = [pf, gf, mf, vf], names = ['uP', 'uG', 'uM', 'uV'];
      const uni = { i: { uN: n }, f: { uLr: lr, uB1: b1, uB2: b2, uEps: eps, uWd: wd, uC1: c1, uC2: c2 } };
      return {
        p: glRun(gl, FS_ADAMW_P, ins, uni, n, names),
        m: glRun(gl, FS_ADAMW_M, ins, uni, n, names),
        v: glRun(gl, FS_ADAMW_V, ins, uni, n, names),
      };
    },
    () => adamwRef(pf, gf, mf, vf, t, lr, b1, b2, eps, wd));
}

// ---------- 交叉熵（O8）：前向 loss 與反向 dl 一次派發，一個工作群組算一列 ----------
// 輸入 lg（T×V f32）、tg（T 個 u32 目標）、invT（=1/T）。輸出 dl（T×V）＝(softmax − onehot)·invT，rows（T）＝每列 −log p_t（未除 T）。
// 主機把 rows 加總再除以 T 得到平均 loss。數值：列內先取最大值（數值穩定），再 exp 求和。
const WGSL_CE = `
struct P { T: u32, V: u32, invT: f32 }
@group(0) @binding(0) var<storage, read> lg: array<f32>;
@group(0) @binding(1) var<storage, read> tg: array<u32>;
@group(0) @binding(2) var<storage, read_write> dl: array<f32>;
@group(0) @binding(3) var<storage, read_write> rows: array<f32>;
@group(0) @binding(4) var<uniform> u: P;
var<workgroup> red: array<f32, 64>;
// @kernel cross_entropy
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = wid.x;
  let t = lid.x;
  let base = row * u.V;
  var mx: f32 = -3.0e38;
  for (var j: u32 = t; j < u.V; j = j + 64u) { mx = max(mx, lg[base + j]); }
  red[t] = mx;
  workgroupBarrier();
  for (var s: u32 = 32u; s > 0u; s = s >> 1u) { if (t < s) { red[t] = max(red[t], red[t + s]); } workgroupBarrier(); }
  let rmax = red[0];
  workgroupBarrier();
  var sm: f32 = 0.0;
  for (var j: u32 = t; j < u.V; j = j + 64u) { sm = sm + exp(lg[base + j] - rmax); }
  red[t] = sm;
  workgroupBarrier();
  for (var s: u32 = 32u; s > 0u; s = s >> 1u) { if (t < s) { red[t] = red[t] + red[t + s]; } workgroupBarrier(); }
  let total = red[0];
  let tgt = tg[row];
  for (var j: u32 = t; j < u.V; j = j + 64u) {
    let p = exp(lg[base + j] - rmax) / total;
    var one: f32 = 0.0;
    if (j == tgt) { one = 1.0; }
    dl[base + j] = (p - one) * u.invT;
  }
  if (t == 0u) { rows[row] = log(total) - (lg[base + tgt] - rmax); }
}
`;
// f64 參考：rows[t] = −log p_t；dl = (p − onehot)·invT。
function crossEntropyRef(lg, tg, T, V, invT) {
  const rows = new Float64Array(T), dl = new Float64Array(T * V);
  for (let t = 0; t < T; t++) {
    let mx = -Infinity; for (let j = 0; j < V; j++) if (lg[t * V + j] > mx) mx = lg[t * V + j];
    let s = 0; for (let j = 0; j < V; j++) s += Math.exp(lg[t * V + j] - mx);
    rows[t] = Math.log(s) - (lg[t * V + tg[t]] - mx);
    for (let j = 0; j < V; j++) dl[t * V + j] = (Math.exp(lg[t * V + j] - mx) / s - (j === tg[t] ? 1 : 0)) * invT;
  }
  return { rows, dl };
}
// 獨立呼叫（與其他運算一樣走三層降級）。回傳 { result: { loss（平均）, dl }, info }。
async function crossEntropy(lg, tg, T, V, opts) {
  if (T > 65535) throw new Error('cross_entropy：T 超過 65535（一列一個工作群組，單維派發上限）');
  const invT = 1 / T;
  return tryLayers('cross_entropy', opts,
    async (dev) => {
      const uni = new ArrayBuffer(16); new Uint32Array(uni, 0, 2).set([T, V]); new Float32Array(uni, 8, 1)[0] = invT;
      const outs = await runWgsl(dev, WGSL_CE,
        [{ data: Float32Array.from(lg), out: false }, { data: Uint32Array.from(tg), out: false },
          { data: new Float32Array(T * V), out: true }, { data: new Float32Array(T), out: true }],
        uni, T);
      const rows = outs[1]; let s = 0; for (let t = 0; t < T; t++) s += rows[t];
      return { loss: s / T, dl: outs[0] };
    },
    null,
    () => { const r = crossEntropyRef(lg, tg, T, V, invT); let s = 0; for (let t = 0; t < T; t++) s += r.rows[t]; return { loss: s / T, dl: r.dl }; });
}

// ---------- 逐元素批次運算（O8 每層一次提交用）：axpy、mul、scal ----------
const WGSL_AXPY_B = `
struct P { n: u32, s: f32 }
@group(0) @binding(0) var<storage, read> xa: array<f32>;
@group(0) @binding(1) var<storage, read> xb: array<f32>;
@group(0) @binding(2) var<storage, read_write> yo: array<f32>;
@group(0) @binding(3) var<uniform> u: P;
// @kernel axpy_batch
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x; if (i >= u.n) { return; }
  yo[i] = xa[i] + u.s * xb[i];
}
`;
const WGSL_MUL_B = `
struct P { n: u32, s: f32 }
@group(0) @binding(0) var<storage, read> xa: array<f32>;
@group(0) @binding(1) var<storage, read> xb: array<f32>;
@group(0) @binding(2) var<storage, read_write> yo: array<f32>;
@group(0) @binding(3) var<uniform> u: P;
// @kernel mul_batch
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x; if (i >= u.n) { return; }
  yo[i] = xa[i] * xb[i];
}
`;
const WGSL_SCAL_B = `
struct P { n: u32, s: f32 }
@group(0) @binding(0) var<storage, read> xa: array<f32>;
@group(0) @binding(1) var<storage, read_write> yo: array<f32>;
@group(0) @binding(2) var<uniform> u: P;
// @kernel scal_batch
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x; if (i >= u.n) { return; }
  yo[i] = u.s * xa[i];
}
`;
// IEEE 半精度：f32 → f16 位元（就近偶數捨入；溢位成 ±Inf、極小值成次正規數或 0）與反向解碼。
const _f32buf = new Float32Array(1), _u32buf = new Uint32Array(_f32buf.buffer);
function f32ToF16Bits(x) {
  _f32buf[0] = x; const b = _u32buf[0];
  const sign = (b >>> 16) & 0x8000, exp = (b >>> 23) & 0xff; let mant = b & 0x7fffff;
  if (exp === 0xff) return sign | 0x7c00 | (mant ? 0x200 : 0);
  const e = exp - 127 + 15;
  if (e >= 31) return sign | 0x7c00;
  if (e <= 0) {
    if (e < -10) return sign;
    mant |= 0x800000; const shift = 14 - e; let half = mant >>> shift;
    const rem = mant & ((1 << shift) - 1), halfway = 1 << (shift - 1);
    if (rem > halfway || (rem === halfway && (half & 1))) half++;
    return sign | half;
  }
  let half = (e << 10) | (mant >>> 13); const rem = mant & 0x1fff;
  if (rem > 0x1000 || (rem === 0x1000 && (half & 1))) half++;
  return sign | half;
}
function f16ToF32(h) {
  const s = (h & 0x8000) ? -1 : 1, e = (h >>> 10) & 0x1f, m = h & 0x3ff;
  if (e === 0) return s * m * Math.pow(2, -24);
  if (e === 0x1f) return m ? NaN : s * Infinity;
  return s * (1024 + m) * Math.pow(2, e - 25);
}
const MM_F16_CODE = core.mmTileWgsl({ marker: 'matmul_f16', dtype: 'f16' });

// ---------- 批次提交：同一個 command encoder、中間結果留在 GPU 緩衝區，只在 read() 時回讀 ----------
// 用法：const b = createBatch(dev); const x = b.upload(arr); const y = b.rmsnorm(x, g, T, d, eps); ...
//       const [out] = await b.read([[y, n]]);   // 整批只 submit 一次、回讀只在最後
// 目前涵蓋 RMSNorm、softmax、SiLU、RoPE（同一層內的逐元素與列運算）與 matmul（2026-11-18 加入，與 gpu_core 共用核心）。
// 注意力、q8mm、MatMulNBits 還沒進批次（見 docs/CHECKLIST.cudaweb-optimize.md 的 O6）。
// 動態量化（O6，與 infer_ops.quantizeDynamicRef 同一套規則）：兩段。
// 第一段：單一工作群組求全域最小／最大（先含 0，與參考版一致），算出 scale、zp，寫進 st[0..3] = [mn, mx, scale, zp]。
// 第二段：逐元素 q = clamp(round(x/scale)+zp, 0, 255) − zp（int32）。scale 為 0 時 scale 記 1、zp 記 0（與參考版一致）。
const WGSL_QDYN_STATS = `
// @kernel qdyn_stats
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> st: array<f32>;
struct U { n: u32 };
@group(0) @binding(2) var<uniform> u: U;
var<workgroup> smn: array<f32, 256>;
var<workgroup> smx: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let t = lid.x;
  var mn: f32 = 0.0;
  var mx: f32 = 0.0;
  var i: u32 = t;
  loop {
    if (i >= u.n) { break; }
    let v = x[i];
    mn = min(mn, v);
    mx = max(mx, v);
    i = i + 256u;
  }
  smn[t] = mn;
  smx[t] = mx;
  workgroupBarrier();
  var s: u32 = 128u;
  loop {
    if (s == 0u) { break; }
    if (t < s) {
      smn[t] = min(smn[t], smn[t + s]);
      smx[t] = max(smx[t], smx[t + s]);
    }
    workgroupBarrier();
    s = s >> 1u;
  }
  if (t == 0u) {
    let mnv = smn[0];
    let mxv = smx[0];
    let scale = (mxv - mnv) / 255.0;
    var sc: f32 = scale;
    var zp: f32 = 0.0;
    if (scale == 0.0) { sc = 1.0; } else { zp = clamp(round(-mnv / scale), 0.0, 255.0); }
    st[0] = mnv;
    st[1] = mxv;
    st[2] = sc;
    st[3] = zp;
  }
}`;
const WGSL_QDYN = `
// @kernel qdyn
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> st: array<f32>;
@group(0) @binding(2) var<storage, read_write> q: array<i32>;
struct U { n: u32 };
@group(0) @binding(3) var<uniform> u: U;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= u.n) { return; }
  let sc = st[2];
  let zp = st[3];
  let qf = clamp(round(x[i] / sc) + zp, 0.0, 255.0);
  q[i] = i32(qf) - i32(zp);
}`;
// O7 融合：單列（解碼 T=1）的 RMSNorm＋動態量化，一個工作群組（256 執行緒）一次派發完成。
// 步驟：平方和（並行歸約）→ inv → 每個元素 v = x·inv·g（寫進 y，給殘差或需要時用）→ min／max 歸約 → scale、zp 寫進 st → 逐元素量化（重算 v，不讀 y，避免儲存緩衝的跨執行緒可見性問題）。
// 與「rmsnorm（每列一個執行緒、逐元素串列）＋quantizeDyn（兩段）」比，派發數 1 對 3。
const WGSL_RMSQ_FUSED = `
// @kernel rmsq_fused
struct P { d: u32, eps: f32 }
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> g: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<storage, read_write> q: array<i32>;
@group(0) @binding(4) var<storage, read_write> st: array<f32>;
@group(0) @binding(5) var<uniform> p: P;
var<workgroup> sh: array<f32, 256>;
var<workgroup> smn: array<f32, 256>;
var<workgroup> smx: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let t = lid.x;
  var s: f32 = 0.0;
  var i: u32 = t;
  loop { if (i >= p.d) { break; } let v = x[i]; s = s + v * v; i = i + 256u; }
  sh[t] = s;
  workgroupBarrier();
  var r: u32 = 128u;
  loop { if (r == 0u) { break; } if (t < r) { sh[t] = sh[t] + sh[t + r]; } workgroupBarrier(); r = r >> 1u; }
  let inv = 1.0 / sqrt(sh[0] / f32(p.d) + p.eps);
  var mn: f32 = 0.0;
  var mx: f32 = 0.0;
  i = t;
  loop {
    if (i >= p.d) { break; }
    let v = x[i] * inv * g[i];
    y[i] = v;
    mn = min(mn, v);
    mx = max(mx, v);
    i = i + 256u;
  }
  smn[t] = mn;
  smx[t] = mx;
  workgroupBarrier();
  var c: u32 = 128u;
  loop {
    if (c == 0u) { break; }
    if (t < c) { smn[t] = min(smn[t], smn[t + c]); smx[t] = max(smx[t], smx[t + c]); }
    workgroupBarrier();
    c = c >> 1u;
  }
  let mnv = smn[0];
  let mxv = smx[0];
  let scale = (mxv - mnv) / 255.0;
  var sc: f32 = scale;
  var zp: f32 = 0.0;
  if (scale == 0.0) { sc = 1.0; } else { zp = clamp(round(-mnv / scale), 0.0, 255.0); }
  if (t == 0u) { st[0] = mnv; st[1] = mxv; st[2] = sc; st[3] = zp; }
  i = t;
  loop {
    if (i >= p.d) { break; }
    let v = x[i] * inv * g[i];
    q[i] = i32(clamp(round(v / sc) + zp, 0.0, 255.0)) - i32(zp);
    i = i + 256u;
  }
}`;
// 對照用（O7 拆開量）：單列 RMSNorm，同樣的並行歸約，但只輸出 f32（不量化）。用來分開「rmsnorm 並行化」與「融合」的貢獻。
const WGSL_RMS_PAR = `
struct P { d: u32, eps: f32 }
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> g: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> p: P;
var<workgroup> sh: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let t = lid.x;
  var s: f32 = 0.0;
  var i: u32 = t;
  loop { if (i >= p.d) { break; } let v = x[i]; s = s + v * v; i = i + 256u; }
  sh[t] = s;
  workgroupBarrier();
  var r: u32 = 128u;
  loop { if (r == 0u) { break; } if (t < r) { sh[t] = sh[t] + sh[t + r]; } workgroupBarrier(); r = r >> 1u; }
  let inv = 1.0 / sqrt(sh[0] / f32(p.d) + p.eps);
  i = t;
  loop { if (i >= p.d) { break; } y[i] = x[i] * inv * g[i]; i = i + 256u; }
}`;
const MM_TILED_CODE = core.mmTileWgsl({ marker: 'matmul', dtype: 'f32' });
const MM_VEC4_CODE = core.mmTileWgslVec4({ marker: 'matmul_vec4' });
// 轉置 vec4（P1 調校）：轉置的那一邊也用 vec4 載入；每種旗標組合各一支核心（旗標在編譯期寫進程式碼）。
// 只在 M、K、N 都是 4 的倍數時使用（MMG.mmVec4TOk）；否則退回標量平鋪核心。
const MM_VEC4T_CODE = { 1: MMG.mmVec4TWgsl({ transA: true }), 2: MMG.mmVec4TWgsl({ transB: true }), 3: MMG.mmVec4TWgsl({ transA: true, transB: true }) };
// o.timestamps（選用，預設關）：{ qs, resolveBuf, readBuf, max }＝WebGPU timestamp-query 的查詢集與緩衝區。
// 開啟時每次派發的計算通道都寫入起訖時間戳，read() 時解析並讀回；結果放在 ts.labels（核心名）與 ts.ns（奈秒）。
// 只用於剖析（逐核心歸因），不影響計算結果；不開就完全是原本的路徑。
function createBatch(dev, o) {
  const ts = o && o.timestamps ? o.timestamps : null;
  if (ts) { ts.labels = ts.labels || []; ts.ns = null; }
  let enc = dev.createCommandEncoder();
  let submitted = false;
  const pool = GP.poolFor(dev);
  // 這個批次借來的緩衝區；submit 之後整批歸還池（佇列依序執行，之後的寫入排在這次讀取之後，安全）
  const temps = [];
  const stats = { dispatches: 0, readbacks: 0, submits: 0, pipelineHits: 0, pipelineMisses: 0, pool: pool.stats };
  function storage(n) {
    const buf = pool.acquire(Math.max(4, n * 4), USAGE.STORAGE | USAGE.COPY_SRC | USAGE.COPY_DST);
    temps.push(buf);
    return buf;
  }
  function upload(arr) { const f = arr instanceof Float32Array ? arr : Float32Array.from(arr); const buf = storage(f.length); dev.queue.writeBuffer(buf, 0, f); return { buf: buf, n: f.length }; }
  // f16 上傳：每個值存成半精度位元（2 位元組），長度為奇數時補一個 0 讓 writeBuffer 的長度是 4 的倍數
  function uploadF16(arr) {
    const n = arr.length, bits = new Uint16Array(n + (n & 1));
    for (let i = 0; i < n; i++) bits[i] = f32ToF16Bits(arr[i]);
    const buf = storage(bits.length / 2); dev.queue.writeBuffer(buf, 0, bits);
    return { buf: buf, n: n, f16: true };
  }
  function uploadU32(arr) { const u = arr instanceof Uint32Array ? arr : Uint32Array.from(arr); const buf = storage(u.length); dev.queue.writeBuffer(buf, 0, u); return { buf: buf, n: u.length }; }
  function dispatch(code, bindBufs, uniform, groups) {
    if (submitted) throw new Error('批次已經提交，不能再加入運算');
    const ub = pool.acquire(Math.max(16, Math.ceil(uniform.byteLength / 16) * 16), USAGE.UNIFORM | USAGE.COPY_DST);
    temps.push(ub);
    dev.queue.writeBuffer(ub, 0, uniform);
    const got = GP.pipelineFor(dev, code);
    if (got.hit) stats.pipelineHits++; else stats.pipelineMisses++;
    const pipe = got.pipe;
    const entries = bindBufs.map((b, i) => ({ binding: i, resource: { buffer: b } }));
    entries.push({ binding: bindBufs.length, resource: { buffer: ub } });
    const bg = dev.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: entries });
    let pass;
    if (ts) {
      const k = ts.labels.length;
      if (k >= ts.max) throw new Error('時間戳查詢數不足（上限 ' + ts.max + '）');
      const m = /@kernel (\w+)/.exec(code);
      ts.labels.push(m ? m[1] : '?');
      pass = enc.beginComputePass({ timestampWrites: { querySet: ts.qs, beginningOfPassWriteIndex: 2 * k, endOfPassWriteIndex: 2 * k + 1 } });
    } else {
      pass = enc.beginComputePass();
    }
    pass.setPipeline(pipe); pass.setBindGroup(0, bg);
    if (Array.isArray(groups)) pass.dispatchWorkgroups(groups[0], groups[1], groups[2]); else pass.dispatchWorkgroups(groups);
    pass.end();
    stats.dispatches++;
  }
  const b = {
    upload: upload,
    uploadU32: uploadU32,
    uploadF16: uploadF16,
    rmsnorm(x, g, T, d, eps) {
      const y = storage(T * d);
      const uni = new ArrayBuffer(16); new Uint32Array(uni, 0, 2).set([T, d]); new Float32Array(uni, 8, 1)[0] = eps;
      dispatch(WGSL_RMSNORM, [x.buf, g.buf, y], uni, T);   // 一列一個工作群組（見 WGSL_RMSNORM）
      return { buf: y, n: T * d };
    },
    softmax(x, rows, cols) {
      const y = storage(rows * cols);
      const uni = new ArrayBuffer(16); new Uint32Array(uni, 0, 2).set([rows, cols]);
      dispatch(WGSL_SOFTMAX, [x.buf, y], uni, rows);   // 一列一個工作群組（見 WGSL_SOFTMAX）
      return { buf: y, n: rows * cols };
    },
    // （批次內的 rmsnorm、softmax、silu、rope 都只走 T1；批次是 GPU 內連續運算，不經過 WebGL2）
    silu(x) {
      const y = storage(x.n);
      const uni = new ArrayBuffer(16); new Uint32Array(uni, 0, 1)[0] = x.n;
      dispatch(WGSL_SILU, [x.buf, y], uni, Math.ceil(x.n / 64));
      return { buf: y, n: x.n };
    },
    rope(x, T, H, hd, dir) {
      const y = storage(T * H * hd);
      const uni = new ArrayBuffer(16); new Uint32Array(uni, 0, 3).set([T, H, hd]); new Float32Array(uni, 12, 1)[0] = dir;
      dispatch(WGSL_ROPE, [x.buf, y], uni, Math.ceil(T * H * (hd / 2) / 64));
      return { buf: y, n: T * H * hd };
    },
    // 矩陣乘（與 gpu_core 的 wgMatmul 同一組核心：K、N 為 4 的倍數時用 vec4 版）。A 是 M×K 的句柄，B 是 K×N 的句柄（常駐權重也可以）
    // fl（選用）：{ transA, transB }（O5 的轉置版，走同一份平鋪核心的 p0 旗標；轉置時不用 vec4 版）
    // fl.f16 = true：輸入必須是 uploadF16 的句柄（儲存 f16、累加 f32），走 f16 平鋪核心（需要 shader-f16）。
    matmul(A, B, M, K, N, fl) {
      const y = storage(M * N);
      const flags = core.mmTileFlags(fl);
      const f16 = !!(fl && fl.f16);
      if (f16 && !(A.f16 && B.f16)) throw new Error('matmul f16：輸入必須用 uploadF16 上傳');
      if (!f16 && (A.f16 || B.f16)) throw new Error('matmul：f16 句柄必須帶 fl.f16');
      const v4 = !f16 && core.mmTileVec4Ok(M, K, N, flags);
      const v4t = !f16 && flags !== 0 && MMG.mmVec4TOk(M, K, N);
      const uni = new ArrayBuffer(32); new Uint32Array(uni).set(core.mmTileWords(M, K, N, flags, 1));
      const code = f16 ? MM_F16_CODE : (v4 ? MM_VEC4_CODE : (v4t ? MM_VEC4T_CODE[flags] : MM_TILED_CODE));
      dispatch(code, [A.buf, B.buf, y], uni, core.mmTileDispatch(M, N, 1));
      return { buf: y, n: M * N };
    },
    // 逐元素（同一命令編碼器內，不回讀）：axpy＝x + s·y、mul＝x·y、scal＝s·x
    axpy(x, y, s) { const o = storage(x.n); const uni = new ArrayBuffer(16); new Uint32Array(uni, 0, 1)[0] = x.n; new Float32Array(uni, 4, 1)[0] = s; dispatch(WGSL_AXPY_B, [x.buf, y.buf, o], uni, Math.ceil(x.n / 64)); return { buf: o, n: x.n }; },
    mul(x, y) { const o = storage(x.n); const uni = new ArrayBuffer(16); new Uint32Array(uni, 0, 1)[0] = x.n; dispatch(WGSL_MUL_B, [x.buf, y.buf, o], uni, Math.ceil(x.n / 64)); return { buf: o, n: x.n }; },
    scal(x, s) { const o = storage(x.n); const uni = new ArrayBuffer(16); new Uint32Array(uni, 0, 1)[0] = x.n; new Float32Array(uni, 4, 1)[0] = s; dispatch(WGSL_SCAL_B, [x.buf, o], uni, Math.ceil(x.n / 64)); return { buf: o, n: x.n }; },
    // 交叉熵（O8）：logits 是 T×V 的句柄，tgt 是 uploadU32 的句柄；回傳 dl（T×V，已乘 invT）與 rows（T，未除 T）
    crossEntropy(logits, tgt, T, V, invT) {
      const dl = storage(T * V), rows = storage(T);
      const uni = new ArrayBuffer(16); new Uint32Array(uni, 0, 2).set([T, V]); new Float32Array(uni, 8, 1)[0] = invT;
      dispatch(WGSL_CE, [logits.buf, tgt.buf, dl, rows], uni, T);
      return { dl: { buf: dl, n: T * V }, rows: { buf: rows, n: T } };
    },
    // O7 融合：單列 RMSNorm＋動態量化，一次派發。回傳 { y: {buf,n}（正規化後的 f32）, q: {buf,n,st}（i32 xq；st＝[mn,mx,scale,zp]） }
    rmsQuantFused(x, g, d, eps) {
      const y = storage(d), q = storage(d), st = storage(4);
      const uni = new ArrayBuffer(16); new Uint32Array(uni, 0, 1)[0] = d; new Float32Array(uni, 4, 1)[0] = eps;
      dispatch(WGSL_RMSQ_FUSED, [x.buf, g.buf, y, q, st], uni, 1);
      return { y: { buf: y, n: d }, q: { buf: q, n: d, st: { buf: st, n: 4 } } };
    },
    // 對照用（O7）：單列 RMSNorm 並行版（一次派發，只輸出 f32）
    rmsParallel(x, g, d, eps) {
      const y = storage(d);
      const uni = new ArrayBuffer(16); new Uint32Array(uni, 0, 1)[0] = d; new Float32Array(uni, 4, 1)[0] = eps;
      dispatch(WGSL_RMS_PAR, [x.buf, g.buf, y], uni, 1);
      return { buf: y, n: d };
    },
    // 動態量化：回傳 { buf, n }（i32 的 xq，已扣 zero point）與 st（[mn, mx, scale, zp] 的句柄，讀回用 read([[st, 4]])）
    quantizeDyn(x) {
      const n = x.n;
      const st = storage(4), q = storage(n);
      const u1 = new ArrayBuffer(16); new Uint32Array(u1, 0, 1)[0] = n;
      dispatch(WGSL_QDYN_STATS, [x.buf, st], u1, 1);
      dispatch(WGSL_QDYN, [x.buf, st, q], u1, Math.ceil(n / 64));
      return { buf: q, n: n, st: { buf: st, n: 4 } };
    },
    // 分段提交（XL 防止裝置遺失）：把目前已排好的命令送出去，開一個新的命令編碼器繼續排。
    // 之後的運算排在這次提交之後執行（佇列依序），所以中間緩衝區不在這裡歸還，留到最後一次提交才歸還。
    // 每一段的 GPU 時間都要夠短（Windows 的 GPU 逾時約 2 秒）；呼叫端決定切點。
    flush() {
      if (submitted) throw new Error('批次已經提交，不能再分段');
      if (ts) { ts.flushAt = ts.flushAt || []; ts.flushAt.push(ts.labels.length); }
      dev.queue.submit([enc.finish()]);
      stats.submits++;
      enc = dev.createCommandEncoder();
    },
    // 只提交、不讀回（P1c-2）：命令排進佇列後立刻返回，不等 GPU 完成。之後的批次排在它後面執行。
    // 用在「不需要讀回數值」的步：權重、動量、裁剪係數都留在 GPU，省下每步的映射等待。
    submit() {
      if (submitted) throw new Error('批次已經提交過');
      submitted = true;
      dev.queue.submit([enc.finish()]);
      stats.submits++;
      for (const t of temps) pool.release(t);
      temps.length = 0;
    },
    // 一次 submit，整批的回讀都在這裡；specs = [[handle, n], ...]，回傳 Float32Array 陣列
    async read(specs) {
      if (submitted) throw new Error('批次已經提交過');
      submitted = true;
      const rbs = specs.map(([h, n]) => {
        const rb = pool.acquire(Math.max(4, n * 4), USAGE.MAP_READ | USAGE.COPY_DST);
        enc.copyBufferToBuffer(h.buf, 0, rb, 0, n * 4);
        return rb;
      });
      const K = ts ? ts.labels.length : 0;
      if (ts && K > 0) {
        enc.resolveQuerySet(ts.qs, 0, 2 * K, ts.resolveBuf, 0);
        enc.copyBufferToBuffer(ts.resolveBuf, 0, ts.readBuf, 0, 8 * 2 * K);
      }
      dev.queue.submit([enc.finish()]);
      stats.submits++;
      if (ts && K > 0) {
        await ts.readBuf.mapAsync(1);
        const t = new BigUint64Array(ts.readBuf.getMappedRange().slice(0, 8 * 2 * K));
        ts.readBuf.unmap();
        ts.ns = [];
        for (let k = 0; k < K; k++) ts.ns.push(Number(t[2 * k + 1] - t[2 * k]));
      }
      // 命令已排進佇列，中間緩衝區可以歸還（之後的重用排在這次提交之後）
      for (const t of temps) pool.release(t);
      temps.length = 0;
      const out = [];
      for (let i = 0; i < rbs.length; i++) {
        const rb = rbs[i], n = specs[i][1];
        await rb.mapAsync(1);
        // 池裡的緩衝區可能比要求的大（分桶），只取前 n 個值
        out.push(new Float32Array(rb.getMappedRange().slice(0, n * 4)));
        rb.unmap();
        pool.release(rb);
        stats.readbacks++;
      }
      return out;
    },
    // 給其他模組（infer_ops 的批次 q8mm）用的底層介面：配置輸出、以指定的儲存緩衝區與 uniform 派發一個核心
    alloc(n) { return { buf: storage(n), n: n }; },
    dispatchRaw(code, bindBufs, uniform, groups) { dispatch(code, bindBufs, uniform, groups); },
    stats: stats,
  };
  return b;
}

// 訓練器用的運算介面（lora_ref_train.js 的 lossAndGradsAsync／adamStepAsync 接受的 ops）。
// 每次呼叫都走三層降級（T1 → T3 → cpu-js），並把實際使用的層記在 stats 裡，給後端選單與測試用。
function trainerOps(opts) {
  const o = opts || {};
  const stats = { calls: 0, layers: {}, last: null };
  const rec = (op, info) => {
    stats.calls++;
    const key = op + ':' + info.layer;
    stats.layers[key] = (stats.layers[key] || 0) + 1;
    stats.last = info;
  };
  return {
    stats: stats,
    rmsnorm: async (x, g, T, d, eps) => { const r = await rmsnorm(x, g, T, d, eps, o); rec('rmsnorm', r.info); return r.result; },
    softmax: async (x, rows, cols) => { const r = await softmax(x, rows, cols, o); rec('softmax', r.info); return r.result; },
    silu: async (x) => { const r = await silu(x, o); rec('silu', r.info); return r.result; },
    rope: async (x, T, H, hd, dir) => { const r = await rope(x, T, H, hd, dir, o); rec('rope', r.info); return r.result; },
    adamw: async (p, g, m, v, t, lr, b1, b2, eps, wd) => { const r = await adamw(p, g, m, v, t, lr, b1, b2, eps, wd, o); rec('adamw', r.info); return r.result; },
  };
}

module.exports = { ROPE_CONVENTION, ropeRef, trainerOps, crossEntropy, crossEntropyRef, WGSL_CE, f32ToF16Bits, f16ToF32, WGSL_AXPY_B, WGSL_MUL_B, WGSL_SCAL_B, MM_F16_CODE, rmsnormRef, rmsnorm, softmaxRef, softmax, siluRef, silu, ropeRef, rope, adamwCore, adamwRef, adamw, createBatch, runWgsl, getDevice, getGl, glSupport, glRun, tryLayers, nnBackendInfo, withMeasureLock, measureLockState, requestExclusiveGpu, registerIdleGpuHolder, NN_OPS, WGSL_RMSNORM, WGSL_SOFTMAX, WGSL_SILU, WGSL_ROPE, WGSL_ADAMW, WGSL_RMSQ_FUSED, NOTE_T3 };
