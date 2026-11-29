/* py_gpu_host.js — Python（numba／cupy 墊片）的 GPU 宿主：實作 _fa_gpu.call(op, argsJson) 協定。
 *
 * 協定（與 python/fa_gpu.py 的 _rpc 相同）：
 *   call(op, argsJson) → 回傳 JSON 字串 {ok:true, result} 或 {ok:false, error}
 *   op = "info"    → 後端資訊（hasWebGPU、hasAdapter、deviceReady、probeReason）
 *   op = "kernel"  → 執行 numba 轉譯出的 WGSL：{wgsl, groups, bindings:[{name,dtype:'f32'|'i32',n,write,b64|list}], b64out}
 *                    回傳 {ran, layer, reason, outputs:{name:{b64}}}；不能在 GPU 執行時 ran:false 並附原因。
 *   op = "call"    → cudaweb 操作（目前只實作 matmul，需由呼叫端注入 matmul(A,B,m,k,n)）
 *
 * 這個檔不依賴 FloatingAssistant。宿主頁面負責建立 Pyodide 並註冊：
 *   pyodide.registerJsModule('_fa_gpu', createPyGpuHost({ navigator, matmul }))
 * 沒有 WebGPU 時 info 回報 hasWebGPU:false，kernel 回報 ran:false 與原因（Python 端會在 CPU 執行並印出原因）。
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.FaPyGpuHost = factory();
}(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  const USAGE_STORAGE = 0x0080, USAGE_COPY_SRC = 0x0004, USAGE_COPY_DST = 0x0008, USAGE_MAP_READ = 0x0001;

  function b64ToU8(s) { const bin = atob(s), u8 = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i); return u8; }
  function u8ToB64(u8) { let s = ''; const CH = 0x8000; for (let i = 0; i < u8.length; i += CH) s += String.fromCharCode.apply(null, u8.subarray(i, i + CH)); return btoa(s); }

  function createPyGpuHost(opts) {
    const o = opts || {};
    const nav = o.navigator || (typeof navigator !== 'undefined' ? navigator : null);
    let devP = null;
    const device = () => {
      if (!devP) {
        devP = (async () => {
          if (!nav || !nav.gpu) throw new Error('瀏覽器沒有 WebGPU（navigator.gpu）');
          const ad = await nav.gpu.requestAdapter(); if (!ad) throw new Error('requestAdapter 回傳 null');
          return { dev: await ad.requestDevice(), adapterInfo: ad.info || {} };
        })().catch((e) => { devP = null; throw e; });
      }
      return devP;
    };

    async function info() {
      if (o.disabled) return { hasWebGPU: false, hasAdapter: false, deviceReady: false, adapter: '', probeReason: '已停用 GPU（CPU 基準模式）', f64Mode: 'auto' };
      try {
        const d = await device();
        return { hasWebGPU: true, hasAdapter: true, deviceReady: true, adapter: String(d.adapterInfo.description || d.adapterInfo.device || ''), probeReason: '', f64Mode: 'auto' };
      } catch (e) {
        return { hasWebGPU: !!(nav && nav.gpu), hasAdapter: false, deviceReady: false, adapter: '', probeReason: String((e && e.message) || e), f64Mode: 'auto' };
      }
    }

    // 在 WebGPU 執行 WGSL：binding 索引＝bindings 的順序；每個陣列一個 storage buffer。
    async function runKernel(a) {
      if (o.disabled) return { ran: false, layer: 'CPU', reason: '已停用 GPU（CPU 基準模式）', outputs: {} };
      let d;
      try { d = (await device()).dev; } catch (e) { return { ran: false, layer: 'none', reason: String((e && e.message) || e), outputs: {} }; }
      const bindings = a.bindings || [];
      const bufs = [], entries = [];
      const sizes = [];
      try {
        for (let i = 0; i < bindings.length; i++) {
          const b = bindings[i], n = Number(b.n) || 0, isI32 = b.dtype === 'i32';
          const elemBytes = 4;
          let data;
          if (typeof b.b64 === 'string') data = b64ToU8(b.b64);
          else if (Array.isArray(b.list)) data = new Uint8Array((isI32 ? Int32Array.from(b.list) : Float32Array.from(b.list)).buffer);
          else data = new Uint8Array(n * elemBytes);
          const size = Math.max(n * elemBytes, 4);
          const buf = d.createBuffer({ size, usage: USAGE_STORAGE | USAGE_COPY_SRC | USAGE_COPY_DST });
          if (data.byteLength) d.queue.writeBuffer(buf, 0, data.buffer, data.byteOffset, Math.min(data.byteLength, size));
          bufs.push(buf); sizes.push({ size, name: String(b.name), n, isI32, write: !!b.write });
          entries.push({ binding: i, resource: { buffer: buf } });
        }
        const module = d.createShaderModule({ code: String(a.wgsl || '') });
        const pipeline = d.createComputePipeline({ layout: 'auto', compute: { module, entryPoint: 'main' } });
        const bg = d.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries });
        const enc = d.createCommandEncoder();
        const pass = enc.beginComputePass(); pass.setPipeline(pipeline); pass.setBindGroup(0, bg);
        const g = a.groups || [1, 1];
        pass.dispatchWorkgroups(Number(g[0]) || 1, Number(g[1]) || 1, 1); pass.end();
        // 讀回所有可寫的陣列
        const reads = [];
        for (let i = 0; i < bufs.length; i++) {
          if (!sizes[i].write) continue;
          const st = d.createBuffer({ size: sizes[i].size, usage: USAGE_MAP_READ | USAGE_COPY_DST });
          enc.copyBufferToBuffer(bufs[i], 0, st, 0, sizes[i].size);
          reads.push({ i, st });
        }
        d.queue.submit([enc.finish()]);
        const outputs = {};
        for (const r of reads) {
          await r.st.mapAsync(GPUMapMode_READ);
          const bytes = new Uint8Array(r.st.getMappedRange().slice(0));
          r.st.unmap();
          outputs[sizes[r.i].name] = { b64: u8ToB64(bytes.subarray(0, sizes[r.i].n * 4)) };
        }
        return { ran: true, layer: 'WebGPU（T1，numba 核心已編譯成 WGSL）', reason: '', outputs };
      } catch (e) {
        return { ran: false, layer: 'WebGPU', reason: 'WGSL 執行失敗：' + String((e && e.message) || e), outputs: {} };
      } finally {
        for (const b of bufs) { try { b.destroy(); } catch (_) {} }
      }
    }

    const GPUMapMode_READ = 1; // GPUMapMode.READ

    async function dispatch(name, a) {
      if (name === 'info') return info();
      if (name === 'kernel') return runKernel(a);
      if (name === 'call') {
        const op = String(a.op || '');
        if (op !== 'matmul') throw new Error('cudaweb 操作沒有實作：' + op + '（目前宿主只有 matmul）');
        if (typeof o.matmul !== 'function') throw new Error('宿主沒有注入 matmul（cudaweb 執行期）');
        const args = a.args || {};
        const r = await o.matmul(args.a, args.b, args.m, args.k, args.n);
        return { result: Array.from(r.result || r), layer: 'cudaweb', reason: '' };
      }
      throw new Error('未知的 GPU 操作：' + name);
    }

    return {
      // Pyodide registerJsModule 的 call：回傳 JSON 字串
      call: async (op, argsJson) => {
        try {
          const a = JSON.parse(String(argsJson || '{}'));
          return JSON.stringify({ ok: true, result: await dispatch(String(op), a) });
        } catch (e) { return JSON.stringify({ ok: false, error: String((e && e.message) || e) }); }
      },
      // 非同步提交：本宿主沒有實作（Python 端的 aop 會回報錯誤，不會靜默）
      aop: async (name) => JSON.stringify({ ok: false, error: '本宿主沒有實作非同步操作：' + String(name) }),
    };
  }

  return { createPyGpuHost };
}));
