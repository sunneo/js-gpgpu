'use strict';
// node ops/mm_force_test.js — 矩陣乘的強制指定遵守派發（O9）。假儲存，不需要 GPU。
// 強制（窗格寫進 kernel_race 快取的 overrides.matmul）優先於競賽勝者與規則；不適用、不認得、或 gpu_core 沒有對應核心的強制忽略並回報原因。
const assert = require('assert');
const KS = require('../core/kernel_select.js');
const mm = require('./mm_ops.js');

let pass = 0;
function t(name, fn) { fn(); pass++; console.log('ok   ' + name); }

// 假儲存：與 localStorage 同介面（getItem／setItem）
function store(overrides, entries) {
  const d = {};
  d[KS.WINNER_KEY] = JSON.stringify({ v: 1, entries: entries || {}, overrides: overrides || {} });
  return { getItem: (k) => (k in d ? d[k] : null), setItem: (k, v) => { d[k] = String(v); } };
}
const SH = { M: 64, K: 1024, N: 1024 };          // 三個變體都適用（vec4 要 K、N 為 4 的倍數）
const SH_K6 = { M: 64, K: 6, N: 1024 };          // K 不是 4 的倍數：mm_vec4_f32 不適用
const keyOf = (sh) => KS.cacheKey('unknown', 'matmul', sh, null);   // mm_ops 預設 adapter 與 caps（node）
const winners = (pairs) => mm.setMatmulWinners(pairs.map(([sh, id]) => ({ key: keyOf(sh), value: { id: id, median: 1, timings: {} } })));

t('沒有強制：只有競賽勝者會派發，狀態為 null', () => {
  mm.setOverrideStorage(store({}));
  winners([[SH, 'mm_vec4_f32']]);
  assert.strictEqual(mm.runtimeWinnerFor(64, 1024, 1024), 'mm_vec4_f32');
  assert.strictEqual(mm.matmulForceStatus(), null);
});

t('強制優先於勝者：強制 mm_tiled_f32 時派發用它（即使勝者是 vec4）', () => {
  mm.setOverrideStorage(store({ matmul: 'mm_tiled_f32' }));
  winners([[SH, 'mm_vec4_f32']]);
  assert.strictEqual(mm.runtimeWinnerFor(64, 1024, 1024), 'mm_tiled_f32');
  assert.deepStrictEqual(mm.matmulForceStatus(), { id: 'mm_tiled_f32', applied: true, reason: '強制指定' });
  assert.strictEqual(mm.pickMatmulKernel(64, 1024, 1024, {}).source, 'forced');
});

t('強制優先於規則：沒有勝者時，強制 mm_vec4_f32 仍然派發它', () => {
  mm.setOverrideStorage(store({ matmul: 'mm_vec4_f32' }));
  winners([]);
  assert.strictEqual(mm.runtimeWinnerFor(64, 1024, 1024), 'mm_vec4_f32');
  assert.strictEqual(mm.matmulForceStatus().applied, true);
});

t('取消強制後回到勝者', () => {
  mm.setOverrideStorage(store({ matmul: 'mm_tiled_f32' }));
  winners([[SH, 'mm_vec4_f32']]);
  assert.strictEqual(mm.runtimeWinnerFor(64, 1024, 1024), 'mm_tiled_f32');
  mm.setOverrideStorage(store({}));                 // 窗格取消強制：覆蓋被清掉
  assert.strictEqual(mm.runtimeWinnerFor(64, 1024, 1024), 'mm_vec4_f32');
  assert.strictEqual(mm.matmulForceStatus(), null);
});

t('強制不適用（K 不是 4 的倍數，vec4 不適用）：忽略，回報原因，改用這個形狀的勝者', () => {
  mm.setOverrideStorage(store({ matmul: 'mm_vec4_f32' }));
  winners([[SH_K6, 'mm_tiled_f32']]);
  assert.strictEqual(mm.runtimeWinnerFor(64, 6, 1024), 'mm_tiled_f32');
  const st = mm.matmulForceStatus();
  assert.strictEqual(st.applied, false);
  assert.strictEqual(st.id, 'mm_vec4_f32');
  assert.ok(/不適用|K/.test(st.reason), st.reason);
});

t('強制 mm_simple_f32（gpu_core 沒有對應核心）：忽略並說明，沒有勝者時回傳 null（規則預設）', () => {
  mm.setOverrideStorage(store({ matmul: 'mm_simple_f32' }));
  winners([]);
  assert.strictEqual(mm.runtimeWinnerFor(64, 1024, 1024), null);
  const st = mm.matmulForceStatus();
  assert.strictEqual(st.applied, false);
  assert.ok(/對應核心/.test(st.reason), st.reason);
});

t('強制 mm_simple_f32 但有 vec4 勝者：忽略強制，派發勝者', () => {
  mm.setOverrideStorage(store({ matmul: 'mm_simple_f32' }));
  winners([[SH, 'mm_vec4_f32']]);
  assert.strictEqual(mm.runtimeWinnerFor(64, 1024, 1024), 'mm_vec4_f32');
  assert.strictEqual(mm.matmulForceStatus().applied, false);
});

t('強制不認得的變體：忽略並寫明「不存在」', () => {
  mm.setOverrideStorage(store({ matmul: 'no_such_variant' }));
  winners([]);
  assert.strictEqual(mm.runtimeWinnerFor(64, 1024, 1024), null);
  assert.ok(/不存在/.test(mm.matmulForceStatus().reason), mm.matmulForceStatus().reason);
});

t('壞掉的儲存（不是 JSON）：當作沒有強制，不丟錯', () => {
  mm.setOverrideStorage({ getItem: () => '{not json', setItem: () => {} });
  winners([[SH, 'mm_vec4_f32']]);
  assert.strictEqual(mm.runtimeWinnerFor(64, 1024, 1024), 'mm_vec4_f32');
  assert.strictEqual(mm.matmulForceStatus(), null);
});

t('儲存改變時會重新讀取（不會卡在舊的強制值）', () => {
  let cur = store({ matmul: 'mm_tiled_f32' });
  mm.setOverrideStorage({ getItem: (k) => cur.getItem(k), setItem: (k, v) => cur.setItem(k, v) });
  winners([[SH, 'mm_vec4_f32']]);
  assert.strictEqual(mm.runtimeWinnerFor(64, 1024, 1024), 'mm_tiled_f32');
  cur = store({ matmul: 'mm_vec4_f32' });
  assert.strictEqual(mm.runtimeWinnerFor(64, 1024, 1024), 'mm_vec4_f32');
});

t('pickMatmulKernel 沒給 overrides 時讀儲存的強制值；明確給的 o.overrides 優先', () => {
  mm.setOverrideStorage(store({ matmul: 'mm_tiled_f32' }));
  winners([]);
  assert.strictEqual(mm.pickMatmulKernel(64, 1024, 1024, {}).id, 'mm_tiled_f32');
  assert.strictEqual(mm.pickMatmulKernel(64, 1024, 1024, { overrides: {} }).source, 'rule');
});

mm.setOverrideStorage(undefined);
console.log(pass + ' 項通過（mm_force）');
