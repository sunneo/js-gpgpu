'use strict';
// 移植自 diffusers v0.35.2 的位置表與初始化（ops/pixart_init.js）：
//   1. 位置表對 diffusers（pip 版）PixArt 的 pos_embed.pos_embed 緩衝區逐元素 1e-6 內一致（tools/pixart_fixture.json）。
//   2. 初始化的名稱與形狀與 diffusers 的 state_dict 相同（文字嵌入表與 null 嵌入除外，那是本專案加的）；分布的統計檢定在 studio 的 tests/core/diffusion_port_init_test.js。
const assert = require('assert');
const INIT = require('./pixart_init.js');
const LD = require('./pixart_load.js');
const fx = require('../tools/pixart_fixture.json');
const pos = INIT.pixartPos(fx.D, fx.H, fx.P);
const want = fx.state_dict['pos_embed.pos_embed'].data;
assert.strictEqual(pos.length, want.length);
let worst = 0; for (let i = 0; i < want.length; i++) worst = Math.max(worst, Math.abs(pos[i] - want[i]));
assert.ok(worst < 1e-6, '位置表與 diffusers 不一致：' + worst);
const meta = { D: fx.D, heads: fx.heads, hd: fx.hd, L: fx.L, C: fx.C, P: fx.P, N: fx.N, vocab: 13 };
const r = INIT.initPixart(meta, fx.H, 1);
const diffusersKeys = Object.keys(fx.state_dict).filter((k) => k !== 'pos_embed.pos_embed' && !/^text_/.test(k));
diffusersKeys.forEach((k) => { assert.ok(r.sd[k], '缺鍵：' + k); assert.deepStrictEqual(r.sd[k].shape, fx.state_dict[k].shape, '形狀：' + k); });
Object.keys(r.sd).filter((k) => !/^text_/.test(k)).forEach((k) => assert.ok(diffusersKeys.indexOf(k) >= 0, '多出的鍵：' + k));
LD.loadPixart(r.sd, Object.assign({ pos: r.pos }, meta));   // 載入器能吃
console.log('PixArt 位置表（對 diffusers，最大誤差 ' + worst.toExponential(2) + '）與初始化的名稱形狀 通過');
