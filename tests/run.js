'use strict';
// js-gpgpu 測試執行器：遞迴執行 core、ops、opencl、cudaweb、platform、tools 底下所有 *_test.js 與 *.test.js，每個檔一個子行程，結束碼 0 即通過。
// 只跑 js-gpgpu 內的檔案，不 require 任何宿主（FloatingAssistant、studio）。
// 用法：node tests/run.js [--only 檔名片段]
const fs = require('fs');
const path = require('path');
const { spawnSync } = require('child_process');

const root = path.join(__dirname, '..');
const only = process.argv.includes('--only') ? process.argv[process.argv.indexOf('--only') + 1] : null;
const SKIP = new Set(['.git', 'node_modules', 'examples', 'extensions', 'tests']);

function walk(dir, out) {
  for (const f of fs.readdirSync(dir)) {
    const p = path.join(dir, f);
    if (fs.statSync(p).isDirectory()) { if (!SKIP.has(f)) walk(p, out); continue; }
    if (/(_test\.js|\.test\.js)$/.test(f) && (!only || f.includes(only))) out.push(p);
  }
  return out;
}
const files = walk(root, []).sort();

let pass = 0;
const failed = [];
for (const p of files) {
  const rel = path.relative(root, p).split(path.sep).join('/');
  const r = spawnSync(process.execPath, [p], { cwd: path.dirname(p), encoding: 'utf8', timeout: 300000 });
  if (r.status === 0) pass++;
  else failed.push({ file: rel, status: r.status, signal: r.signal, tail: String((r.stderr || '') + (r.stdout || '')).trim().split('\n').slice(-3).join(' | ') });
  process.stdout.write((r.status === 0 ? 'PASS ' : 'FAIL ') + rel + '\n');
}
console.log('\n' + pass + ' / ' + files.length + ' 通過');
for (const x of failed) console.log('FAIL ' + x.file + ' status=' + x.status + ' signal=' + x.signal + ' ' + x.tail.slice(0, 300));
process.exit(failed.length ? 1 : 0);
