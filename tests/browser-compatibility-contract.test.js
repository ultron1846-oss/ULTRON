import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
const read = path => readFile(new URL('../' + path, import.meta.url), 'utf8');

test('console shell declares mobile viewport and keeps a visible startup fallback', async () => {
  const html = await read('index.html');
  assert.match(html, /name="viewport"[^>]*viewport-fit=cover/);
  assert.match(html, /window\.addEventListener\('error'/);
  assert.match(html, /window\.addEventListener\('unhandledrejection'/);
  assert.match(html, /terminal-output/);
});

test('responsive styles cover narrow portrait and landscape viewports', async () => {
  const css = await read('styles.css');
  assert.match(css, /@media\(max-width:900px\)/);
  assert.match(css, /@media\(max-width:900px\) and \(orientation:landscape\)/);
  assert.match(css, /min-width:0/);
  assert.match(css, /max-width:100%/);
  assert.match(css, /env\(safe-area-inset-bottom\)/);
});

test('touch controls meet the 44px minimum and keyboard focus is visible', async () => {
  const css = await read('styles.css');
  const html = await read('index.html');
  assert.match(css, /min-height:44px/);
  assert.match(css, /:focus-visible/);
});

test('console supports keyboard dismissal and Escape key', async () => {
  const app = await read('app.js');
  assert.match(app, /event\.key === 'Escape'/);
});
