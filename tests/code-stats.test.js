import test from 'node:test';
import assert from 'node:assert/strict';
import {
  aggregateSourceFiles,
  countSourceText,
  languageForPath,
  shouldIncludeSource
} from '../tools/code-stats.mjs';

test('counts logical lines without treating a terminal newline as a blank line', () => {
  assert.deepEqual(countSourceText('const x = 1;\n\n// note\n', 'JavaScript'), {
    total_lines: 3, code_lines: 1, comment_lines: 1, blank_lines: 1
  });
  assert.deepEqual(countSourceText('', 'Python'), {
    total_lines: 0, code_lines: 0, comment_lines: 0, blank_lines: 0
  });
  assert.deepEqual(countSourceText('x = 1', 'Python'), {
    total_lines: 1, code_lines: 1, comment_lines: 0, blank_lines: 0
  });
});

test('classifies full-line comments for supported source languages', () => {
  assert.deepEqual(countSourceText('# note\nx = 1\n  # another\n', 'Python'), {
    total_lines: 3, code_lines: 1, comment_lines: 2, blank_lines: 0
  });
  assert.deepEqual(countSourceText('/* block\n * comment\n */\nconst x = 1;\n', 'JavaScript'), {
    total_lines: 4, code_lines: 1, comment_lines: 3, blank_lines: 0
  });
  assert.deepEqual(countSourceText('<!-- markup\ncomment -->\n<div></div>\n', 'HTML'), {
    total_lines: 3, code_lines: 1, comment_lines: 2, blank_lines: 0
  });
  assert.deepEqual(countSourceText('code // inline comment\n', 'JavaScript'), {
    total_lines: 1, code_lines: 1, comment_lines: 0, blank_lines: 0
  });
});

test('includes source files and excludes dependency, generated and build paths', () => {
  for (const path of ['app.js', 'ultron_core/model.py', 'index.html', 'styles.css', 'src/math-engine.ts']) {
    assert.equal(shouldIncludeSource(path), true, path);
  }
  for (const path of [
    'node_modules/pkg/index.js', 'dist/app.js', 'vendor/lib.js',
    'ultron_core/__pycache__/model.py', 'assets/app.min.js',
    'package-lock.json', 'docs/readme.md', 'math-engine.js'
  ]) assert.equal(shouldIncludeSource(path), false, path);
  assert.equal(languageForPath('src/math.ts'), 'TypeScript');
  assert.equal(languageForPath('README.md'), null);
});

test('aggregates totals and language counts without double-counting', () => {
  const stats = aggregateSourceFiles([
    { path: 'src/a.js', content: 'const a = 1;\n// comment\n' },
    { path: 'src/b.py', content: '# comment\nx = 2\n' },
    { path: 'package-lock.json', content: '{\n}\n' }
  ]);
  assert.equal(stats.file_count, 2);
  assert.equal(stats.total_lines, 4);
  assert.equal(stats.code_lines, 2);
  assert.equal(stats.comment_lines, 2);
  assert.equal(stats.blank_lines, 0);
  assert.equal(stats.languages.length, 2);
  assert.equal(stats.languages.reduce((sum, item) => sum + item.total_lines, 0), stats.total_lines);
});
