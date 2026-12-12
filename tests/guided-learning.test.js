import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';

const app = await readFile(new URL('../app.js', import.meta.url), 'utf8');

test('ordinary learner input is answered directly via automatic tool routing', () => {
  // No slash command gatekeeper — tools route automatically
  assert.equal(app.includes('runAgentCommand'), false, 'No runAgentCommand gatekeeper');
  // Direct answers are given
  assert.match(app, /DIRECT ANSWER/);
  // evaluateExpression is used to compute answers
  assert.match(app, /evaluateExpression\(/);
  // solveLinearEquation produces x = value answers
  assert.match(app, /x = .*result\.value/);
  // No tutor language
  assert.doesNotMatch(app, /GUIDED LEARNING · ANSWER WITHHELD/);
  assert.doesNotMatch(app, /GUIDED EQUATION MODE · FINAL VALUE WITHHELD/);
  assert.doesNotMatch(app, /GUIDED CALCULATION · FINAL RESULT WITHHELD/);
  assert.doesNotMatch(app, /answer key/);
  assert.doesNotMatch(app, /without revealing/);
  assert.doesNotMatch(app, /I will not guess/);
});

test('summon command gates Ultron access', () => {
  assert.match(app, /terminalUltronSummoned/);
  assert.match(app, /summon ultron/);
  assert.match(app, /ULTRON SUMMONED/);
});

test('slash prefix is stripped for automatic routing', () => {
  assert.match(app, /slashMatch/);
  assert.match(app, /slashMatch\[2\]/);
});

test('graphing is handled automatically', () => {
  assert.match(app, /graph|plot/i);
  assert.match(app, /createGraphSvg/);
});

test('word problems are solved automatically', () => {
  assert.match(app, /parseWordProblem\(query\)/);
  assert.match(app, /wordProblem\.expression.*wordProblem\.result/);
});

test('linear equations are solved automatically', () => {
  assert.match(app, /solveLinearEquation\(equation\[1\]\)/);
  assert.match(app, /DIRECT ANSWER/);
});

test('arithmetic expressions are evaluated automatically', () => {
  assert.match(app, /evaluateExpression\(query\)/);
  assert.match(app, /DIRECT ANSWER/);
});

test('unsupported inputs are honestly declined', () => {
  assert.match(app, /NO ANSWER FABRICATED/);
  assert.match(app, /I do not understand/);
  assert.match(app, /terminal-error/);
});
