/** Logic engine for ULTRON terminal — deterministic local logic solving.
 *
 * Supports propositional logic with variables p, q, r, s and operators:
 *   NOT: ! ¬   AND: && ∧   OR: || ∨   IMPLIES: →   IFF: ↔
 *
 * No AI, no backend, no guessing — pure deterministic computation in the browser.
 */

const LOGIC_VARIABLES = ['p', 'q', 'r', 's', 't', 'u'];
const LOGIC_OPS = {
  '!': 'NOT', '¬': 'NOT',
  '&&': 'AND', '∧': 'AND', '&': 'AND',
  '||': 'OR', '∨': 'OR', '|': 'OR',
  '→': 'IMPLIES', '=>': 'IMPLIES', '->': 'IMPLIES',
  '↔': 'IFF', '<=>': 'IFF', '<->': 'IFF',
};

// ---------------------------------------------------------------------------
// Tokenizer
// ---------------------------------------------------------------------------

function tokenizeLogic(source) {
  const tokens = [];
  let i = 0;
  while (i < source.length) {
    const ch = source[i];
    if (/\s/.test(ch)) { i++; continue; }

    // Multi-char operators
    const two = source.slice(i, i + 2);
    if (LOGIC_OPS[two]) { tokens.push({ type: 'OP', value: two }); i += 2; continue; }

    // Single-char operators
    if (LOGIC_OPS[ch]) { tokens.push({ type: 'OP', value: ch }); i++; continue; }

    // Parentheses
    if (ch === '(' || ch === ')') { tokens.push({ type: 'PAREN', value: ch }); i++; continue; }

    // Variables (single lowercase letter p-t)
    if (/[ptuqs]/.test(ch)) { tokens.push({ type: 'VAR', value: ch }); i++; continue; }

    // True/False
    const word = source.slice(i, i + 5);
    if (word === 'true' || word === 'false') { tokens.push({ type: 'BOOL', value: word }); i += word.length; continue; }
    if (word.startsWith('true')) { tokens.push({ type: 'BOOL', value: 'true' }); i += 4; continue; }
    if (word.startsWith('false')) { tokens.push({ type: 'BOOL', value: 'false' }); i += 5; continue; }

    throw new Error('Unexpected character in logic expression: ' + JSON.stringify(ch));
  }
  return tokens;
}

// ---------------------------------------------------------------------------
// Parser (recursive descent)
// Grammar:
//   expr := iff
//   iff := implies ('↔' | '<=>' | '<->') implies | implies
//   implies := or ('→' | '=>' | '->') or | or
//   or := and ('||' | '∨' | '|') and | and
//   and := not ('&&' | '∧' | '&') not | not
//   not := '!' | '¬' not | primary
//   primary := 'p' | 'q' | 'r' | 's' | 'true' | 'false' | '(' expr ')'
// ---------------------------------------------------------------------------

function parseLogic(tokens) {
  let pos = 0;
  function peek() { return pos < tokens.length ? tokens[pos] : null; }
  function consume() { return tokens[pos++]; }

  function parseExpr() { return parseIff(); }
  function parseIff() {
    let left = parseImplies();
    while (true) {
      const t = peek();
      if (t && t.type === 'OP' && (t.value === '↔' || t.value === '<=>' || t.value === '<->')) {
        consume();
        const right = parseImplies();
        left = { type: 'BIN', op: 'IFF', left, right };
      } else break;
    }
    return left;
  }
  function parseImplies() {
    let left = parseOr();
    while (true) {
      const t = peek();
      if (t && t.type === 'OP' && (t.value === '→' || t.value === '=>' || t.value === '->')) {
        consume();
        const right = parseOr();
        left = { type: 'BIN', op: 'IMPLIES', left, right };
      } else break;
    }
    return left;
  }
  function parseOr() {
    let left = parseAnd();
    while (true) {
      const t = peek();
      if (t && t.type === 'OP' && (t.value === '||' || t.value === '∨' || t.value === '|')) {
        consume();
        const right = parseAnd();
        left = { type: 'BIN', op: 'OR', left, right };
      } else break;
    }
    return left;
  }
  function parseAnd() {
    let left = parseNot();
    while (true) {
      const t = peek();
      if (t && t.type === 'OP' && (t.value === '&&' || t.value === '∧' || t.value === '&')) {
        consume();
        const right = parseNot();
        left = { type: 'BIN', op: 'AND', left, right };
      } else break;
    }
    return left;
  }
  function parseNot() {
    const t = peek();
    if (t && t.type === 'OP' && (t.value === '!' || t.value === '¬')) {
      consume();
      return { type: 'UN', op: 'NOT', operand: parseNot() };
    }
    return parsePrimary();
  }
  function parsePrimary() {
    const t = peek();
    if (!t) throw new Error('Unexpected end of logic expression');
    if (t.type === 'VAR') { consume(); return { type: 'VAR', value: t.value }; }
    if (t.type === 'BOOL') { consume(); return { type: 'BOOL', value: t.value === 'true' }; }
    if (t.type === 'PAREN' && t.value === '(') {
      consume();
      const node = parseExpr();
      const closing = consume();
      if (!closing || closing.type !== 'PAREN' || closing.value !== ')')
        throw new Error('Expected closing parenthesis');
      return node;
    }
    throw new Error('Unexpected token in logic expression: ' + JSON.stringify(t.value));
  }

  const ast = parseExpr();
  if (pos < tokens.length) throw new Error('Unexpected trailing tokens in logic expression');
  return ast;
}

export function parseLogicExpression(source) {
  const tokens = tokenizeLogic(source);
  return parseLogic(tokens);
}

// ---------------------------------------------------------------------------
// Evaluator
// ---------------------------------------------------------------------------

function evaluateNode(node, assignment) {
  if (node.type === 'BOOL') return node.value;
  if (node.type === 'VAR') {
    if (!(node.value in assignment)) throw new Error('Unassigned variable: ' + node.value);
    return assignment[node.value];
  }
  if (node.type === 'UN') {
    const v = evaluateNode(node.operand, assignment);
    if (node.op === 'NOT') return !v;
    throw new Error('Unknown unary operator: ' + node.op);
  }
  if (node.type === 'BIN') {
    const l = evaluateNode(node.left, assignment);
    const r = evaluateNode(node.right, assignment);
    switch (node.op) {
      case 'AND': return l && r;
      case 'OR': return l || r;
      case 'IMPLIES': return !l || r;
      case 'IFF': return l === r;
      default: throw new Error('Unknown binary operator: ' + node.op);
    }
  }
  throw new Error('Unknown node type: ' + node.type);
}

export function getLogicVariables(ast) {
  const vars = new Set();
  function collect(node) {
    if (node.type === 'VAR') vars.add(node.value);
    else if (node.type === 'UN') collect(node.operand);
    else if (node.type === 'BIN') { collect(node.left); collect(node.right); }
  }
  collect(ast);
  return [...vars].sort();
}

export function evaluateLogicExpression(ast, assignment) {
  return evaluateNode(ast, assignment);
}

// ---------------------------------------------------------------------------
// Truth table
// ---------------------------------------------------------------------------

export function truthTable(source) {
  const ast = parseLogicExpression(source);
  const vars = getLogicVariables(ast);
  const rows = [];
  const n = vars.length;

  for (let i = 0; i < (1 << n); i++) {
    const assignment = {};
    for (let j = 0; j < n; j++) {
      assignment[vars[j]] = Boolean((i >> (n - 1 - j)) & 1);
    }
    const result = evaluateNode(ast, assignment);
    rows.push({ assignment, result });
  }

  const results = rows.map(r => r.result);
  const allTrue = results.every(Boolean);
  const allFalse = results.every(v => !v);
  const classification = allTrue ? 'tautology' : allFalse ? 'contradiction' : 'contingency';

  return { vars, rows, classification, allTrue, allFalse };
}

// ---------------------------------------------------------------------------
// Logical equivalence
// ---------------------------------------------------------------------------

export function areEquivalent(expr1, expr2) {
  const t1 = truthTable(expr1);
  const t2 = truthTable(expr2);
  if (t1.vars.join(',') !== t2.vars.join(',')) return false;
  for (let i = 0; i < t1.rows.length; i++) {
    if (t1.rows[i].result !== t2.rows[i].result) return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Knights and knaves solver
// ---------------------------------------------------------------------------
// Each person is either a knight (always tells truth) or a knave (always lies).
// A statement by person X is true iff X is a knight.

export function solveKnightsAndKnaves(statements) {
  // statements: array of { name: string, says: string (logic expression referencing isKnight(name)) }
  // We use isKnight(name) as a variable meaning "name is a knight"
  const names = [...new Set(statements.map(s => s.name))];
  const n = names.length;
  const solutions = [];

  for (let mask = 0; mask < (1 << n); mask++) {
    const isKnight = {};
    for (let i = 0; i < n; i++) isKnight[names[i]] = Boolean((mask >> i) & 1);

    let consistent = true;
    for (const stmt of statements) {
      // Replace isKnight(name) with the actual boolean value
      let expr = stmt.says;
      for (const name of names) {
        const re = new RegExp('isKnight\\(' + name + '\\)', 'g');
        expr = expr.replace(re, isKnight[name] ? 'true' : 'false');
      }
      try {
        const ast = parseLogicExpression(expr);
        const actualTruth = evaluateNode(ast, {});
        // A knight's statement must be true; a knave's statement must be false
        // So: isKnight(name) === actualTruth
        if (isKnight[stmt.name] !== actualTruth) { consistent = false; break; }
      } catch { consistent = false; break; }
    }

    if (consistent) solutions.push(isKnight);
  }

  return { names, solutions };
}

// ---------------------------------------------------------------------------
// Formatting helpers
// ---------------------------------------------------------------------------

export function formatTruthTable(result) {
  const { vars, rows, classification } = result;
  const header = vars.join(' | ') + ' | result';
  const sep = '-'.repeat(header.length);
  const lines = [header, sep];
  for (const row of rows) {
    const vals = vars.map(v => row.assignment[v] ? 'T' : 'F').join(' | ');
    lines.push(vals + ' | ' + (row.result ? 'T' : 'F'));
  }
  lines.push('');
  lines.push('Classification: ' + classification);
  return lines.join('\n');
}

export function formatKnightsAndKnaves(result) {
  if (result.solutions.length === 0) return 'No consistent solution exists.';
  if (result.solutions.length > 1) return 'Multiple consistent solutions: ' +
    result.solutions.map(s => result.names.map(n => n + '=' + (s[n] ? 'knight' : 'knave')).join(', ')).join('; ');
  const s = result.solutions[0];
  return result.names.map(n => n + ' is a ' + (s[n] ? 'knight' : 'knave')).join(', ');
}
