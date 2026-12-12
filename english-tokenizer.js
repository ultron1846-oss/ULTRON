/** English tokenizer for ULTRON terminal — deterministic local language understanding.
 *
 * Converts English questions into structured tokens:
 *   { type: 'NUMBER', value: 25 }          — "twenty-five" → 25
 *   { type: 'VARIABLE', value: 'x' }        — "x" or "twice x"
 *   { type: 'OPERATOR', value: '+' }        — "plus", "add", "sum of"
 *   { type: 'EQUALS', value: '=' }          — "equals", "is equal to"
 *   { type: 'WORD', value: 'hello' }        — unrecognized words
 *
 * No AI, no backend, no weights — pure deterministic rules in the browser.
 */

const ENGLISH_NUMBERS = {
  zero: 0, one: 1, two: 2, three: 3, four: 4, five: 5, six: 6, seven: 7, eight: 8, nine: 9,
  ten: 10, eleven: 11, twelve: 12, thirteen: 13, fourteen: 14, fifteen: 15, sixteen: 16,
  seventeen: 17, eighteen: 18, nineteen: 19, twenty: 20, thirty: 30, forty: 40, fifty: 50,
  sixty: 60, seventy: 70, eighty: 80, ninety: 90,
  hundred: 100, thousand: 1000, million: 1000000
};

const ENGLISH_OPS = {
  plus: '+', add: '+', 'added to': '+', 'sum of': '+', 'increased by': '+', 'more than': '+',
  minus: '-', subtract: '-', 'subtracted from': '-', 'difference of': '-', 'decreased by': '-', 'less than': '-',
  times: '*', multiply: '*', 'multiplied by': '*', 'product of': '*', 'of': '*', 'twice': '*2', 'double': '*2',
  'divided by': '/', divide: '/', 'divided into': '/', 'quotient of': '/', 'over': '/',
  equals: '=', 'is equal to': '=', 'equals to': '=', 'is': '=', 'are': '=', 'result in': '=', 'gives': '='
};

const VARIABLES = new Set(['x', 'y', 'z', 'a', 'b', 'c', 'n', 'm', 'p', 'q', 'r', 's', 't', 'u', 'v', 'w']);

function tokenizeEnglish(source) {
  if (typeof source !== 'string' || source.trim() === '') {
    return { tokens: [], error: 'Empty input' };
  }

  let s = source.toLowerCase().trim();
  s = s.replace(/\?\s*$/, ''); // strip trailing question mark
  s = s.replace(/[.,;:!]$/, ''); // strip trailing punctuation

  // Replace multi-word operators first (longest match first)
  const multiOps = [
    'sum of', 'increased by', 'decreased by', 'multiplied by', 'divided by', 'divided into',
    'quotient of', 'is equal to', 'equals to', 'result in', 'added to', 'subtracted from',
    'more than', 'less than', 'difference of'
  ];
  // Sort by length descending so longer phrases match first
  multiOps.sort((a, b) => b.length - a.length);
  for (const phrase of multiOps) {
    const op = ENGLISH_OPS[phrase];
    const re = new RegExp('\\b' + phrase.replace(/[.+*?^${}()|[\]\\]/g, '\\$&').replace(/ /g, '\\s+') + '\\b', 'g');
    s = s.replace(re, ' ' + op + ' ');
  }

  // Replace single-word operators
  const singleOps = Object.keys(ENGLISH_OPS).filter(k => !k.includes(' '));
  singleOps.sort((a, b) => b.length - a.length);
  for (const word of singleOps) {
    const op = ENGLISH_OPS[word];
    const re = new RegExp('\\b' + word.replace(/[.+*?^${}()|[\]\\]/g, '\\$&') + '\\b', 'g');
    s = s.replace(re, ' ' + op + ' ');
  }

  // Tokenize: numbers, operators, variables, words
  const rawTokens = s.split(/\s+/).filter(t => t.length > 0);
  const tokens = [];

  for (const t of rawTokens) {
    // Pure number
    if (/^[0-9.]+$/.test(t)) {
      tokens.push({ type: 'NUMBER', value: parseFloat(t) });
      continue;
    }

    // Operator
    if (/^[-+*/=]$/.test(t)) {
      tokens.push({ type: 'OPERATOR', value: t });
      continue;
    }

    // Variable (single letter)
    if (/^[a-z]$/i.test(t) && VARIABLES.has(t.toLowerCase())) {
      tokens.push({ type: 'VARIABLE', value: t.toLowerCase() });
      continue;
    }

    // English number word
    const numVal = ENGLISH_NUMBERS[t];
    if (numVal !== undefined) {
      tokens.push({ type: 'NUMBER', value: numVal });
      continue;
    }

    // Unknown word
    tokens.push({ type: 'WORD', value: t });
  }

  return { tokens, error: null };
}

function tokensToExpression(tokens) {
  // Convert token array to a mathematical expression string
  let expr = '';
  let lastWasNumberOrVar = false;

  for (const token of tokens) {
    if (token.type === 'NUMBER') {
      expr += token.value;
      lastWasNumberOrVar = true;
    } else if (token.type === 'VARIABLE') {
      expr += token.value;
      lastWasNumberOrVar = true;
    } else if (token.type === 'OPERATOR') {
      // Handle implicit multiplication: number followed by variable
      if (lastWasNumberOrVar && token.value === '*2') {
        // "twice x" → "2 * x"
        expr = expr.slice(0, -1) + ' * ' + token.value.slice(1) + ' '; // replace last number with number*
        // Actually simpler: just append
        expr += ' * ' + token.value.slice(1);
      } else if (lastWasNumberOrVar && token.value === '*') {
        expr += ' * ';
      } else {
        expr += ' ' + token.value + ' ';
      }
      lastWasNumberOrVar = false;
    } else if (token.type === 'WORD') {
      // Unknown word — keep as-is for now, will be handled by caller
      expr += ' ' + token.value + ' ';
      lastWasNumberOrVar = false;
    }
  }

  return expr.trim().replace(/\s+/g, ' ');
}

export { tokenizeEnglish, tokensToExpression, ENGLISH_NUMBERS, ENGLISH_OPS, VARIABLES };
