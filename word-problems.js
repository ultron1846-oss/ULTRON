// word-problems.js — noun-aware deterministic word problem solver
//
// Extracts quantities together with the nouns they modify (e.g. "3 apples" → {value: 3, noun: 'apples'}),
// tracks the order quantities appear in the text, and applies operations left-to-right between them.
// Only quantities sharing the same noun are combined — you cannot add apples and oranges.
//
// Cross-noun operations supported when grammar makes sense:
//   division:   "20 cookies among 4 people" → 5 cookies per person
//   multiplication: "5 boxes each contain 8 apples" → 40 apples
//
// No AI, no backend, no weights — pure deterministic rules in the browser.

const SMALL = {
  zero: 0, one: 1, two: 2, three: 3, four: 4, five: 5, six: 6, seven: 7, eight: 8, nine: 9,
  ten: 10, eleven: 11, twelve: 12, thirteen: 13, fourteen: 14, fifteen: 15, sixteen: 16,
  seventeen: 17, eighteen: 18, nineteen: 19
};
const TENS = { twenty: 20, thirty: 30, forty: 40, fifty: 50, sixty: 60, seventy: 70, eighty: 80, ninety: 90 };

function wordsToNumber(source) {
  const words = source.toLowerCase().replace(/-/g, ' ').trim().split(/\s+/);
  let current = 0;
  for (const word of words) {
    if (/^\d+(?:\.\d+)?$/.test(word)) { current += Number(word); continue; }
    if (Object.hasOwn(SMALL, word)) { current += SMALL[word]; continue; }
    if (Object.hasOwn(TENS, word)) { current += TENS[word]; continue; }
    if (word === 'hundred') { current = Math.max(1, current) * 100; continue; }
    if (word === 'thousand') { current = Math.max(1, current) * 1000; continue; }
    return null;
  }
  return Number.isFinite(current) ? current : null;
}

// Common nouns that can follow a quantity. Binds a number to the thing it counts.
const COMMON_NOUNS = new Set([
  'apples','apple','oranges','orange','bananas','banana','fruits','fruit',
  'cookies','cookie','cakes','cake','pies','pie','slices','slice','pieces','piece','eggs','egg',
  'cups','cup','plates','plate','bowls','bowl','bottles','bottle','glasses','glass',
  'dollars','dollar','cents','cent','pounds','pound','euros','euro','yen','yuan',
  'tickets','ticket','seats','seat',
  'people','person','persons','children','child','students','student','teachers','teacher',
  'boys','boy','girls','girl','men','man','women','woman','friends','friend','families','family',
  'dogs','dog','cats','cat','birds','bird','fish','passengers','passenger',
  'books','book','pages','page','notebooks','notebook','pencils','pencil','pens','pen',
  'chairs','chair','tables','table','desks','desk','boxes','box','bags','bag','suitcases','suitcase',
  'rooms','room','windows','window','doors','door','walls','wall','floors','floor',
  'classes','class','classrooms','classroom','cartons','carton','rows','row','crates','crate',
  'bundles','bundle','packs','pack','crates','crate',
  'buildings','building','houses','house','apartments','apartment',
  'cars','car','bikes','bike','computers','computer','phones','phone','tablets','tablet',
  'screens','screen','keys','key','locks','lock','tools','tool','machines','machine',
  'robots','robot',
  'hours','hour','minutes','minute','seconds','second','days','day','weeks','week',
  'months','month','years','year','miles','mile','kilometers','kilometer','kilometres','kilometre',
  'meters','meter','metres','metre','centimeters','centimeter','centimetres','centimetre',
  'inches','inch','feet','foot','yards','yard','gallons','gallon','liters','liter',
  'litres','litre','kilograms','kilogram','kilos','kilo','grams','gram','ounces','ounce',
  'items','item','things','thing','objects','object','members','member','users','user',
  'customers','customer','clients','client','patients','patient','visitors','visitor',
  'guests','guest','players','player','fans','fan','workers','worker','employees','employee',
  'staff','servers','server','drivers','driver','pilots','pilot','sailors','sailor',
  'soldiers','soldier','officers','officer','doctors','doctor','nurses','nurse',
  'authors','author','writers','writer','artists','artist','designers','designer',
  'engineers','engineer','scientists','scientist','teachers','teacher',
]);

// ---------------------------------------------------------------------------
// Extract quantity + noun pairs from text
// ---------------------------------------------------------------------------
function extractQuantitiesWithNouns(text) {
  const pairs = [];

  const NUMBER_WORD = '(?:\\d+(?:\\.\\d+)?|one|two|three|four|five|six|seven|eight|nine|ten|' +
    'eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|' +
    'twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million)';

  // Match "number [number] noun" — e.g. "3 apples", "twenty five people", "100 dollars"
  const pairRe = new RegExp('\\b(' + NUMBER_WORD + ')(?:\\s+(' + NUMBER_WORD + '))?\\s+([a-z]+)', 'gi');
  let match;
  while ((match = pairRe.exec(text)) !== null) {
    const numStr = match[1] + (match[2] ? ' ' + match[2] : '');
    const value = wordsToNumber(numStr);
    const potentialNoun = match[3].toLowerCase();
    if (value !== null && COMMON_NOUNS.has(potentialNoun)) {
      pairs.push({ value, noun: potentialNoun, raw: match[0], index: match.index });
    }
  }

  // Match standalone numbers not followed by a known noun
  const standaloneRe = new RegExp('\\b(' + NUMBER_WORD + ')\\b', 'gi');
  let sMatch;
  while ((sMatch = standaloneRe.exec(text)) !== null) {
    const value = wordsToNumber(sMatch[1]);
    if (value === null) continue;
    const alreadyCaptured = pairs.some(p => p.index === sMatch.index);
    if (alreadyCaptured) continue;
    const after = text.substring(sMatch.index + sMatch[0].length);
    const nextWordMatch = after.match(/^\s+([a-z]+)/);
    const followedByNoun = nextWordMatch && COMMON_NOUNS.has(nextWordMatch[1].toLowerCase());
    if (!followedByNoun) {
      pairs.push({ value, noun: null, raw: sMatch[0], index: sMatch.index });
    }
  }

  return pairs.sort((a, b) => a.index - b.index);
}

// ---------------------------------------------------------------------------
// Detect the operation word between two positions in text
// ---------------------------------------------------------------------------
function operationBetween(text, startIdx, endIdx) {
  const between = text.substring(startIdx, endIdx);

  // Subtraction (checked first — more specific verbs)
  if (/\b(?:minus|subtract|subtracted from|take away|spend|spends|spent|sell|sells|sold|give|gives|gave|lose|loses|lost|left|remain|remaining|difference|fewer|less|gives away|taken away|ate|eat|eats|eaten|consumed|drink|drank)\b/.test(between)) return 'subtraction';
  // Division — "each" removed here; it lives in multiplication (e.g. "5 boxes each contain 8 apples")
  if (/\b(?:divided by|divide|divided into|quotient|among|per|shared|split|equally)\b/.test(between)) return 'division';
  // Multiplication
  if (/\b(?:times|multiplied by|multiply|product|each|every|contain|holds|in each)\b/.test(between)) return 'multiplication';
  // Addition (checked last — "and" is ambiguous)
  if (/\b(?:plus|added to|add|and|gets|gains|receives|buy|buys|bought|purchase|purchases|acquire|get|got|obtain|more|altogether|total|sum|combined)\b/.test(between)) return 'addition';

  return null;
}

// ---------------------------------------------------------------------------
// Detect a single primary operation for the whole text (fallback)
// ---------------------------------------------------------------------------
function detectPrimaryOperation(text) {
  const lower = text.toLowerCase();

  if (/\b(?:shared equally|divided equally|split equally|equally among|per person|each person|how many each)\b/.test(lower)) return 'division';
  if (/\b(?:each|every|per|groups? of|rows? of|boxes? of|times as many|times as)\b/.test(lower)) return 'multiplication';
  if (/\b(?:left|remain|remaining|gave away|given away|sold|lost|used|difference|how many more|how many fewer|how many less)\b/.test(lower)) return 'subtraction';
  if (/\b(?:altogether|in total|total|combined|sum|all together|combined total)\b/.test(lower)) return 'addition';

  // Single-word triggers — subtraction verbs before addition (to avoid "and" stealing)
  if (/\b(?:minus|subtract|subtracted from|take away|spend|spends|spent|sell|sells|sold|give|gives|gave|lose|loses|lost|ate|eat|eats|eaten|consumed)\b/.test(lower)) return 'subtraction';
  if (/\b(?:divided by|divide|divided into|quotient|among|per|shared|split)\b/.test(lower)) return 'division';
  if (/\b(?:times|multiplied by|multiply|product|each|every|contain|holds)\b/.test(lower)) return 'multiplication';
  if (/\b(?:plus|added to|add|gets|gains|receives|buy|buys|bought|purchase|purchases|acquire|get|got|obtain|more|altogether|total|sum|combined)\b/.test(lower)) return 'addition';

  return null;
}

function operationSymbol(op) {
  switch (op) {
    case 'addition': return '+';
    case 'subtraction': return '−';
    case 'multiplication': return '×';
    case 'division': return '÷';
    default: return '?';
  }
}

function applySequential(values, operations) {
  let result = values[0];
  const appliedOps = [];
  for (let i = 0; i < operations.length; i++) {
    const op = operations[i];
    const nextVal = values[i + 1];
    appliedOps.push(op);
    switch (op) {
      case 'addition': result += nextVal; break;
      case 'subtraction': result -= nextVal; break;
      case 'multiplication': result *= nextVal; break;
      case 'division':
        if (nextVal === 0) return { kind: 'unsupported', reason: 'A quantity cannot be divided into zero groups.' };
        result /= nextVal;
        break;
      default: return { kind: 'unsupported', reason: 'Unknown operation between values.' };
    }
    if (!Number.isFinite(result)) {
      return { kind: 'unsupported', reason: 'The computed result is outside the supported numeric range.' };
    }
  }
  return { kind: 'solved', result, operations: appliedOps };
}

// ---------------------------------------------------------------------------
// Main entry point
// ---------------------------------------------------------------------------
export function parseWordProblem(input) {
  if (typeof input !== 'string' || !input.trim()) {
    return { kind: 'unsupported', reason: 'Enter a word problem.' };
  }
  if (input.length > 600) {
    return { kind: 'unsupported', reason: 'Word problems are limited to 600 characters.' };
  }

  const text = input.toLowerCase().replace(/[’']/g, "'").replace(/\s+/g, ' ').trim();
  const pairs = extractQuantitiesWithNouns(text);

  if (pairs.length < 2) {
    return { kind: 'unsupported', reason: 'I need at least two clearly stated quantities to solve this word problem.' };
  }

  // Collect all nouns used
  const nouns = [...new Set(pairs.map(p => p.noun).filter(Boolean))];

  // -------------------------------------------------------------------------
  // Case A: Cross-noun — multiplication first ("5 boxes each contain 8 apples")
  // -------------------------------------------------------------------------
  if (nouns.length >= 2) {
    const lower = text.toLowerCase();

    // Multiplication across nouns — check FIRST so "each" routes here, not division
    if (/\b(?:each|every|contain|holds|has|in each|of)\b/.test(lower)) {
      const firstValues = pairs.filter(p => p.noun === nouns[0]).map(p => p.value);
      const secondValues = pairs.filter(p => p.noun === nouns[1]).map(p => p.value);
      const allValues = [...firstValues, ...secondValues];
      const result = applySequential(allValues, ['multiplication']);
      if (result.kind === 'solved') {
        result.expression = firstValues.join(' × ') + ' × ' + secondValues.join(' × ');
        result.explanation = 'Multiply ' + firstValues.join(' × ') + ' ' + nouns[0] + '(s) by ' + secondValues.join(' × ') + ' ' + nouns[1] + '(s) each.';
        result.operation = 'multiplication';
        result.noun = nouns[1];
        result.quantityPairs = pairs;
      }
      return result;
    }

    // Division across nouns
    if (/\b(?:divided by|divide|divided into|among|per|each|to each|for each|shared|split|equally|in)\b/.test(lower)) {
      const firstValues = pairs.filter(p => p.noun === nouns[0]).map(p => p.value);
      const secondValues = pairs.filter(p => p.noun === nouns[1]).map(p => p.value);
      const allValues = [...firstValues, ...secondValues];
      const result = applySequential(allValues, ['division']);
      if (result.kind === 'solved') {
        result.expression = firstValues.join(' ÷ ') + ' ÷ ' + secondValues.join(' ÷ ');
        result.explanation = 'Divide the ' + nouns[0] + ' equally among the ' + nouns[1] + '.';
        result.operation = 'division';
        result.noun = nouns[0];
        result.perNoun = nouns[1];
        result.quantityPairs = pairs;
      }
      return result;
    }

    // Multiplication across nouns ("5 boxes each contain 8 apples")
    if (/\b(?:each|every|contain|holds|has|in each)\b/.test(lower)) {
      const firstValues = pairs.filter(p => p.noun === nouns[0]).map(p => p.value);
      const secondValues = pairs.filter(p => p.noun === nouns[1]).map(p => p.value);
      const allValues = [...firstValues, ...secondValues];
      const result = applySequential(allValues, ['multiplication']);
      if (result.kind === 'solved') {
        result.expression = firstValues.join(' × ') + ' × ' + secondValues.join(' × ');
        result.explanation = 'Multiply ' + firstValues.join(' × ') + ' ' + nouns[0] + '(s) by ' + secondValues.join(' × ') + ' ' + nouns[1] + '(s) each.';
        result.noun = nouns[1];
        result.quantityPairs = pairs;
      }
      return result;
    }

    // Other cross-noun combinations are declined
    return {
      kind: 'unsupported',
      reason: 'I found quantities with different nouns (' + nouns.join(', ') + '). ' +
        'I can only combine quantities that share the same noun. ' +
        'For division, use wording like "among" or "per". For multiplication, use "each" or "contain".'
    };
  }

  // -------------------------------------------------------------------------
  // Case B: Single noun (or standalone numbers) — sequential operations
  // -------------------------------------------------------------------------
  const singleNoun = nouns.length > 0 ? nouns[0] : null;

  // Find the operation between each consecutive pair of values
  const operations = [];
  for (let i = 0; i < pairs.length - 1; i++) {
    const start = pairs[i].index + pairs[i].raw.length;
    const end = pairs[i + 1].index;
    const op = operationBetween(text, start, end);
    operations.push(op);
  }

  // If no operation found between values, try primary operation detection
  const allOpsNull = operations.every(o => o === null);
  if (allOpsNull) {
    const primary = detectPrimaryOperation(text);
    if (!primary) {
      return { kind: 'unsupported', reason: 'I found quantities but no clear operation clue. Add wording such as altogether, left, each, or shared equally so I do not guess.' };
    }
    // Fill all gaps with the same primary operation
    for (let i = 0; i < operations.length; i++) operations[i] = primary;
  } else {
    // Fill any null gaps with the last known operation (or primary as fallback)
    let lastKnown = null;
    const primary = detectPrimaryOperation(text);
    for (let i = 0; i < operations.length; i++) {
      if (operations[i] !== null) lastKnown = operations[i];
      else operations[i] = lastKnown || primary;
    }
    if (operations.some(o => o === null)) {
      return { kind: 'unsupported', reason: 'I could not determine the operation between all quantities.' };
    }
  }

  // Text-level override: if a subtraction word appears anywhere in the text but all
  // between-value operations are addition (from "and"), override to subtraction.
  // Handles "24 cupcakes and 8 are eaten" → 24 − 8
  const hasSubtractionWord = /\b(?:eat|eats|eaten|ate|lose|loses|lost|spend|spends|spent|sell|sells|sold|give|gives|gave|gone|used|take away|taken away|difference|fewer|less)\b/.test(text);
  if (hasSubtractionWord && operations.every(op => op === 'addition')) {
    for (let i = 0; i < operations.length; i++) operations[i] = 'subtraction';
  }

  const values = pairs.map(p => p.value);
  const result = applySequential(values, operations);
  if (result.kind === 'unsupported') return result;

  // Build expression string
  const exprParts = [values[0]];
  for (let i = 0; i < result.operations.length; i++) {
    exprParts.push(operationSymbol(result.operations[i]));
    exprParts.push(values[i + 1]);
  }
  result.expression = exprParts.join(' ');
  result.operation = operations[0]; // primary/first operation

  // Build explanation
  const nounPhrase = singleNoun ? 'All quantities are ' + singleNoun + '.' : 'Standalone numbers.';
  result.explanation = nounPhrase + ' Operations applied left to right: ' +
    result.operations.map((op, i) => operationSymbol(op) + ' ' + values[i + 1]).join(', ') + '.';
  result.noun = singleNoun;
  result.quantityPairs = pairs;
  result.confidence = 'template-based';

  return result;
}

export { extractQuantitiesWithNouns, detectPrimaryOperation, wordsToNumber, COMMON_NOUNS };
