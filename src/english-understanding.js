/**
 * english-understanding.js — comprehensive deterministic English understanding
 *
 * Pipeline: tokenize → POS tag → chunk → extract roles → classify intent → fill slots → fulfill
 * Uses 274K+ word vocabulary, POS tagging, phrase chunking, and semantic frames.
 *
 * No AI, no backend, no weights — pure deterministic rules in the browser.
 */

import { ENGLISH_WORDS, isEnglishWord } from './english-wordlist.js';
import { parse, POS_CATEGORIES } from './english-parser.js';

// ============================================================================
// INTENT PATTERNS — comprehensive English coverage
// ============================================================================

// Each intent maps to a fulfillment handler in app.js (processEnglishUnderstanding)
const INTENT_PATTERNS = {
  greeting: [
    /\b(hi|hello|hey|greetings|good morning|good afternoon|good evening|howdy|hiya)\b/i,
  ],
  farewell: [
    /\b(bye|goodbye|see you|farewell|exit|quit|see ya|take care)\b/i,
  ],
  thanks: [
    /\b(thank|thanks|thank you|appreciate|grateful|thanks a lot)\b/i,
  ],
  about: [
    /\b(who are you|what are you|your name|about ultron|what can you do|capabilities|features|what are you capable of)\b/i,
  ],
  help: [
    /\b(help|assist|support|guide|tutorial|how to|how do i|instructions|manual)\b/i,
  ],
  math_expression: [
    /\b(plus|add|sum|total|altogether|combined|increased by|more than)\b/i,
    /\b(minus|subtract|difference|decreased by|less than|take away)\b/i,
    /\b(times|multiply|product|multiplied by)\b/i,
    /\b(divided|divide|split|shared|quotient)\b/i,
    /\b(what is|whats|calculate|compute|evaluate|solve)\b.*\d/i,
    /\d+\s*[\+\-\*/×÷]\s*\d+/,
  ],
  math_equation: [
    /\b(equals|is equal to|result in|gives)\b.*\d/i,
    /\bx\s*[\+\-*/]\s*\d|\d\s*[\+\-*/]\s*x/i,
    /\b(solve|find)\b.*\b(x|y|z|n)\b/i,
  ],
  word_problem: [
    /\b(apples|oranges|dollars|cookies|students|people|boxes|bags|chairs|eggs|cartons|sheep|cupcakes|shirts|marbles|stickers|flowers|trees|buses|trains|planes|ships|boats|horses|cows|pigs|ducks|cats|dogs|birds|fish)\b/i,
    /\b(has|had|buy|buys|bought|gets|gained|spend|spends|spent|lose|loses|lost|sell|sells|sold|give|gives|gave|ate|eat|eats|contain|holds|each|every|among|shared|split)\b/i,
  ],
  proof: [
    /\b(prove|proof|identity|verify|show that)\b/i,
    /\(.+\)\(.+\)/,
    /.+\(.+\)²/,
  ],
  logic: [
    /\b(truth table|tautology|contradiction|equivalent|equivalence|knights? and knaves|proposition|logical|logic)\b/i,
    /\b(true|false|not|and|or|implies|iff)\b.*\b(p|q|r|s)\b/i,
  ],
  unit_conversion: [
    /\b(convert)\b/i,
    /\b(to\s+(meters|feet|miles|kilometers|kilograms|pounds|celsius|fahrenheit|liters|gallons|inches|centimeters))\b/i,
  ],
  number_theory: [
    /\b(is\s+\d+\s+prime|prime\s+number|factorial|fibonacci|fibo)\b/i,
  ],
  feelings: [
    /\b(happy|sad|angry|excited|frustrated|bored|tired|confused|feel|feeling|emotion|mood)\b/i,
  ],
  time_date: [
    /\b(time|date|today|now|clock|calendar|day|month|year|what day|what time|what time is it)\b/i,
  ],
  weather: [
    /\b(weather|rain|sunny|cloudy|temperature|forecast|snow|storm|windy|climate)\b/i,
  ],
  family: [
    /\b(family|families|mother|mom|father|dad|son|daughter|brother|sister|sibling|parent|children|child|kids|baby|husband|wife|spouse|grandparent|grandma|grandpa|uncle|aunt|cousin|relative|relatives|home|household)\b/i,
  ],
  food: [
    /\b(food|eat|eating|ate|drink|drinking|drank|hungry|thirsty|meal|breakfast|lunch|dinner|supper|recipe|cook|cooking|bake|restaurant|menu|ingredient|ingredients|food)\b/i,
  ],
  travel: [
    /\b(travel|traveling|trip|vacation|holiday|flight|fly|flying|drive|driving|hotel|stay|visit|visiting|tour|tourist|destination|passport|luggage|suitcase)\b/i,
  ],
  work: [
    /\b(work|working|job|jobs|career|office|employer|employee|colleague|boss|paycheck|salary|workplace|business|company|corporation|profession)\b/i,
  ],
  health: [
    /\b(health|healthy|healthy|sick|illness|ill|doctor|medicine|medical|hospital|clinic|pain|hurt|injury|well|wellness|fit|fitness|exercise|diet|body|mental|doctor|nurse|pharmacy|prescription)\b/i,
  ],
  education: [
    /\b(education|educate|learn|learning|student|school|college|university|class|classes|lesson|teacher|professor|study|studying|homework|assignment|test|exam|quiz|degree|diploma|graduate|graduation|teach|teaching|know|knowledge|understand)\b/i,
  ],
  shopping: [
    /\b(shop|shopping|shop|buy|buying|bought|purchase|purchases|store|mall|market|price|prices|cost|costs|buy|sell|selling|sold|cart|checkout|discount|sale|deal|bargain|money|spend|spending|spent)\b/i,
  ],
  technology: [
    /\b(technology|tech|computer|computers|software|hardware|internet|website|app|apps|digital|online|screen|keyboard|mouse|phone|mobile|tablet|laptop|data|program|programming|code|coding|algorithm|internet|wifi|wi-fi|network|robot|robot|automation|artificial|machine|electronic|electronics|gadget|device|devices)\b/i,
  ],
  research: [
    /\b(research|look up|lookup|search|wikipedia|find out|tell me about|who is|where is|when was|why is|information about|learn about|what is)\b/i,
  ],
};

/**
 * Classify intent using weighted pattern matching on parsed sentence.
 */
export function classifyIntent(parsed) {
  const text = parsed.tokens.map(t => t.value).join(' ');
  const tokens = parsed.tokens;
  const roles = parsed.roles;

  const hasEquals = text.includes('=');
  const startsWithProve = /^(prove|proof)\b/i.test(text);
  const hasNumberWord = /zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million|\bplus\b|\bminus\b|\btimes\b|\bdivided\b/i.test(text);

  // Priority 1: Structural math intents (highest specificity)
  if (startsWithProve && hasEquals) return { intent: 'proof', score: 100 };
  if (hasEquals && tokens.some(t => /\d|[a-z]/.test(t.value) && t.value.match(/^[a-z]$/i))) return { intent: 'math_equation', score: 100 };
  if (hasEquals) return { intent: 'math_equation', score: 90 };

  // Priority 2: Number theory (keywords)
  if (/\bprime\b|\bfactorial\b|\bfibonacci\b/i.test(text)) return { intent: 'number_theory', score: 90 };

  // Priority 3: Math expression (word numbers / operators without equals)
  if (hasNumberWord || /[\+\-\*/×÷]/.test(text)) return { intent: 'math_expression', score: 80 };

  // Priority 4: Pattern-based scoring for conversation domains
  const scores = {};
  for (const [name, patterns] of Object.entries(INTENT_PATTERNS)) {
    let score = 0;
    for (const pattern of patterns) {
      if (pattern.test(text)) score += 1;
    }
    if (score > 0) scores[name] = score;
  }

  // Entity boosts
  if (roles.whWord) scores['word_problem'] = (scores['word_problem'] || 0) + 1;
  if (tokens.some(t => t.pos === 'WP' || t.pos === 'WDT')) scores['logic'] = (scores['logic'] || 0) + 1;
  if (tokens.some(t => t.pos === 'CD')) scores['math_expression'] = (scores['math_expression'] || 0) + 1;
  if (tokens.some(t => t.pos === 'VB') && roles.whWord) scores['number_theory'] = (scores['number_theory'] || 0) + 1;

  let best = 'unknown';
  let bestScore = 0;
  for (const [name, score] of Object.entries(scores)) {
    if (score > bestScore) { best = name; bestScore = score; }
  }

  return { intent: best, score: bestScore };
}

/**
 * Check if all words in text are recognized English words.
 * Returns percentage of recognized words and list of unknown words.
 */
export function vocabularyCoverage(text) {
  const words = text.toLowerCase().replace(/[^a-z\s]/g, ' ').split(/\s+/).filter(w => w.length > 0);
  if (words.length === 0) return { coverage: 100, unknown: [], total: 0 };

  const unknown = words.filter(w => !ENGLISH_WORDS.has(w));
  const coverage = Math.round(((words.length - unknown.length) / words.length) * 100);

  return { coverage, unknown, total: words.length };
}

/**
 * Check if text is likely English (majority of words recognized).
 */
export function isLikelyEnglish(text) {
  const { coverage } = vocabularyCoverage(text);
  return coverage >= 40; // At least 40% of words recognized
}

/**
 * Extract key entities from parsed sentence for fulfillment.
 */
export function extractEntities(parsed) {
  const { roles, tokens, phrases } = parsed;
  const entities = {
    numbers: tokens.filter(t => t.pos === 'CD').map(t => t.value),
    variables: tokens.filter(t => t.pos === 'NN' && t.value.match(/^[a-z]$/i)).map(t => t.value),
    nouns: phrases.filter(p => p.type === 'NP').map(p => p.head),
    verbs: phrases.filter(p => p.type === 'VP').map(p => p.head),
    whWord: roles.whWord,
    whType: roles.whType,
    isQuestion: roles.isQuestion,
    negation: roles.negation,
    subject: roles.subject,
    verb: roles.verb,
    object: roles.object,
    prepositionalObjects: roles.prepositionalObjects,
  };
  return entities;
}

export { INTENT_PATTERNS, parse };
