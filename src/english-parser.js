/**
 * english-parser.js — deterministic English parser for ULTRON
 *
 * Ported from wink-pos-tagger (MIT) with browser-compatible additions:
 *   - Tokenization
 *   - Part-of-speech tagging with lemmatization
 *   - Phrase chunking (NP, VP, PP)
 *   - Semantic role extraction (subject, verb, object, prepositional objects)
 *
 * No AI, no backend, no weights — pure deterministic rules in the browser.
 */

import { WORD_POS, getPOS, getLemma } from './english-pos.js';

// Common POS tag set (Penn Treebank)
const POS_CATEGORIES = {
  // Nouns
  'NN': 'noun.singular', 'NNS': 'noun.plural', 'NNP': 'noun.proper', 'NNPS': 'noun.proper.plural',
  // Verbs
  'VB': 'verb.base', 'VBD': 'verb.past', 'VBG': 'verb.gerund', 'VBN': 'verb.participle',
  'VBP': 'verb.present', 'VBZ': 'verb.present.3s',
  // Adjectives
  'JJ': 'adjective', 'JJR': 'adjective.comparative', 'JJS': 'adjective.superlative',
  // Adverbs
  'RB': 'adverb', 'RBR': 'adverb.comparative', 'RBS': 'adverb.superlative',
  // Pronouns
  'PRP': 'pronoun.personal', 'PRP$': 'pronoun.possessive', 'WP': 'pronoun.wh',
  'WP$': 'pronoun.wh.possessive', 'EX': 'existential.there',
  // Determiners
  'DT': 'determiner', 'PDT': 'predeterminer', 'WDT': 'wh.determiner',
  // Prepositions
  'IN': 'preposition', 'TO': 'to',
  // Conjunctions
  'CC': 'conjunction.coordinating', 'IN': 'conjunction.subordinating',
  // Numbers
  'CD': 'number',
  // Particles
  'RP': 'particle',
  // Interjections
  'UH': 'interjection',
  // Punctuation
  '.': 'punctuation', ',': 'punctuation', '!': 'punctuation', '?': 'punctuation',
  // Modals
  'MD': 'modal',
};

// Function words (closed class) — always the same POS
const FUNCTION_WORDS = {
  // Determiners
  'a': 'DT', 'an': 'DT', 'the': 'DT',
  // Prepositions
  'in': 'IN', 'on': 'IN', 'at': 'IN', 'by': 'IN', 'for': 'IN', 'from': 'IN',
  'of': 'IN', 'with': 'IN', 'without': 'IN', 'about': 'IN', 'into': 'IN',
  'through': 'IN', 'during': 'IN', 'before': 'IN', 'after': 'IN', 'since': 'IN',
  'until': 'IN', 'upon': 'IN', 'within': 'IN', 'between': 'IN', 'among': 'IN',
  'against': 'IN', 'along': 'IN', 'around': 'IN', 'as': 'IN', 'at': 'IN',
  'but': 'IN', 'by': 'IN', 'concerning': 'IN', 'considering': 'IN',
  'despite': 'IN', 'down': 'IN', 'during': 'IN', 'except': 'IN', 'following': 'IN',
  'inside': 'IN', 'into': 'IN', 'like': 'IN', 'near': 'IN', 'off': 'IN',
  'onto': 'IN', 'out': 'IN', 'outside': 'IN', 'over': 'IN', 'past': 'IN',
  'regarding': 'IN', 'round': 'IN', 'since': 'IN', 'through': 'IN', 'throughout': 'IN',
  'to': 'TO', 'toward': 'IN', 'under': 'IN', 'underneath': 'IN', 'unlike': 'IN',
  'until': 'IN', 'up': 'IN', 'upon': 'IN', 'versus': 'IN', 'via': 'IN',
  'with': 'IN', 'within': 'IN', 'without': 'IN',
  // Coordinating conjunctions
  'and': 'CC', 'but': 'CC', 'or': 'CC', 'nor': 'CC', 'for': 'CC', 'so': 'CC', 'yet': 'CC',
  // Modals
  'can': 'MD', 'could': 'MD', 'may': 'MD', 'might': 'MD', 'must': 'MD',
  'shall': 'MD', 'should': 'MD', 'will': 'MD', 'would': 'MD',
  // Pronouns
  'i': 'PRP', 'you': 'PRP', 'he': 'PRP', 'she': 'PRP', 'it': 'PRP',
  'we': 'PRP', 'they': 'PRP', 'me': 'PRP', 'him': 'PRP', 'her': 'PRP',
  'us': 'PRP', 'them': 'PRP', 'myself': 'PRP', 'yourself': 'PRP',
  // Wh-words
  'who': 'WP', 'what': 'WP', 'where': 'WRB', 'when': 'WRB', 'why': 'WRB',
  'how': 'WRB', 'which': 'WDT', 'whose': 'WP$',
  // Auxiliaries
  'be': 'VB', 'am': 'VBP', 'is': 'VBZ', 'are': 'VBP', 'was': 'VBD', 'were': 'VBD',
  'been': 'VBN', 'being': 'VBG', 'have': 'VBP', 'has': 'VBZ', 'had': 'VBD',
  'do': 'VBP', 'does': 'VBZ', 'did': 'VBD',
  // Common adverbs
  'not': 'RB', 'very': 'RB', 'quite': 'RB', 'rather': 'RB', 'too': 'RB',
  'so': 'RB', 'well': 'RB', 'fast': 'RB', 'hard': 'RB', 'late': 'RB',
  'early': 'RB', 'often': 'RB', 'always': 'RB', 'never': 'RB', 'sometimes': 'RB',
  'usually': 'RB', 'probably': 'RB', 'maybe': 'RB', 'perhaps': 'RB',
  // Common adjectives
  'good': 'JJ', 'bad': 'JJ', 'big': 'JJ', 'small': 'JJ', 'large': 'JJ',
  'new': 'JJ', 'old': 'JJ', 'young': 'JJ', 'high': 'JJ', 'low': 'JJ',
  'long': 'JJ', 'short': 'JJ', 'hot': 'JJ', 'cold': 'JJ', 'warm': 'JJ',
  'cool': 'JJ', 'free': 'JJ', 'easy': 'JJ', 'hard': 'JJ', 'difficult': 'JJ',
  'simple': 'JJ', 'complex': 'JJ', 'clear': 'JJ', 'dark': 'JJ', 'bright': 'JJ',
  'quiet': 'JJ', 'loud': 'JJ', 'safe': 'JJ', 'dangerous': 'JJ', 'right': 'JJ',
  'wrong': 'JJ', 'true': 'JJ', 'false': 'JJ', 'real': 'JJ', 'fake': 'JJ',
  // Common numbers
  'zero': 'CD', 'one': 'CD', 'two': 'CD', 'three': 'CD', 'four': 'CD',
  'five': 'CD', 'six': 'CD', 'seven': 'CD', 'eight': 'CD', 'nine': 'CD',
  'ten': 'CD', 'hundred': 'CD', 'thousand': 'CD', 'million': 'CD',
};

// Uninflected verb endings → likely VB (base form)
const VERB_BASE_ENDINGS = ['ize', 'ify', 'ate', 'en'];
// Noun suffixes → likely NN
const NOUN_SUFFIXES = ['tion', 'sion', 'ness', 'ity', 'ment', 'ance', 'ence',
  'ship', 'hood', 'dom', 'ery', 'or', 'er', 'ist', 'ant', 'ent'];
// Adjective suffixes → likely JJ
const ADJECTIVE_SUFFIXES = ['able', 'ible', 'al', 'ful', 'less', 'ish',
  'ous', 'ive', 'ic', 'ical', 'ish', 'like', 'ward', 'wise'];
// Adverb suffixes → likely RB
const ADVERB_SUFFIXES = ['ly'];

/**
 * Tokenize English text into tokens with value and position.
 */
export function tokenize(text) {
  if (typeof text !== 'string' || !text.trim()) return [];
  const tokens = [];
  // Match words (including contractions), numbers, and punctuation
  const re = /([A-Za-z]+(?:'[A-Za-z]+)?)|(\d+(?:\.\d+)?)|([.,!?;:()'"-])/g;
  let match;
  while ((match = re.exec(text)) !== null) {
    const value = match[0];
    const tag = match[1] ? 'word' : match[2] ? 'number' : 'punctuation';
    tokens.push({
      value,
      tag,
      start: match.index,
      end: match.index + value.length,
      normal: value.toLowerCase(),
    });
  }
  return tokens;
}

/**
 * POS tag tokens using a combination of:
 *   1. Function word lookup (closed class)
 *   2. Lexicon lookup (wink-lexicon data)
 *   3. Suffix-based guessing (open class)
 *   4. Context rules (simplified from wink-pos-tagger)
 */
export function posTag(tokens) {
  if (!tokens || tokens.length === 0) return [];

  // Step 1: Assign initial POS using lookup tables
  for (const token of tokens) {
    if (token.tag === 'punctuation') {
      token.pos = token.value;
      token.lemma = token.value;
      continue;
    }
    if (token.tag === 'number') {
      token.pos = 'CD';
      token.lemma = token.value;
      continue;
    }

    const normal = token.normal;

    // Check function words first
    if (FUNCTION_WORDS[normal]) {
      token.pos = FUNCTION_WORDS[normal];
      token.lemma = normal;
      continue;
    }

    // Check lexicon
    const lexPos = getPOS(normal);
    if (lexPos && lexPos.length > 0) {
      token.pos = lexPos[0]; // Use most common POS
      token.lemma = getLemma(normal, token.pos);
      continue;
    }

    // Guess from suffix
    token.pos = guessPOSFromSuffix(normal);
    token.lemma = normal;
  }

  // Step 2: Apply context rules (simplified)
  applyContextRules(tokens);

  // Step 3: Lemmatize
  for (const token of tokens) {
    if (token.tag === 'word' && !token.lemma) {
      token.lemma = getLemma(token.value, token.pos);
    }
  }

  return tokens;
}

function guessPOSFromSuffix(word) {
  const w = word.toLowerCase();
  // Verb endings
  if (VERB_BASE_ENDINGS.some(suffix => w.endsWith(suffix))) return 'VB';
  // Noun suffixes
  if (NOUN_SUFFIXES.some(suffix => w.endsWith(suffix))) return 'NN';
  // Adjective suffixes
  if (ADJECTIVE_SUFFIXES.some(suffix => w.endsWith(suffix))) return 'JJ';
  // Adverb suffixes
  if (ADVERB_SUFFIXES.some(suffix => w.endsWith(suffix))) return 'RB';
  // -ing → verb gerund
  if (w.endsWith('ing')) return 'VBG';
  // -ed → verb past
  if (w.endsWith('ed')) return 'VBD';
  // -s → could be plural noun or 3rd person verb
  if (w.endsWith('s') && !w.endsWith('ss')) return 'NNS';
  // Default to noun
  return 'NN';
}

function applyContextRules(tokens) {
  // Simplified context rules from wink-pos-tagger
  for (let i = 0; i < tokens.length; i++) {
    const t = tokens[i];
    if (t.tag !== 'word') continue;

    // Rule: DT followed by JJ/NN → NN stays NN, JJ stays JJ
    // Rule: MD followed by VB → VB
    if (i > 0 && tokens[i-1].pos === 'MD') {
      if (t.pos === 'VB' || t.pos === 'NN' || t.pos === 'JJ') {
        t.pos = 'VB';
      }
    }

    // Rule: "to" followed by VB → VB (infinitive)
    if (i > 0 && tokens[i-1].pos === 'TO') {
      if (t.pos === 'NN' || t.pos === 'VB' || t.pos === 'JJ') {
        t.pos = 'VB';
      }
    }

    // Rule: Possessive 's → POS (keep as is)
    // Rule: NNS followed by NNS → second might be a modifier
    // Rule: JJ + NN → NN (adjective modifying noun)

    // Rule: "not" → RB
    if (t.normal === 'not') t.pos = 'RB';

    // Rule: Wh-question words at start
    if (i === 0 && ['who', 'what', 'where', 'when', 'why', 'how', 'which'].includes(t.normal)) {
      if (t.normal === 'which') t.pos = 'WDT';
      else t.pos = 'WP';
    }
  }
}

/**
 * Chunk tokens into phrases (NP, VP, PP).
 * Returns array of { type, tokens, start, end, text }
 */
export function chunkPhrases(tokens) {
  const phrases = [];
  let i = 0;

  while (i < tokens.length) {
    const t = tokens[i];

    // Noun phrase: (DT)? (JJ)* NN+
    if (t.pos === 'DT' || t.pos === 'JJ' || t.pos === 'NN' || t.pos === 'NNS' ||
        t.pos === 'NNP' || t.pos === 'PRP' || t.pos === 'WP') {
      const start = i;
      let j = i;
      // Optional determiner
      if (tokens[j] && tokens[j].pos === 'DT') j++;
      // Optional adjectives
      while (tokens[j] && tokens[j].pos === 'JJ') j++;
      // Noun(s)
      while (tokens[j] && (tokens[j].pos === 'NN' || tokens[j].pos === 'NNS' ||
             tokens[j].pos === 'NNP' || tokens[j].pos === 'NNPS')) j++;
      // Pronoun
      if (j === i && tokens[i] && (tokens[i].pos === 'PRP' || tokens[i].pos === 'WP')) j++;

      if (j > i) {
        const npTokens = tokens.slice(start, j);
        phrases.push({
          type: 'NP',
          tokens: npTokens,
          start,
          end: j,
          text: npTokens.map(t => t.value).join(' '),
          head: npTokens[npTokens.length - 1].value,
        });
        i = j;
        continue;
      }
    }

    // Verb phrase: (MD)? (VB|VBD|VBG|VBN|VBP|VBZ)+ (RB)?
    if (t.pos === 'VB' || t.pos === 'VBD' || t.pos === 'VBG' || t.pos === 'VBN' ||
        t.pos === 'VBP' || t.pos === 'VBZ' || t.pos === 'MD') {
      const start = i;
      let j = i;
      // Optional modal
      if (tokens[j] && tokens[j].pos === 'MD') j++;
      // Main verb(s)
      while (tokens[j] && (tokens[j].pos === 'VB' || tokens[j].pos === 'VBD' ||
             tokens[j].pos === 'VBG' || tokens[j].pos === 'VBN' ||
             tokens[j].pos === 'VBP' || tokens[j].pos === 'VBZ')) j++;
      // Optional adverb
      if (tokens[j] && tokens[j].pos === 'RB') j++;

      if (j > i) {
        const vpTokens = tokens.slice(start, j);
        phrases.push({
          type: 'VP',
          tokens: vpTokens,
          start,
          end: j,
          text: vpTokens.map(t => t.value).join(' '),
          head: vpTokens.find(t => t.pos !== 'MD' && t.pos !== 'RB')?.value || vpTokens[0].value,
        });
        i = j;
        continue;
      }
    }

    // Prepositional phrase: IN NP
    if (t.pos === 'IN' || t.pos === 'TO') {
      const start = i;
      let j = i + 1;
      // Skip to NP
      while (j < tokens.length && tokens[j].pos === 'DT') j++;
      while (j < tokens.length && tokens[j].pos === 'JJ') j++;
      if (j < tokens.length && (tokens[j].pos === 'NN' || tokens[j].pos === 'NNS' ||
             tokens[j].pos === 'NNP' || tokens[j].pos === 'NNPS' ||
             tokens[j].pos === 'PRP')) {
        // Found NP after preposition
        while (j < tokens.length && (tokens[j].pos === 'NN' || tokens[j].pos === 'NNS' ||
               tokens[j].pos === 'NNP' || tokens[j].pos === 'NNPS' ||
             tokens[j].pos === 'PRP' || tokens[j].pos === 'JJ' || tokens[j].pos === 'DT')) {
          j++;
        }
        const ppTokens = tokens.slice(start, j);
        phrases.push({
          type: 'PP',
          tokens: ppTokens,
          start,
          end: j,
          text: ppTokens.map(t => t.value).join(' '),
          preposition: tokens[start].value,
          object: ppTokens[ppTokens.length - 1].value,
        });
        i = j;
        continue;
      }
    }

    i++;
  }

  return phrases;
}

/**
 * Extract semantic roles from a parsed sentence:
 *   subject (who/what), verb (action), object (what/who),
 *   prepositional objects, wh-word (question type)
 */
export function extractRoles(tokens, phrases) {
  const roles = {
    subject: null,
    verb: null,
    object: null,
    prepositionalObjects: [],
    whWord: null,
    whType: null,
    isQuestion: false,
    negation: false,
  };

  // Detect question
  const firstToken = tokens[0];
  if (firstToken && (firstToken.pos === 'WP' || firstToken.pos === 'WDT' ||
      firstToken.pos === 'WRB' || firstToken.pos === 'MD')) {
    roles.isQuestion = true;
    if (firstToken.pos === 'WP' || firstToken.pos === 'WDT') {
      roles.whWord = firstToken.value;
      roles.whType = firstToken.normal === 'what' ? 'what' :
                     firstToken.normal === 'who' ? 'who' :
                     firstToken.normal === 'where' ? 'where' :
                     firstToken.normal === 'when' ? 'when' :
                     firstToken.normal === 'why' ? 'why' :
                     firstToken.normal === 'how' ? 'how' :
                     firstToken.normal === 'which' ? 'which' : 'what';
    }
  }

  // Detect negation
  for (const t of tokens) {
    if (t.pos === 'RB' && t.normal === 'not') {
      roles.negation = true;
      break;
    }
  }

  // Find main verb (first VP)
  const vp = phrases.find(p => p.type === 'VP');
  if (vp) {
    roles.verb = vp.head;
    // Find auxiliary
    const aux = vp.tokens.find(t => t.pos === 'MD');
    if (aux) roles.auxiliary = aux.value;
  }

  // Find subject (NP before VP)
  const vpStart = vp ? vp.start : tokens.length;
  const npsBefore = phrases.filter(p => p.type === 'NP' && p.end <= vpStart);
  if (npsBefore.length > 0) {
    roles.subject = npsBefore[npsBefore.length - 1].head;
  }

  // Find object (NP after VP)
  const vpEnd = vp ? vp.end : 0;
  const npsAfter = phrases.filter(p => p.type === 'NP' && p.start >= vpEnd);
  if (npsAfter.length > 0) {
    roles.object = npsAfter[0].head;
  }

  // Prepositional objects
  const pps = phrases.filter(p => p.type === 'PP');
  for (const pp of pps) {
    roles.prepositionalObjects.push({
      preposition: pp.preposition,
      object: pp.object,
    });
  }

  return roles;
}

/**
 * Parse a full sentence: tokenize → POS tag → chunk → extract roles
 */
export function parse(text) {
  const tokens = tokenize(text);
  const tagged = posTag(tokens);
  const phrases = chunkPhrases(tagged);
  const roles = extractRoles(tagged, phrases);
  return { tokens: tagged, phrases, roles };
}

export { POS_CATEGORIES };
