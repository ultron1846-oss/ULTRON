// Re-export everything from src/english-understanding.js — single source of truth
export {
  classifyIntent,
  extractEntities,
  isLikelyEnglish,
  vocabularyCoverage,
  INTENT_PATTERNS,
} from './src/english-understanding.js';

// Also re-export parse from src/english-parser.js for convenience
export { parse, normalizeEnglishText, normalizeTokensForNumbers, POS_CATEGORIES } from './src/english-parser.js';
