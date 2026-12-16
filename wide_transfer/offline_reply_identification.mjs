import {mkdirSync, writeFileSync} from 'node:fs';
import {join} from 'node:path';
import {pathToFileURL} from 'node:url';

const WIDTH = 4;
const BASE = 3;
const WORDS = Array.from({length: BASE ** WIDTH}, (_, index) =>
  Array.from({length: WIDTH}, (_, position) => Math.floor(index / BASE ** (WIDTH - position - 1)) % BASE));
const symbolIndex = symbols => symbols.reduce((value, symbol) => value * BASE + symbol, 0);
const TRUE_BOOK = WORDS.filter(([a, b, c, d]) => c === (a + b) % BASE && d === (a + 2 * b) % BASE)
  .map(symbolIndex);
const ALTERED_BOOK = TRUE_BOOK.map(index => {
  const [a, ...tail] = WORDS[index];
  return symbolIndex([(a + 1) % BASE, ...tail]);
});
const sameCoordinates = (left, right) => left.filter((symbol, index) => symbol === right[index]).length;
const BITS = WORDS.map((_, index) => 1n << BigInt(index));
const BALLS = WORDS.map(center => WORDS.reduce((mask, word, index) =>
  sameCoordinates(center, word) >= WIDTH - 1 ? mask | BITS[index] : mask, 0n));
const CONTAINING = BITS.map(bit => BALLS.flatMap((ball, index) => ball & bit ? [index] : []));
const PAIRS = [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]];
const TRIPLES = [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]];
const MASKS = {pairs: PAIRS, fixed_triple: [TRIPLES[0]], varied_triples: TRIPLES, complete: [[0, 1, 2, 3]]};
const RETENTION = [0, .05, 1 / 9, .20];
const BUDGETS = [16, 32, 64, 128, 256, 512, 1024];

function perfectBooks() {
  const cache = new Map([[0n, [[]]]]);
  function visit(uncovered) {
    if (cache.has(uncovered)) return cache.get(uncovered);
    let alternatives;
    for (let index = 0; index < WORDS.length; index += 1) {
      if (!(uncovered & BITS[index])) continue;
      const candidates = CONTAINING[index].filter(center => (BALLS[center] & uncovered) === BALLS[center]);
      if (!alternatives || candidates.length < alternatives.length) alternatives = candidates;
      if (alternatives.length <= 1) break;
    }
    const covers = alternatives.flatMap(center => visit(uncovered ^ BALLS[center]).map(tail => [center, ...tail]));
    cache.set(uncovered, covers);
    return covers;
  }
  return visit((1n << BigInt(WORDS.length)) - 1n).map(book => book.sort((left, right) => left - right));
}

function booksFromOrthogonalSquares() {
  const permutations = WORDS.filter(([a, b, c, d]) => d === 0 && new Set([a, b, c]).size === 3)
    .map(word => word.slice(0, BASE));
  const squares = [];
  for (const top of permutations) {
    for (const middle of permutations) {
      for (const bottom of permutations) {
        if (top.every((letter, col) => new Set([letter, middle[col], bottom[col]]).size === BASE)) {
          squares.push([...top, ...middle, ...bottom]);
        }
      }
    }
  }
  const books = [];
  for (const left of squares) {
    for (const right of squares) {
      if (new Set(left.map((letter, position) => letter * BASE + right[position])).size === BASE ** 2) {
        books.push(left.map((letter, position) =>
          symbolIndex([Math.floor(position / BASE), position % BASE, letter, right[position]])));
      }
    }
  }
  return books;
}

function projectedBooks(books, masks) {
  const cellsPerMask = BASE ** masks[0].length;
  return books.map(book => masks.flatMap((mask, label) =>
    book.map(index => label * cellsPerMask + symbolIndex(mask.map(col => WORDS[index][col]))))
    .sort((left, right) => left - right));
}

function shuffled(seed) {
  return function draw() {
    seed = (seed + 0x6d2b79f5) | 0;
    let next = Math.imul(seed ^ seed >>> 15, 1 | seed);
    next ^= next + Math.imul(next ^ next >>> 7, 61 | next);
    return ((next ^ next >>> 14) >>> 0) / 4294967296;
  };
}

function simulate(books, truthIndex, masks, retention, seed, repeats) {
  const projections = projectedBooks(books, masks);
  const centers = new Set(projections[truthIndex]);
  const categories = masks.length * BASE ** masks[0].length;
  if (projections.some(book => new Set(book).size !== book.length)) throw Error("Unexpected duplicate projected center");
  const aliases = retention === 1 / 9 ? books.length : projections.filter(book => book.every(x => centers.has(x))).length;
  const low = (1 - retention) / 72 * BASE ** (WIDTH - masks[0].length);
  const high = low + retention / 9 - (1 - retention) / 72;
  const opposing = projections.map(book => book.filter(category => !centers.has(category)).length);
  const totalVariation = Math.max(...opposing) * Math.abs(high - low) / masks.length;
  const tallies = BUDGETS.map(replies => ({replies, observation_aliases: aliases, max_total_variation: totalVariation,
    episodes: repeats, correct_certificates: 0, false_certificates: 0}));
  if (aliases > 1) {
    const sizes = new Map();
    for (const projection of projections) {
      const key = retention === 1 / 9 ? 'uniform' : projection.join(',');
      sizes.set(key, (sizes.get(key) || 0) + 1);
    }
    if (Math.min(...sizes.values()) < 2) throw Error('A candidate can still be distinguished in this logging design');
    return tallies;
  }

  const candidateObservers = Array.from({length: categories}, (_, category) =>
    projections.flatMap((rows, model) => rows.includes(category) ? [model] : []));
  let total = 0;
  const cumulative = Array.from({length: categories}, (_, index) => {
    total += (centers.has(index) ? high : low) / masks.length;
    return total;
  });
  if (Math.abs(total - 1) > 1e-12) throw Error("Reply law is not normalized");
  cumulative[categories - 1] = 1;
  const logRatio = high > 0 ? Math.log(high / low) : -Infinity;
  const threshold = Math.log((books.length - 1) / .05);
  const rng = shuffled(seed);
  for (let episode = 0; episode < repeats; episode += 1) {
    const hits = new Int16Array(books.length);
    let accepted = -1;
    let last = 0;
    for (const record of tallies) {
      for (let sample = last; sample < record.replies && accepted < 0; sample += 1) {
        const u = rng();
        let start = 0;
        let stop = categories;
        while (start + 1 < stop) {
          const middle = (start + stop) >>> 1;
          if (u < cumulative[middle - 1]) stop = middle;
          else start = middle;
        }
        for (const model of candidateObservers[start]) hits[model] += 1;
      }
      if (accepted < 0) {
        let first = -Infinity;
        let second = -Infinity;
        let model = -1;
        hits.forEach((count, candidate) => {
          const score = logRatio === -Infinity ? (count ? -Infinity : 0) : logRatio * count;
          if (score > first) {
            second = first;
            first = score;
            model = candidate;
          } else if (score > second) {
            second = score;
          }
        });
        if (first - second >= threshold) accepted = model;
      }
      if (accepted === truthIndex) record.correct_certificates += 1;
      else if (accepted >= 0) record.false_certificates += 1;
      last = record.replies;
    }
  }
  return tallies;
}

function pairDecisionCeiling(first, second) {
  const decoder = book => BITS.map(bit => WORDS[book.find(center => BALLS[center] & bit)]);
  const primary = decoder(first);
  const comparison = decoder(second);
  const agreement = primary.reduce((count, word, index) => count + sameCoordinates(word, comparison[index]), 0)
    / (WIDTH * WORDS.length);
  const cache = new Map();
  function value(remaining, firstCorrect, secondCorrect) {
    if (remaining === 0) return [firstCorrect, secondCorrect].reduce((total, correct) =>
      total + (correct >= 5 ? correct / 12 : 0), 0);
    const state = [remaining, firstCorrect, secondCorrect].join(",");
    if (!cache.has(state)) {
      cache.set(state, agreement * value(remaining - 1, firstCorrect + 1, secondCorrect + 1)
        + (1 - agreement) * Math.max(value(remaining - 1, firstCorrect + 1, secondCorrect),
          value(remaining - 1, firstCorrect, secondCorrect + 1)));
    }
    return cache.get(state);
  }
  return {agreement, worst_world_terminal_credit: value(6, 0, 0)};
}

function report(seed, repeats) {
  const books = perfectBooks();
  const candidateKeys = books.map(book => book.join(",")).sort();
  if (new Set(candidateKeys).size !== candidateKeys.length
      || candidateKeys.join(";") !== booksFromOrthogonalSquares().map(book => book.join(",")).sort().join(";")) {
    throw Error("Exact cover and orthogonal Latin square enumeration disagree");
  }
  const truth = books.findIndex(book => book.join(",") === TRUE_BOOK.join(","));
  if (truth < 0) throw Error("The generating decoder is missing from the enumerated class");
  const overlaps = {};
  for (const book of books) {
    const shared = book.filter(index => TRUE_BOOK.includes(index)).length;
    overlaps[shared] = (overlaps[shared] || 0) + 1;
  }
  const exact = {books: books.length, shared_centers: overlaps, indistinguishable_pair: pairDecisionCeiling(TRUE_BOOK, ALTERED_BOOK)};
  const cells = [];
  Object.entries(MASKS).forEach(([logger, masks], scheme) => {
    RETENTION.forEach((retention, scenario) => {
      for (const entry of simulate(books, truth, masks, retention, seed + scheme * 100 + scenario, repeats)) {
        cells.push({logger, retention, ...entry});
      }
    });
  });
  return {exact, cells};
}

export {BASE, WIDTH, WORDS, TRUE_BOOK, BALLS, BITS, perfectBooks, shuffled};

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const [output, inputSeed, inputEpisodes = '4096'] = process.argv.slice(2);
  const seed = Number(inputSeed);
  const episodes = Number(inputEpisodes);
  if (!output || !Number.isSafeInteger(seed) || !Number.isSafeInteger(episodes) || episodes < 1) {
    throw Error('Usage: node offline_reply_identification.mjs OUTPUT SEED [EPISODES]');
  }
  const result = report(seed, episodes);
  mkdirSync(output, {recursive: true});
  const keys = Object.keys(result.cells[0]);
  const lines = result.cells.map(row => keys.map(key => row[key]).join(','));
  writeFileSync(join(output, 'reply-identification.csv'), [keys.join(','), ...lines, ''].join('\n'));
  writeFileSync(join(output, 'reply-identification-exact.json'), JSON.stringify(result.exact, null, 2) + '\n');
}

