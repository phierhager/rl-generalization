import {writeFileSync} from 'node:fs';

import {BASE, WIDTH, WORDS, TRUE_BOOK, BALLS, BITS, perfectBooks, shuffled} from './offline_reply_identification.mjs';

const BUDGETS = [0, 8, 16, 24, 32, 48, 64];
const HORIZON = 6;
const METHODS = ['unique_offline_decoder', 'per_request_consensus', 'sequential_consensus'];
const THRESHOLDS = [4, 5, 6];

function setup() {
  const books = perfectBooks();
  const support = WORDS.map((_, word) => books.reduce((mask, book, index) =>
    book.includes(word) ? mask : mask | (1n << BigInt(index)), 0n));
  const decoded = WORDS.map((_, word) => books.map(book => WORDS[book.find(center => BALLS[center] & BITS[word])]));
  const commands = decoded.map(alternatives => Array.from({length: WIDTH}, (_, field) =>
    Array.from({length: BASE}, (_, action) => alternatives.reduce((mask, response, index) =>
      response[field] === action ? mask | (1n << BigInt(index)) : mask, 0n))));
  const trueIndex = books.findIndex(book => book.join(',') === TRUE_BOOK.join(','));
  if (trueIndex < 0) throw Error('Missing the true codebook');
  return {support, decoded, commands, trueIndex, possibilities: (1n << BigInt(books.length)) - 1n};
}

function test(model, seed, draws) {
  const random = shuffled(seed);
  const results = BUDGETS.map(() => METHODS.map(() => ({certified: 0, success: [0, 0, 0], total: [0, 0, 0]})));
  const observations = WORDS.flatMap((_, word) => TRUE_BOOK.includes(word) ? [] : [word]);
  const sampleWord = () => observations[Math.floor(random() * observations.length)];
  const truth = 1n << BigInt(model.trueIndex);
  for (let draw = 0; draw < draws; draw += 1) {
    const future = Array.from({length: HORIZON}, () => [sampleWord(), Math.floor(random() * WIDTH)]);
    let offline = model.possibilities;
    let read = 0;
    BUDGETS.forEach((budget, slot) => {
      while (read < budget) {
        offline &= model.support[sampleWord()];
        read += 1;
      }
      if (!(offline & truth)) throw Error('A compatible codebook should survive every true reply');
      const certified = [offline === truth ? HORIZON : 0, 0, 0];
      let continued = offline;
      for (const [word, field] of future) {
        const local = offline & model.support[word];
        continued &= model.support[word];
        [local, continued].forEach((options, index) => {
          const actions = model.commands[word][field];
          const decision = actions.findIndex(matches => (matches & options) === options);
          if (decision >= 0) {
            if (decision !== model.decoded[word][model.trueIndex][field]) throw Error('Wrong exact certificate');
            certified[index + 1] += 1;
          }
        });
      }
      certified.forEach((motions, method) => {
        const cell = results[slot][method];
        cell.certified += motions;
        THRESHOLDS.forEach((threshold, criterion) => {
          if (motions >= threshold) {
            cell.success[criterion] += 1;
            cell.total[criterion] += motions;
          }
        });
      });
    });
  }
  return results.flatMap((byMethods, slot) => byMethods.flatMap((cell, method) =>
    THRESHOLDS.map((threshold, criterion) => ({
      offline_replies: BUDGETS[slot], method: METHODS[method], needed: threshold, draws,
      certified_actions: cell.certified, rewarded_episodes: cell.success[criterion],
      rewarded_commitments: cell.total[criterion], oracle_gain: cell.total[criterion] / (draws * HORIZON)
    }))));
}

const [output, seedText, drawsText = '16384'] = process.argv.slice(2);
const seed = Number(seedText);
const draws = Number(drawsText);
if (!output || !Number.isSafeInteger(seed) || !Number.isSafeInteger(draws) || draws < 1) {
  throw Error('Usage: node offline_reply_decision_frontier.mjs OUTPUT SEED [DRAWS]');
}
const data = test(setup(), seed, draws);
const keys = Object.keys(data[0]);
writeFileSync(output, [keys.join(','), ...data.map(row => keys.map(key => row[key]).join(',')), ''].join('\n'));
