// The game behind index.html: the program, the reward of every move, the model, and a player who only follows rewards.
// Nothing here draws anything. reports/behaviorgrad/shortest_page.py check compares it with the Python code.
// A box is {row, col} for A and {row} for B. In a game with n places, A comes first, row by row, then B[0] to B[n-1].
const Game = (() => {
  const boxes = n => {
    const out = [];
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) out.push({table: 'A', row: i, col: j, name: `A[${i},${j}]`});
    for (let i = 0; i < n; i++) out.push({table: 'B', row: i, col: 0, name: `B[${i}]`});
    return out;
  };
  const roads = n => n * (n - 1) / 2;
  const a = (n, i, j) => i * n - i * (i + 1) / 2 + j - i - 1;  // number of box A[i,j]
  const b = (n, i) => roads(n) + i;
  const length = (i, j) => (j - i) ** .8;  // km
  const sees = (n, turn) => boxes(n).map(x => x.table === 'A' || x.row < turn);  // B boxes that are still empty cannot be opened

  // The program, played right. numbers: what is in the A boxes. turns[t - 1]: {options: [{open, holds, gives}], pick, writes}
  function right(n, numbers) {
    const B = [0], turns = [];
    for (let t = 1; t < n; t++) {
      const options = [];
      for (let o = 0; o < t; o++) options.push({open: [b(n, o), a(n, o, t)], holds: [B[o], numbers[a(n, o, t)]], gives: B[o] + numbers[a(n, o, t)] * length(o, t)});
      const pick = options.reduce((best, x, o) => x.gives < options[best].gives ? o : best, 0);
      B.push(options[pick].gives);
      turns.push({options, pick, writes: B[t]});
    }
    return {turns, answer: B[n - 1]};
  }

  // The same by trying every way from the first to the last place
  function everyWay(n, numbers) {
    let best = {long: Infinity}, count = 0;
    for (let some = 0; some < 2 ** (n - 2); some++) {
      const way = [0];
      for (let i = 1; i < n - 1; i++) if (some >> (i - 1) & 1) way.push(i);
      way.push(n - 1);
      let long = 0;
      for (let k = 1; k < way.length; k++) long += numbers[a(n, way[k - 1], way[k])] * length(way[k - 1], way[k]);
      count++;
      if (long < best.long) best = {long, way};
    }
    return {...best, count};
  }

  // Rewards. The best move gets 0, every other move less.

  // Look: the log of the odds that go to the right box if you point at box k. The formula of the training at its start:
  // odds fall with the squared distance in rows and columns, and boxes of the table you point at get 1 point more.
  function pointing(n, turn, goal) {
    const all = boxes(n), open = sees(n, turn);
    const raw = all.map((at, k) => {
      if (!open[k]) return null;
      const score = all.map((x, i) => open[i] ? -((at.row - x.row) ** 2) - (x.table === 'A' ? (at.col - x.col) ** 2 : 0) + (x.table === at.table) : -Infinity);
      return score[goal] - logSum([...score, 0]);  // the 0 is for opening nothing, which the model can do too
    });
    const most = Math.max(...raw.filter(v => v !== null));
    return raw.map(v => v === null ? null : v - most);
  }
  const saying = (said, gives) => -((said - gives) ** 2);
  const picking = options => { const best = Math.min(...options.map(o => o.gives)); return options.map(o => best - o.gives); };
  const logSum = v => { const top = Math.max(...v); return top + Math.log(v.reduce((s, x) => s + Math.exp(x - top), 0)); };

  // Boxes next to a box: one row or column away, and the same row of the other table
  function next(n, turn, k) {
    const all = boxes(n), open = sees(n, turn), at = all[k];
    return all.flatMap((x, i) => open[i] && i !== k && (x.table === at.table ? Math.abs(x.row - at.row) < 2 && Math.abs(x.col - at.col) < 2 : x.row === at.row) ? [i] : []);
  }

  // A player who knows nothing and only follows rewards. Each function gets rewards and says where the player ends up, and all moves on the way.
  function walk(rewards, near, start) {
    const way = [start];
    for (;;) {
      const at = way.at(-1), to = near(at).reduce((best, k) => rewards[k] > rewards[best] ? k : best, at);
      if (to === at) return way;
      way.push(to);
    }
  }
  function slide(reward, start) {  // one number, larger or smaller as long as the reward grows, then in smaller steps
    const way = [start];
    let at = start, now = reward(at);
    for (let step = 8; step > .0005; step /= 2) for (let moved = true; moved;) {
      moved = false;
      for (const to of [at + step, at - step]) if (reward(to) > now) { at = to; now = reward(to); way.push(at); moved = true; break; }
    }
    return way;
  }

  // The model at one moment of its training. Same formulas as Parts and alone in behaviorgrad/steps.py
  const unpack = stage => {
    if (stage.parts) return stage.parts;
    const bytes = Uint8Array.from(atob(stage.weights), c => c.charCodeAt(0)), all = new Float32Array(bytes.buffer), out = {};
    let from = 0;
    for (const [name, size] of STUDENT.shapes) { out[name] = all.subarray(from, from + size); from += size; }
    return stage.parts = out;
  };
  const FEATURES = 4, FLAGS = 6;  // turn, 0, 0, option. And the first six options by name

  function points(p, hand, turn, option) {  // the place it points at, and its points for the tables B, A and "nothing"
    const w = [turn, 0, 0, option], flags = option < FLAGS ? [option, FLAGS] : [FLAGS];
    const sum = (weights, wide, z) => flags.reduce((s, f) => s + weights[(hand * 2 * FLAGS + f) * wide + z], 0);
    const place = [0, 1].map(d => w.reduce((s, v, f) => s + v * p.place[(hand * FEATURES + f) * 2 + d], 0) + sum(p.places, 2, d) + p.start[hand * 2 + d]);
    return {place, table: [0, 1, 2].map(z => p.table[hand * 3 + z] + sum(p.tables, 3, z))};
  }
  function looks(p, n, turn, option, hand, at = points(p, hand, turn, option)) {  // log odds of every box, and of "nothing" at the end
    const open = sees(n, turn), sharp = Math.exp(p.sharp[0]);
    const score = boxes(n).map((x, i) => !open[i] ? -Infinity : x.table === 'A' ? -((at.place[0] - x.row) ** 2 + (at.place[1] - x.col) ** 2) * sharp + at.table[1] : -((at.place[0] - x.row) ** 2) * sharp + at.table[0]);
    score.push(at.table[2]);
    const all = logSum(score);
    return score.map(s => s - all);
  }
  function net(x, layers) {
    layers.forEach(([w, bias], i) => {
      const out = Array.from(bias);
      for (let m = 0; m < x.length; m++) for (let k = 0; k < out.length; k++) out[k] += x[m] * w[m * out.length + k];
      x = i < layers.length - 1 ? out.map(v => v > 30 ? v : Math.log1p(Math.exp(v))) : out;
    });
    return x[0];
  }
  function calculate(p, turn, option, holds) {
    const z = STUDENT.sizes, w = [turn, 0, 0, option];
    const x = [...holds.map((v, h) => (v - z.read[h]) / z.reads[h]), ...w.map((v, f) => (v - z.where[f]) / z.wheres[f])];
    return net(x, [[p.calculate0, p.calculate1], [p.calculate2, p.calculate3], [p.calculate4, p.calculate5]]) * z.gives + z.give;
  }
  function choose(p, said) {
    const mean = said.reduce((s, v) => s + v, 0) / said.length;
    const score = said.map(v => net([(v - mean) / STUDENT.sizes.gives], [[p.choose0, p.choose1], [p.choose2, p.choose3]])), all = logSum(score);
    return score.map(s => Math.exp(s - all));
  }
  const top = v => v.reduce((best, x, i) => x > v[best] ? i : best, 0);

  // The model plays alone. It gets the numbers in A and B[0] = 0, and later what it has written itself. open: number of a box, or null for nothing
  function model(stage, n, numbers) {
    const p = unpack(stage), memory = [...numbers, 0], turns = [];
    for (let t = 1; t < n; t++) {
      const options = [];
      for (let o = 0; o < t; o++) {
        const open = [0, 1].map(h => top(looks(p, n, t, o, h))).map(k => k < roads(n) + n ? k : null), holds = open.map(k => k === null ? 0 : memory[k]);
        options.push({open, holds, gives: calculate(p, t, o, holds)});
      }
      const odds = choose(p, options.map(o => o.gives)), pick = top(odds);
      memory[b(n, t)] = options[pick].gives;
      turns.push({options, odds, pick, writes: options[pick].gives});
    }
    return {turns, answer: memory.at(-1)};
  }

  // The model's reward for finding A[option,turn], mean over all options of 7 places, if two of its numbers were different:
  // rowByOption (how much the row grows with the option) and colByTurn (how much the column grows with the turn)
  const TWO = [(FEATURES + 3) * 2, FEATURES * 2 + 1];
  function hill(stage, rowByOption, colByTurn) {
    const p = unpack(stage), n = 7;
    let sum = 0, count = 0;
    for (let t = 1; t < n; t++) for (let o = 0; o < t; o++) {
      const at = points(p, 1, t, o);
      at.place[0] += (rowByOption - p.place[TWO[0]]) * o;
      at.place[1] += (colByTurn - p.place[TWO[1]]) * t;
      sum += looks(p, n, t, o, 1, at)[a(n, o, t)];
      count++;
    }
    return sum / count;
  }
  const two = stage => TWO.map(i => unpack(stage).place[i]);

  // A perfect game in which one box is opened wrongly. Calculating and picking the smallest go on without a mistake.
  function broken(n, numbers, turn, option, hand, box) {
    const memory = [...numbers, 0], good = right(n, numbers);
    good.turns.forEach(({options}, i) => {
      const t = i + 1;
      memory.push(Math.min(...options.map(({open}, o) => {
        const [first, second] = open.map((k, h) => memory[t === turn && o === option && h === hand ? box : k]);
        return first + second * length(o, t);
      })));
    });
    return memory.at(-1);
  }
  return {boxes, roads, a, b, sees, right, everyWay, pointing, saying, picking, next, walk, slide, model, hill, two, broken, length};
})();
