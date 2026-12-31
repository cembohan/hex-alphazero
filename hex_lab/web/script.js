const $ = (id) => document.getElementById(id);
const STEP = 500;      // milliseconds per move shown, so that fast players can be followed
let players = [];
let state = null;      // the game as the server has it
let shown = 0;         // how many of its moves are on the board
let following = true;  // false while looking back
let sent = false;      // a click is on its way

// ---- choosing players ----

async function loadPlayers() {
  players = await (await fetch('/players')).json();
  const menus = [$('player0'), $('player1')];
  for (const menu of menus) {
    let group = null;
    for (const p of players) {
      if (p.group && group?.label !== p.group) {
        group = document.createElement('optgroup');
        group.label = p.group;
        menu.append(group);
      }
      (p.group ? group : menu).append(new Option(p.label, p.key));
    }
    menu.addEventListener('change', showSimulations);
  }
  const strongest = players.find((p) => p.network);  // the newest network of the first run
  if (strongest) menus[1].value = strongest.key;
  showSimulations();
}

function showSimulations() {
  for (const i of [0, 1]) {
    const isNetwork = players.find((p) => p.key === $(`player${i}`).value)?.network;
    $(`simulations${i}`).parentElement.hidden = !isNetwork;
    $(`simulations${i}`).disabled = !isNetwork;
  }
  $('contest').disabled = [0, 1].some((i) => $(`player${i}`).value === 'human');
}

$('exchange').addEventListener('click', () => {
  for (const name of ['player', 'simulations']) {
    const [a, b] = [$(`${name}0`), $(`${name}1`)];
    [a.value, b.value] = [b.value, a.value];
  }
  showSimulations();
});

$('temperature').addEventListener('input', () => { $('temperature-shown').textContent = $('temperature').value; });

$('setup').addEventListener('submit', async (event) => {
  event.preventDefault();
  $('begin').disabled = true;
  try {
    const started = await post('/start', {
      ...choice(),
      temperature: +$('temperature').value,
      start: $('start').value,
      swap: $('start').value === 'swap',
    });
    accept(started);
  } catch (e) {
    $('status').textContent = e.message;
  } finally {
    $('begin').disabled = false;
  }
});

const choice = () => ({
  players: [$('player0').value, $('player1').value],
  simulations: [+$('simulations0').value, +$('simulations1').value],
});

// ---- many games at once ----

$('contest').addEventListener('click', async () => {
  if (!$('setup').reportValidity()) return;
  $('contest').disabled = true;
  try {
    showMatch(await post('/match', choice()));
  } catch (e) {
    $('status').textContent = e.message;
  }
  showSimulations();
});

$('match-stop').addEventListener('click', () => post('/match/stop', {}));

function showMatch(m) {
  $('match').hidden = !m;
  if (!m) return;
  const done = m.wins[0] + m.wins[1], running = !m.finished && !m.stopped;
  for (const i of [0, 1]) {
    $(`name${i}`).textContent = m.names[i] + (m.simulations[i] ? ` · ${m.simulations[i]} simulations` : '');
    $('bar').children[i].style.width = `${(100 * m.wins[i]) / m.games}%`;
  }
  $('wins').textContent = `${m.wins[0]} – ${m.wins[1]}`;
  $('match-status').textContent = m.error ? `The match failed. ${m.error}`
    : `${running ? 'Playing' : done < m.games ? 'Stopped' : 'Finished'}: ${done} of ${m.games} games`;
  $('match-stop').hidden = !running;
}

async function post(url, body) {
  const answer = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  const data = await answer.json();
  if (!answer.ok) throw new Error(data.error);
  return data;
}

// ---- the game ----

function accept(news) {
  if (!news || (state && news.number < state.number)) return;
  if (!state || news.number !== state.number) {
    shown = news.opening;
    following = true;
    sent = false;
  } else if (news.moves.length < state.moves.length) {
    return;  // an answer that was overtaken
  }
  if (state && news.moves.length !== state.moves.length) sent = false;
  state = news;
  render();
}

/** The board after the first `count` moves: stones by cell, and which player is red. */
function replay(count) {
  const swap = state.size ** 2, stones = {};
  let red = 0;
  state.moves.slice(0, count).forEach((action, i) => {
    if (action === swap) red = 1;  // the stone stays, the players exchange colours
    else stones[action] = i % 2 === red ? 'red' : 'blue';
  });
  return { stones, red };
}

const mayMove = () => state && state.waiting && !sent && shown === state.moves.length;

async function move(action) {
  if (!mayMove()) return;
  sent = true;
  render();
  try {
    await post('/move', { number: state.number, action });
    following = true;
  } catch (e) {
    sent = false;
    render();
    $('status').textContent = e.message;
  }
}

$('swap').addEventListener('click', () => move(state.size ** 2));

function look(to) {
  if (!state) return;
  shown = Math.max(0, Math.min(to, state.moves.length));
  following = shown === state.moves.length;
  render();
}
$('first').addEventListener('click', () => look(0));
$('back').addEventListener('click', () => look(shown - 1));
$('forward').addEventListener('click', () => look(shown + 1));
$('last').addEventListener('click', () => look(Infinity));
document.addEventListener('keydown', (e) => {
  if (e.target.matches('input, select')) return;
  if (e.key === 'ArrowLeft') look(shown - 1);
  if (e.key === 'ArrowRight') look(shown + 1);
});

// ---- drawing ----

const R = 30, W = Math.sqrt(3) * R;
const centre = (r, c) => [W * (c + r / 2 + 0.5) + 6, R * (1.5 * r + 1) + 6];
const corner = (r, c, k) => {  // 0 is the top, then clockwise
  const [x, y] = centre(r, c), a = (k * Math.PI) / 3 - Math.PI / 2;
  return [x + R * Math.cos(a), y + R * Math.sin(a)];
};
const middle = (a, b) => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];

function shape(kind, attributes, className) {
  const el = document.createElementNS('http://www.w3.org/2000/svg', kind);
  for (const [k, v] of Object.entries(attributes)) el.setAttribute(k, v);
  el.setAttribute('class', className);
  $('board').append(el);
  return el;
}

function draw(size, stones, lastCell) {
  const board = $('board'), n = size - 1, rows = [...Array(size).keys()];
  board.replaceChildren();
  board.setAttribute('viewBox', `0 0 ${W * (size + n / 2) + 12} ${R * (1.5 * n + 2) + 12}`);
  for (const r of rows) for (const c of rows) {
    const cell = r * size + c, colour = stones[cell] ?? 'empty';
    const el = shape('polygon', { points: [0, 1, 2, 3, 4, 5].map((k) => corner(r, c, k)).join(' ') }, `cell ${colour}`);
    el.dataset.cell = cell;
    const title = document.createElementNS('http://www.w3.org/2000/svg', 'title');
    title.textContent = `r${r + 1}c${c + 1}`;
    el.append(title);
    el.addEventListener('click', () => { if (colour === 'empty') move(cell); });
    if (cell === lastCell) {
      const [cx, cy] = centre(r, c);
      shape('circle', { cx, cy, r: 6 }, 'mark');
    }
  }
  // Red joins top and bottom, blue left and right. They share the two sharp corners.
  const topRight = middle(corner(0, n, 0), corner(0, n, 1)), bottomLeft = middle(corner(n, 0, 3), corner(n, 0, 4));
  const edge = (points, colour) => shape('polyline', { points: points.join(' ') }, `edge ${colour}`);
  edge([...rows.flatMap((c) => [corner(0, c, 5), corner(0, c, 0)]), topRight], 'red');
  edge([bottomLeft, ...rows.flatMap((c) => [corner(n, c, 3), corner(n, c, 2)])], 'red');
  edge([...rows.flatMap((r) => [corner(r, 0, 5), corner(r, 0, 4)]), bottomLeft], 'blue');
  edge([topRight, ...rows.flatMap((r) => [corner(r, n, 1), corner(r, n, 2)])], 'blue');
}

function render() {
  const { stones, red } = replay(shown), swap = state.size ** 2;
  const live = shown === state.moves.length, over = live && state.winner !== null;
  const last = state.moves[shown - 1], mine = mayMove();
  draw(state.size, stones, last === swap ? state.moves[0] : last);
  $('board').classList.toggle('mine', Boolean(mine));

  for (const i of [0, 1]) {
    const side = $(`side${i}`), colour = i === red ? 'red' : 'blue';
    side.className = `side ${colour}${!over && shown % 2 === i ? ' acting' : ''}`;
    side.querySelector('b').textContent = state.names[i];
    let chance = null;  // what this player thought at its latest move shown
    for (let k = i; k < shown; k += 2) chance = state.chances[k];
    side.querySelector('span').textContent = (i === red ? 'Red, top to bottom' : 'Blue, left to right')
      + (chance === null ? '' : ` · sees ${Math.round(100 * chance)}% to win`);
  }

  const name = (i) => (state.humans[i] && !state.humans[1 - i] ? 'You' : state.names[i]);
  const colourOf = (i) => (i === red ? 'Red' : 'Blue');
  const actor = shown % 2;
  let text;
  if (state.error) text = `The game stopped. ${state.error}`;
  else if (over) text = `${name(state.winner)} won as ${colourOf(state.winner)}`;
  else if (!live) text = following ? `${colourOf(actor)} to move` : 'Looking back';
  else if (mine) text = `Your move, ${colourOf(actor)}`;
  else if (last === swap) text = 'Swapped: the players exchanged colours';
  else text = `${state.names[state.to_act]} is thinking`;
  $('status').textContent = text;

  $('ply').textContent = `Move ${shown} of ${state.moves.length}`;
  $('first').disabled = $('back').disabled = shown === 0;
  $('forward').disabled = $('last').disabled = live;
  $('swap').hidden = !(mine && state.swap_legal);
}

setInterval(() => {
  if (state && following && shown < state.moves.length) { shown += 1; render(); }
}, STEP);

async function poll() {
  try {
    // A finished game no longer changes, but another tab may have started a new one.
    accept(await (await fetch('/state')).json());
    showMatch(await (await fetch('/match')).json());
  } catch {
    $('status').textContent = 'No connection to the server. Is hex_lab.play still running?';
  }
  setTimeout(poll, 400);
}

draw(7, {}, null);
loadPlayers().then(poll);
