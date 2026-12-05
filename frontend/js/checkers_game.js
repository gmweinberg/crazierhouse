
// Checkers game frontend, modeled on crazy_game.js.
// OpenSpiel custom-board format: one current-player digit, then 64 board cells.
// 'o' = white/red man, '8' = white/red king;
// '+' = black man, '*' = black king; '.' = empty.
// NOTE: Verify color/player mapping against your CheckersState before finalizing labels.

const urlParams = new URLSearchParams(window.location.search);
const player0 = urlParams.get('player0') || 'human';
const player1 = urlParams.get('player1') || 'bot';
const fen = urlParams.get('fen') || '';
const BOARD_SIZE = 8;

let ws = null;
let selectedFrom = null;
let boardState = Array.from({length: BOARD_SIZE}, () => Array(BOARD_SIZE).fill('.'));
let currentPlayer = null;
let gameOver = false;
const boardDiv = document.getElementById('board');
const statusDiv = document.getElementById('status');
const errorDiv = document.getElementById('error');

function setError(message = '') { errorDiv.textContent = message; }

function makeBoard() {
  for (let row = 0; row < BOARD_SIZE; row++) {
    for (let col = 0; col < BOARD_SIZE; col++) {
      const square = document.createElement('div');
      square.className = 'square ' + ((row + col) % 2 ? 'dark' : 'light');
      square.dataset.row = row;
      square.dataset.col = col;
      square.addEventListener('click', onSquareClick);
      boardDiv.appendChild(square);
    }
  }
}

function parseBoard(board) {
  // Accept the custom board string, or a pre-parsed 8x8 array.
  if (Array.isArray(board) && board.length === BOARD_SIZE) {
    return board.map(row => typeof row === 'string' ? [...row] : [...row]);
  }
  if (typeof board !== 'string') throw new Error('Missing checkers board');
  const raw = board.trim();
  const cells = raw.length === 65 ? raw.slice(1) : raw;
  if (cells.length !== 64 || /[^.o8+*]/.test(cells)) {
    throw new Error('Invalid checkers board string');
  }
  return Array.from({length: BOARD_SIZE}, (_, r) => [...cells.slice(r * 8, (r + 1) * 8)]);
}

function drawBoard(board) {
  boardState = parseBoard(board);
  for (let row = 0; row < BOARD_SIZE; row++) {
    for (let col = 0; col < BOARD_SIZE; col++) {
      const square = boardDiv.children[row * BOARD_SIZE + col];
      square.replaceChildren();
      const ch = boardState[row][col];
      if (ch === '.') continue;
      const piece = document.createElement('div');
      piece.className = 'piece ' + ('o8'.includes(ch) ? 'red' : 'black');
      if (ch === '8' || ch === '*') {
        const crown = document.createElement('span');
        crown.className = 'crown';
        crown.textContent = '♛';
        piece.appendChild(crown);
      }
      square.appendChild(piece);
    }
  }
}

function clearSelection() {
  selectedFrom = null;
  for (const square of boardDiv.children) square.classList.remove('selected');
}


function coordsToLAN(square) {
  const file = String.fromCharCode('a'.charCodeAt(0) + square.col);
  const rank = BOARD_SIZE - square.row;
  return file + rank;
}


function onSquareClick(event) {
  if (!ws || ws.readyState !== WebSocket.OPEN || gameOver) return;
  const row = Number(event.currentTarget.dataset.row);
  const col = Number(event.currentTarget.dataset.col);
  const ch = boardState[row][col];

  if (!selectedFrom) {
    if (ch === '.') return;
    selectedFrom = {row, col};
    event.currentTarget.classList.add('selected');
    return;
  }
  if (selectedFrom.row === row && selectedFrom.col === col) {
    clearSelection();
    return;
  }
  // Clicking another occupied square changes the selected piece.
  if (ch !== '.') {
    clearSelection();
    selectedFrom = {row, col};
    event.currentTarget.classList.add('selected');
    return;
  }

  // Each jump is sent separately. The server enforces mandatory captures and
  // decides whether the same player must jump again.
	const move = coordsToLAN(selectedFrom) + coordsToLAN({row, col});
  ws.send(JSON.stringify({
    cmd: 'move',
		move: move,
  }));
  clearSelection();
}

function handleMessage(msg) {
  if (msg.type === 'state') {

    gameOver = Boolean(msg.terminal);
    clearSelection();

    // Depending on the server, msg.board may be a string or a matrix.
    drawBoard(msg.board);
    if (Number.isInteger(msg.current_player)) currentPlayer = msg.current_player;
    else if (typeof msg.board === 'string' && /^[01]/.test(msg.board) && msg.board.length === 65)
      currentPlayer = Number(msg.board[0]);
    statusDiv.textContent = currentPlayer === null ? '' : `Player ${currentPlayer} to move`;
    setError();
  } else if (msg.type === 'terminal') {
    gameOver = true;
    clearSelection();
    statusDiv.textContent = msg.result || 'Game over';
  } else if (msg.type === 'error') {
    setError(msg.message || 'Move rejected');
  }
}

function openConnection() {
  ws = new WebSocket('ws://127.0.0.1:8000/ws');
  ws.onopen = () => ws.send(JSON.stringify({
    cmd: 'newgame', game: 'checkers', player0, player1, fen
  }));
  ws.onmessage = event => {
    try { handleMessage(JSON.parse(event.data)); }
    catch (error) { console.error('Checkers message error:', error, event.data); setError(error.message); }
  };
  ws.onerror = () => setError('WebSocket error');
  ws.onclose = () => { if (!gameOver) setError('Connection closed'); };
}


function sendCommand(cmd) {
  if (!ws || ws.readyState !== WebSocket.OPEN) {
    setError('Not connected to server');
    return;
  }

  ws.send(JSON.stringify({cmd}));
}

document.getElementById('pause-btn').addEventListener('click', () => {
  sendCommand('pause');
});

document.getElementById('unpause-btn').addEventListener('click', () => {
  sendCommand('unpause');
});

document.getElementById('undo-btn').addEventListener('click', () => {
  clearSelection();
  sendCommand('undo');
});


makeBoard();
openConnection();

