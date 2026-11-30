
const BOARD_SIZE = 8;
const EMPTY = '.';
const PIECES = ['.', 'o', '8', '+', '*'];

const boardDiv = document.getElementById('board');
const piecesDiv = document.getElementById('pieces');
const positionInput = document.getElementById('position');
const toMove = document.getElementById('to-move');
const statusDiv = document.getElementById('status');

let board = Array.from(
  {length: BOARD_SIZE},
  () => Array(BOARD_SIZE).fill(EMPTY)
);
let selectedPiece = 'o';

function setStatus(message = '') {
  statusDiv.textContent = message;
}

function makePiece(ch) {
  if (ch === '.') return null;

  const piece = document.createElement('div');
  piece.className = 'piece ' +
    ('o8'.includes(ch) ? 'red' : 'black');

  if (ch === '8' || ch === '*') {
    const crown = document.createElement('span');
    crown.className = 'crown';
    crown.textContent = '♛';
    piece.appendChild(crown);
  }
  return piece;
}

function drawSquare(square, ch) {
  square.replaceChildren();
  const piece = makePiece(ch);
  if (piece) square.appendChild(piece);
}

function drawBoard() {
  for (let row = 0; row < BOARD_SIZE; row++) {
    for (let col = 0; col < BOARD_SIZE; col++) {
      drawSquare(
        boardDiv.children[row * BOARD_SIZE + col],
        board[row][col]
      );
    }
  }
  updatePosition();
}

function drawPalette() {
  piecesDiv.replaceChildren();

  for (const ch of PIECES) {
    const square = document.createElement('div');
    square.className = 'square light';
    square.title = ({
      '.': 'Erase',
      'o': 'White man',
      '8': 'White king',
      '+': 'Black man',
      '*': 'Black king'
    })[ch];

    if (ch === selectedPiece)
      square.classList.add('selected');

    drawSquare(square, ch);

    square.addEventListener('click', () => {
      selectedPiece = ch;
      drawPalette();
    });

    piecesDiv.appendChild(square);
  }
}

function makeBoard() {
  for (let row = 0; row < BOARD_SIZE; row++) {
    for (let col = 0; col < BOARD_SIZE; col++) {
      const square = document.createElement('div');
      square.className = 'square ' +
        ((row + col) % 2 ? 'dark' : 'light');

      square.addEventListener('click', () => {
        board[row][col] = selectedPiece;
        drawSquare(square, selectedPiece);
        updatePosition();
        setStatus();
      });

      boardDiv.appendChild(square);
    }
  }
}

function getPosition() {
  return toMove.value + board.map(row => row.join('')).join('');
}

function updatePosition() {
  positionInput.value = getPosition();
}

function loadPosition(text) {
  const fen = text.trim();

  if (!/^[01][.o8+*]{64}$/.test(fen)) {
    setStatus(
      'Invalid position: expected player 0 or 1 followed by 64 cells.'
    );
    return false;
  }

  toMove.value = fen[0];
  const cells = fen.slice(1);

  board = Array.from({length: BOARD_SIZE}, (_, row) =>
    [...cells.slice(row * BOARD_SIZE, (row + 1) * BOARD_SIZE)]
  );

  drawBoard();
  setStatus();
  return true;
}

function standardPosition() {
  board = Array.from({length: BOARD_SIZE}, (_, row) =>
    Array.from({length: BOARD_SIZE}, (_, col) => {
      if ((row + col) % 2 === 0) return '.';
      if (row < 3) return '+';
      if (row >= 5) return 'o';
      return '.';
    })
  );

  toMove.value = '1'; // Black moves first
  drawBoard();
  setStatus();
}

function clearBoard() {
  board = Array.from(
    {length: BOARD_SIZE},
    () => Array(BOARD_SIZE).fill('.')
  );
  drawBoard();
  setStatus();
}

function launchGame() {
  // Accept a position pasted directly into the text field,
  // even if Load Position wasn't clicked.
  if (!loadPosition(positionInput.value)) return;

  const params = new URLSearchParams({
    player0: document.getElementById('player0').value,
    player1: document.getElementById('player1').value,
    fen: getPosition()
  });

  window.open(
    `checkers_game.html?${params.toString()}`,
    '_blank'
  );
}

document.getElementById('standard')
  .addEventListener('click', standardPosition);

document.getElementById('clear')
  .addEventListener('click', clearBoard);

document.getElementById('load')
  .addEventListener('click', () =>
    loadPosition(positionInput.value)
  );

document.getElementById('copy')
  .addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText(getPosition());
      setStatus('Position copied.');
    } catch (error) {
      positionInput.select();
      setStatus('Select and copy the position string.');
    }
  });

document.getElementById('launch')
  .addEventListener('click', launchGame);

toMove.addEventListener('change', updatePosition);

makeBoard();
drawPalette();
standardPosition();

