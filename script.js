/* script.js
   Module de simulation/benchmark pour Hex (logique pure, sans DOM graphique).
   Fourni :
   - representation board (2D array)
   - checkWin(board, player) (pure)
   - simulateMove(board, player, r, c)
   - minimax naive & alpha-beta
   - fonctions d'exécution unique et de benchmark
*/

// ---------- Configuration et utilitaires ----------
const MIN_SIZE = 2;
const MAX_SIZE = 8;

let boardSize = Number(document.getElementById('size').value) || 3;
let board = createEmptyBoard(boardSize);
let currentPlayer = Number(document.getElementById('player').value) || 1;

const statusEl = document.getElementById('status');
const resultEl = document.getElementById('result');
const timingsEl = document.getElementById('timings');
const boardDumpEl = document.getElementById('boardDump');

function setStatus(s) { statusEl.textContent = s; }
function dump(s) { resultEl.textContent = s; }
function dumpTimings(s) { timingsEl.textContent = s; }
function dumpBoard(b) { boardDumpEl.textContent = boardToString(b); }

// ---------- Board helpers ----------
function createEmptyBoard(n) {
    boardSize = Math.max(MIN_SIZE, Math.min(MAX_SIZE, Number(n) || MIN_SIZE));
    return Array.from({ length: boardSize }, () => Array(boardSize).fill(0));
}

function cloneBoard(b) {
    return b.map(row => row.slice());
}

function boardToString(b) {
    return b.map(row => row.map(cell => (cell === 0 ? '.' : (cell === 1 ? 'B' : 'R'))).join(' ')).join('\n');
}

// neighbors for odd-r offset (pointy-top layout logic)
// we only need logical neighbors for connectivity; this set matches previous code
function getNeighbors(row, col) {
    const dirs = [[-1,0],[-1,1],[0,-1],[0,1],[1,-1],[1,0]];
    const out = [];
    for (const [dr, dc] of dirs) {
        const nr = row + dr, nc = col + dc;
        if (nr >= 0 && nr < boardSize && nc >= 0 && nc < boardSize) out.push([nr, nc]);
    }
    return out;
}

// ---------- Win detection (pure, receives board) ----------
function checkWinOnBoard(tempBoard, player) {
    const N = boardSize;
    const visited = Array.from({ length: N }, () => Array(N).fill(false));
    const stack = [];

    if (player === 1) {
        // Bleu : haut -> bas : start from row 0
        for (let c = 0; c < N; c++) {
            if (tempBoard[0][c] === 1) stack.push([0, c]);
        }
        while (stack.length) {
            const [r, c] = stack.pop();
            if (visited[r][c]) continue;
            visited[r][c] = true;
            if (r === N - 1) return true;
            for (const [nr, nc] of getNeighbors(r, c)) {
                if (!visited[nr][nc] && tempBoard[nr][nc] === 1) stack.push([nr, nc]);
            }
        }
        return false;
    } else {
        // Rouge : gauche -> droite : start from col 0
        for (let r = 0; r < N; r++) {
            if (tempBoard[r][0] === 2) stack.push([r, 0]);
        }
        while (stack.length) {
            const [r, c] = stack.pop();
            if (visited[r][c]) continue;
            visited[r][c] = true;
            if (c === N - 1) return true;
            for (const [nr, nc] of getNeighbors(r, c)) {
                if (!visited[nr][nc] && tempBoard[nr][nc] === 2) stack.push([nr, nc]);
            }
        }
        return false;
    }
}

// ---------- Move simulation ----------
function simulateMoveOnBoard(tempBoard, player, r, c) {
    const copy = cloneBoard(tempBoard);
    copy[r][c] = player;
    return copy;
}

// ---------- Minimax naive (bruteforce) ----------
function minimaxNaive(tempBoard, playerToMove, depthLimit = 0, depth = 0) {
    // Terminal checks operate on tempBoard (pure)
    if (checkWinOnBoard(tempBoard, 1)) return +1000 - depth;
    if (checkWinOnBoard(tempBoard, 2)) return -1000 + depth;

    // gather moves
    const moves = [];
    for (let r = 0; r < boardSize; r++) {
        for (let c = 0; c < boardSize; c++) {
            if (tempBoard[r][c] === 0) moves.push([r, c]);
        }
    }
    if (moves.length === 0) return 0;
    if (depthLimit > 0 && depth >= depthLimit) return 0; // depth cutoff (optional)

    if (playerToMove === 1) {
        let best = -Infinity;
        for (const [r, c] of moves) {
            const nb = simulateMoveOnBoard(tempBoard, 1, r, c);
            const val = minimaxNaive(nb, 2, depthLimit, depth + 1);
            if (val > best) best = val;
        }
        return best;
    } else {
        let best = Infinity;
        for (const [r, c] of moves) {
            const nb = simulateMoveOnBoard(tempBoard, 2, r, c);
            const val = minimaxNaive(nb, 1, depthLimit, depth + 1);
            if (val < best) best = val;
        }
        return best;
    }
}

// ---------- Alpha-Beta (simple, for comparison) ----------
function minimaxAlphaBeta(tempBoard, playerToMove, alpha = -Infinity, beta = Infinity, depthLimit = 0, depth = 0) {
    if (checkWinOnBoard(tempBoard, 1)) return +1000 - depth;
    if (checkWinOnBoard(tempBoard, 2)) return -1000 + depth;

    const moves = [];
    for (let r = 0; r < boardSize; r++) {
        for (let c = 0; c < boardSize; c++) {
            if (tempBoard[r][c] === 0) moves.push([r, c]);
        }
    }
    if (moves.length === 0) return 0;
    if (depthLimit > 0 && depth >= depthLimit) return 0;

    if (playerToMove === 1) {
        let best = -Infinity;
        for (const [r, c] of moves) {
            const nb = simulateMoveOnBoard(tempBoard, 1, r, c);
            const val = minimaxAlphaBeta(nb, 2, alpha, beta, depthLimit, depth + 1);
            if (val > best) best = val;
            alpha = Math.max(alpha, best);
            if (beta <= alpha) break; // prune
        }
        return best;
    } else {
        let best = Infinity;
        for (const [r, c] of moves) {
            const nb = simulateMoveOnBoard(tempBoard, 2, r, c);
            const val = minimaxAlphaBeta(nb, 1, alpha, beta, depthLimit, depth + 1);
            if (val < best) best = val;
            beta = Math.min(beta, best);
            if (beta <= alpha) break; // prune
        }
        return best;
    }
}

// ---------- Compute best move wrapper ----------
function computeBestMove(player, algorithm = 'minimax', depthLimit = 0) {
    let bestMove = null;
    let bestScore = player === 1 ? -Infinity : Infinity;

    for (let r = 0; r < boardSize; r++) {
        for (let c = 0; c < boardSize; c++) {
            if (board[r][c] !== 0) continue;
            const simulated = simulateMoveOnBoard(board, player, r, c);
            let score;
            if (algorithm === 'minimax') {
                score = minimaxNaive(simulated, player === 1 ? 2 : 1, depthLimit, 1);
            } else {
                score = minimaxAlphaBeta(simulated, player === 1 ? 2 : 1, -Infinity, Infinity, depthLimit, 1);
            }
            if (player === 1) {
                if (score > bestScore) { bestScore = score; bestMove = { r, c, score }; }
            } else {
                if (score < bestScore) { bestScore = score; bestMove = { r, c, score }; }
            }
        }
    }
    return bestMove;
}

// ---------- UI actions ----------
document.getElementById('newBoard').addEventListener('click', () => {
    const n = Math.max(MIN_SIZE, Math.min(MAX_SIZE, parseInt(document.getElementById('size').value, 10) || MIN_SIZE));
    boardSize = n;
    board = createEmptyBoard(n);
    currentPlayer = Number(document.getElementById('player').value) || 1;
    setStatus(`Nouveau plateau ${n}×${n} créé`);
    dumpBoard(board);
    dump('—');
    dumpTimings('—');
});

document.getElementById('randomBoard').addEventListener('click', () => {
    // Remplit le plateau de manière aléatoire (0/1/2) mais évite écraser tout par 0
    for (let r = 0; r < boardSize; r++) {
        for (let c = 0; c < boardSize; c++) {
            const p = Math.random();
            board[r][c] = p < 0.6 ? 0 : (p < 0.8 ? 1 : 2); // ~60% empty
        }
    }
    setStatus('Plateau rempli aléatoirement');
    dumpBoard(board);
});

document.getElementById('computeBest').addEventListener('click', () => {
    currentPlayer = Number(document.getElementById('player').value) || 1;
    const algorithm = document.getElementById('algorithm').value;
    const depthLimit = Number(document.getElementById('depthLimit').value) || 0;

    setStatus('Calcul en cours (1 exécution) ...');
    const t0 = performance.now();
    const move = computeBestMove(currentPlayer, algorithm, depthLimit);
    const t1 = performance.now();
    if (!move) {
        dump('Aucun coup disponible');
        dumpTimings(`Durée: ${(t1 - t0).toFixed(2)} ms`);
    } else {
        dump(`Meilleur coup pour joueur ${currentPlayer === 1 ? 'Bleu' : 'Rouge'} : (r=${move.r}, c=${move.c}) score=${move.score}`);
        dumpTimings(`Durée: ${(t1 - t0).toFixed(2)} ms`);
    }
});

document.getElementById('benchmark').addEventListener('click', () => {
    const iterations = Math.max(1, Math.min(200, Number(document.getElementById('iterations').value) || 10));
    currentPlayer = Number(document.getElementById('player').value) || 1;
    const algorithm = document.getElementById('algorithm').value;
    const depthLimit = Number(document.getElementById('depthLimit').value) || 0;

    setStatus(`Benchmark ${iterations} exéc. — alg=${algorithm} — depthLimit=${depthLimit}`);
    const times = [];
    // run iterations on the same board to measure raw algorithm time
    for (let i = 0; i < iterations; i++) {
        const t0 = performance.now();
        computeBestMove(currentPlayer, algorithm, depthLimit);
        const t1 = performance.now();
        times.push(t1 - t0);
    }
    const sum = times.reduce((a,b) => a+b, 0);
    const avg = sum / times.length;
    dump(`Benchmark terminé — moyenne ${(avg).toFixed(2)} ms (min ${(Math.min(...times)).toFixed(2)} ms, max ${(Math.max(...times)).toFixed(2)} ms)`);
    dumpTimings(JSON.stringify(times.map(v => Number(v.toFixed(2)))));
});

// initialisation
(function init() {
    const n = Math.max(MIN_SIZE, Math.min(MAX_SIZE, parseInt(document.getElementById('size').value, 10) || MIN_SIZE));
    boardSize = n;
    board = createEmptyBoard(n);
    currentPlayer = Number(document.getElementById('player').value) || 1;
    dumpBoard(board);
    setStatus('Prêt');
})();
