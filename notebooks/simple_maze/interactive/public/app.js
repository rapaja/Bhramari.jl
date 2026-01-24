let mazeData = null;

// Arrow symbols for policy display
const policyArrows = {
    'up': '↑',
    'down': '↓',
    'left': '←',
    'right': '→'
};

// Initialize the maze display
async function initMaze() {
    try {
        const response = await fetch('/maze/state');
        mazeData = await response.json();
        renderMaze();
    } catch (error) {
        console.error('Error loading maze:', error);
    }
}

// Render the maze grid
function renderMaze() {
    const grid = document.getElementById('maze-grid');
    grid.style.gridTemplateColumns = `repeat(${mazeData.width}, 1fr)`;
    grid.innerHTML = '';
    
    for (let i = 0; i < mazeData.height; i++) {
        for (let j = 0; j < mazeData.width; j++) {
            const cell = mazeData.grid[i][j];
            const cellElement = document.createElement('div');
            cellElement.className = `maze-cell cell-${cell.type}`;
            cellElement.onclick = () => clickCell(i, j);
            
            // Cell symbol
            const symbol = getSymbol(cell.type);
            cellElement.innerHTML = `<div>${symbol}</div>`;
            
            // Add value and policy if solved
            if (mazeData.solved && cell.value !== 0) {
                cellElement.innerHTML += `<div class="cell-value">${cell.value.toFixed(1)}</div>`;
                if (cell.policy && cell.type !== 'wall') {
                    cellElement.innerHTML += `<div class="cell-policy">${policyArrows[cell.policy] || ''}</div>`;
                }
            }
            
            grid.appendChild(cellElement);
        }
    }
    
    // Update status
    const status = document.getElementById('status');
    if (mazeData.solved) {
        status.className = 'status solved';
        status.textContent = 'Maze solved! Values and optimal policy displayed.';
    } else {
        status.className = 'status unsolved';
        status.textContent = 'Click "Solve Maze" to compute the optimal policy';
    }
}

// Get symbol for field type
function getSymbol(type) {
    switch (type) {
        case 'normal': return '.';
        case 'wall': return '█';
        case 'goal': return 'G';
        case 'pit': return 'P';
        default: return '?';
    }
}

// Handle cell click
async function clickCell(row, col) {
    try {
        const response = await fetch(`/maze/click/${row}/${col}`, {
            method: 'POST'
        });
        mazeData = await response.json();
        renderMaze();
    } catch (error) {
        console.error('Error clicking cell:', error);
    }
}

// Solve the maze
async function solveMaze() {
    try {
        const response = await fetch('/maze/solve', {
            method: 'POST'
        });
        mazeData = await response.json();
        renderMaze();
    } catch (error) {
        console.error('Error solving maze:', error);
    }
}

// Reset the maze
async function resetMaze() {
    try {
        const response = await fetch('/maze/reset', {
            method: 'POST'
        });
        mazeData = await response.json();
        renderMaze();
    } catch (error) {
        console.error('Error resetting maze:', error);
    }
}

// Initialize when page loads
window.onload = initMaze;
