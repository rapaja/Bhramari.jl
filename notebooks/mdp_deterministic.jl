# Deterministic Markov Decision Process (DMDP) implementation in Julia

using Printf

# ====================================================================
# MAZE MDP IMPLEMENTATION
# ====================================================================

abstract type MarkovDecisionProcess end
to_std_tuple(dmdp::MarkovDecisionProcess) = error("Not implemented for type $(typeof(dmdp))")
 
abstract type DeterministicMarkovDecisionProcess <: MarkovDecisionProcess end


function bellman_update(dmdp::DeterministicMarkovDecisionProcess, v)
    S, A, f, h, γ = to_std_tuple(dmdp)
    v_new = similar(v)
    for s in S
        v_new[s] = maximum([h(s, a) + γ * v[f(s, a)] for a in A])
    end
    return v_new
end

function bellman_update!(dmdp::DeterministicMarkovDecisionProcess, v)
    S, A, f, h, γ = to_std_tuple(dmdp)
    δ = 0.0
    for s in S
        v_new = maximum([h(s, a) + γ * v[f(s, a)] for a in A])
        δ = max(δ, abs(v_new - v[s]))
        v[s] = v_new
    end
    return δ
end

function initial_value_function(dmdp::DeterministicMarkovDecisionProcess)
    S, _, _, _, _ = to_std_tuple(dmdp) 
    return Dict(s => 0.0 for s in S)
end

function value_iteration(dmdp::DeterministicMarkovDecisionProcess; tol=1e-6, max_iter=1000)
    v = initial_value_function(dmdp)
    for _ in 1:max_iter
        δ = bellman_update!(dmdp, v)
        if δ < tol
            break
        end
    end
    return v
end

function extract_policy(dmdp::DeterministicMarkovDecisionProcess, v)
    S, A, f, h, γ = to_std_tuple(dmdp)
    policy = Dict{eltype(S), eltype(A)}()
    for s in S
        q = Dict(a => h(s, a) + γ * v[f(s, a)] for a in A)
        best_a = argmax(q)
        policy[s] = best_a
    end
    return policy
end

function policy_evaluation(dmdp::DeterministicMarkovDecisionProcess, policy; tol=1e-6, max_iter=1000)
    S, _, f, h, γ = to_std_tuple(dmdp)
    v = initial_value_function(dmdp)
    for _ in 1:max_iter
        δ = 0.0
        for s in S
            a = policy[s]
            v_new = h(s, a) + γ * v[f(s, a)]
            δ = max(δ, abs(v_new - v[s]))
            v[s] = v_new
        end
        if δ < tol
            break
        end
    end
    return v
end

function policy_iteration(dmdp::DeterministicMarkovDecisionProcess; tol=1e-6, max_iter=100)
    S, A, f, h, γ = to_std_tuple(dmdp)    
    policy = Dict(s => first(A) for s in S)
    for _ in 1:max_iter
        v = policy_evaluation(dmdp, policy; tol=tol)
        policy_stable = true
        for s in S
            old_a = policy[s]
            q = Dict(a => h(s, a) + γ * v[f(s, a)] for a in A)
            best_a = argmax(q)
            policy[s] = best_a
            if old_a != best_a
                policy_stable = false
            end
        end
        if policy_stable
            break
        end
    end
    return policy
end

# ====================================================================
# MAZE MDP IMPLEMENTATION
# ====================================================================

# Abstract field type system for extensibility
abstract type MazeField end

# Concrete field types
struct NormalField <: MazeField
    reward::Float64
end
NormalField() = NormalField(-1.0)  # Default normal field with -1 reward

struct WallField <: MazeField end
struct GoalField <: MazeField end

# Get reward for different field types
get_reward(field::NormalField) = field.reward
get_reward(::WallField) = -Inf  # Should never happen due to transition function
get_reward(::GoalField) = 0.0


# Maze MDP structure
struct MazeMDP <: DeterministicMarkovDecisionProcess
    grid::Matrix{MazeField}
    γ::Float64  # discount factor
end

# Constructor with default parameters
function MazeMDP(grid::Matrix{MazeField}; γ=0.9)
    return MazeMDP(grid, γ)
end

# Actions for maze navigation
const MAZE_ACTIONS = [:up, :down, :left, :right]

# State representation: (row, col) tuples
function get_states(maze::MazeMDP)
    states = Tuple{Int,Int}[]
    for i in 1:size(maze.grid, 1)
        for j in 1:size(maze.grid, 2)
            if !(maze.grid[i, j] isa WallField)
                push!(states, (i, j))
            end
        end
    end
    return states
end

# Check if a position is valid (within bounds and not a wall)
function is_valid_position(maze::MazeMDP, pos::Tuple{Int,Int})
    row, col = pos
    return (1 ≤ row ≤ size(maze.grid, 1) && 
            1 ≤ col ≤ size(maze.grid, 2) && 
            !(maze.grid[row, col] isa WallField))
end

# Transition function: returns next state given current state and action
function transition_function(maze::MazeMDP, state::Tuple{Int,Int}, action::Symbol)
    row, col = state
    
    # Calculate next position based on action
    next_pos = if action == :up
        (row - 1, col)
    elseif action == :down
        (row + 1, col)
    elseif action == :left
        (row, col - 1)
    elseif action == :right
        (row, col + 1)
    else
        error("Invalid action: $action")
    end
    
    # If next position is valid, move there; otherwise stay in place
    return is_valid_position(maze, next_pos) ? next_pos : state
end

# Reward function: returns immediate reward for taking action from state
function reward_function(maze::MazeMDP, state::Tuple{Int,Int}, action::Symbol)
    next_state = transition_function(maze, state, action)
    row, col = next_state
    field = maze.grid[row, col]
    
    return get_reward(field)
end

to_std_tuple(maze::MazeMDP) = (
    get_states(maze), 
    MAZE_ACTIONS, 
    (s, a) -> transition_function(maze, s, a), 
    (s, a) -> reward_function(maze, s, a), 
    maze.γ
)

# ====================================================================
# EXAMPLE USAGE
# ====================================================================

# Create a simple 4x4 maze
function create_simple_maze()
    grid = Matrix{MazeField}(undef, 4, 4)
    
    # Fill with normal fields
    for i in 1:4, j in 1:4
        grid[i, j] = NormalField()
    end
    
    # Add walls
    grid[2, 2] = WallField()
    grid[3, 2] = WallField()
    
    # Add goal
    grid[4, 4] = GoalField()
    
    return MazeMDP(grid, 0.9)
end

# Visualize the maze
function print_maze(maze::MazeMDP)
    println("Maze Layout:")
    for i in 1:size(maze.grid, 1)
        for j in 1:size(maze.grid, 2)
            field = maze.grid[i, j]
            symbol = if field isa NormalField
                "."
            elseif field isa WallField
                "█"
            elseif field isa GoalField
                "G"
            else
                "?"
            end
            print(symbol * " ")
        end
        println()
    end
end

# Visualize policy as arrows
function print_policy(maze::MazeMDP, policy::Dict)
    println("\nOptimal Policy:")
    for i in 1:size(maze.grid, 1)
        for j in 1:size(maze.grid, 2)
            if maze.grid[i, j] isa WallField
                print("█ ")
            elseif maze.grid[i, j] isa GoalField
                print("G ")
            else
                action = get(policy, (i, j), :none)
                arrow = if action == :up
                    "↑"
                elseif action == :down
                    "↓"
                elseif action == :left
                    "←"
                elseif action == :right
                    "→"
                else
                    "?"
                end
                print(arrow * " ")
            end
        end
        println()
    end
end

# Example function to solve the maze
function solve_maze_example()
    println("=== Maze MDP Dynamic Programming Example ===")
    
    # Create the maze
    maze = create_simple_maze()
    print_maze(maze)
    
    println("\nSolving using Value Iteration...")
    
    # Solve using value iteration
    optimal_values = value_iteration(maze; tol=1e-6)
    optimal_policy = extract_policy(maze, optimal_values)
    
    # Display results
    println("\nOptimal Values:")
    for i in 1:size(maze.grid, 1)
        for j in 1:size(maze.grid, 2)
            if maze.grid[i, j] isa WallField
                print("    █  ")
            else
                val = get(optimal_values, (i, j), 0.0)
                print(@sprintf("%6.2f ", val))
            end
        end
        println()
    end
    
    print_policy(maze, optimal_policy)
    
    println("\n=== Comparison with Policy Iteration ===")
    policy_iter_result = policy_iteration(maze; tol=1e-6)
    
    println("\nPolicy Iteration Result:")
    print_policy(maze, policy_iter_result)
    
    return maze, optimal_values, optimal_policy
end

# ====================================================================
# RUN EXAMPLES
# ====================================================================

# solve_maze_example()

# ====================================================================
# INTERACTIVE WEB GUI WITH GENIE
# ====================================================================

using Genie, Genie.Router, Genie.Renderer.Html, Genie.Renderer.Json

# Mutable wrapper for the maze to allow modifications
mutable struct InteractiveMaze
    grid::Matrix{MazeField}
    γ::Float64
    height::Int
    width::Int
    current_values::Dict{Tuple{Int,Int}, Float64}
    current_policy::Dict{Tuple{Int,Int}, Symbol}
    solved::Bool
end

function InteractiveMaze(height::Int, width::Int; γ=0.9)
    grid = Matrix{MazeField}(undef, height, width)
    # Initialize with normal fields
    for i in 1:height, j in 1:width
        grid[i, j] = NormalField()
    end
    
    return InteractiveMaze(grid, γ, height, width, 
                          Dict{Tuple{Int,Int}, Float64}(), 
                          Dict{Tuple{Int,Int}, Symbol}(), 
                          false)
end

# Cycle through field types
function cycle_field_type(field::MazeField)
    if field isa NormalField
        return WallField()
    elseif field isa WallField
        return GoalField() 
    elseif field isa GoalField
        return NormalField(-5.0)  # Pit (negative normal field)
    else
        return NormalField()
    end
end

# Convert interactive maze to MazeMDP for solving
function to_maze_mdp(interactive_maze::InteractiveMaze)
    return MazeMDP(interactive_maze.grid, interactive_maze.γ)
end

# Solve the interactive maze
function solve_interactive_maze!(interactive_maze::InteractiveMaze)
    maze_mdp = to_maze_mdp(interactive_maze)
    
    # Solve using value iteration
    values = value_iteration(maze_mdp; tol=1e-6)
    policy = extract_policy(maze_mdp, values)
    
    # Store results
    interactive_maze.current_values = values
    interactive_maze.current_policy = policy
    interactive_maze.solved = true
    
    return values, policy
end

# Global maze state
const GLOBAL_MAZE = Ref{Union{InteractiveMaze, Nothing}}(nothing)

# Initialize maze
function init_maze(height=6, width=6)
    maze = InteractiveMaze(height, width)
    # Add some initial interesting features
    maze.grid[2, 2] = WallField()
    maze.grid[3, 2] = WallField() 
    maze.grid[height, width] = GoalField()
    maze.grid[height-1, width-1] = NormalField(-5.0)  # Pit
    GLOBAL_MAZE[] = maze
    return maze
end

# Get current maze state as JSON
function maze_to_json(maze::InteractiveMaze)
    grid_data = []
    for i in 1:maze.height
        row_data = []
        for j in 1:maze.width
            field = maze.grid[i, j]
            field_type = if field isa NormalField
                field.reward < -2.0 ? "pit" : "normal"
            elseif field isa WallField
                "wall"
            elseif field isa GoalField
                "goal"
            else
                "normal"
            end
            
            cell_data = Dict(
                "type" => field_type,
                "reward" => field isa NormalField ? field.reward : 0.0,
                "value" => haskey(maze.current_values, (i, j)) ? maze.current_values[(i, j)] : 0.0,
                "policy" => haskey(maze.current_policy, (i, j)) ? string(maze.current_policy[(i, j)]) : "",
                "solved" => maze.solved
            )
            push!(row_data, cell_data)
        end
        push!(grid_data, row_data)
    end
    
    return Dict(
        "grid" => grid_data,
        "height" => maze.height,
        "width" => maze.width,
        "solved" => maze.solved
    )
end

# HTML template for the maze interface
function maze_html()
    return """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Interactive Maze MDP</title>
    <style>
        body {
            font-family: Arial, sans-serif;
            margin: 20px;
            background-color: #f5f5f5;
        }
        
        .container {
            max-width: 1200px;
            margin: 0 auto;
            background-color: white;
            padding: 20px;
            border-radius: 10px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }
        
        h1 {
            text-align: center;
            color: #333;
            margin-bottom: 30px;
        }
        
        .controls {
            text-align: center;
            margin-bottom: 20px;
        }
        
        button {
            background-color: #4CAF50;
            border: none;
            color: white;
            padding: 10px 20px;
            text-align: center;
            text-decoration: none;
            display: inline-block;
            font-size: 16px;
            margin: 4px 8px;
            cursor: pointer;
            border-radius: 5px;
            transition: background-color 0.3s;
        }
        
        button:hover {
            background-color: #45a049;
        }
        
        .reset-btn {
            background-color: #f44336;
        }
        
        .reset-btn:hover {
            background-color: #da190b;
        }
        
        .maze-container {
            display: flex;
            justify-content: center;
            margin: 20px 0;
        }
        
        .maze-grid {
            display: grid;
            gap: 2px;
            background-color: #333;
            padding: 10px;
            border-radius: 5px;
        }
        
        .maze-cell {
            width: 60px;
            height: 60px;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            cursor: pointer;
            border: 1px solid #666;
            border-radius: 3px;
            font-weight: bold;
            font-size: 12px;
            position: relative;
            transition: all 0.3s ease;
        }
        
        .maze-cell:hover {
            transform: scale(1.1);
            z-index: 10;
            box-shadow: 0 4px 8px rgba(0,0,0,0.3);
        }
        
        .cell-normal { background-color: #e0e0e0; color: #333; }
        .cell-wall { background-color: #333; color: white; }
        .cell-goal { background-color: #FFD700; color: #333; }
        .cell-pit { background-color: #FF6B6B; color: white; }
        
        .cell-value {
            font-size: 10px;
            margin-top: 2px;
        }
        
        .cell-policy {
            font-size: 16px;
            color: #0066CC;
            font-weight: bold;
        }
        
        .legend {
            display: flex;
            justify-content: center;
            gap: 20px;
            margin: 20px 0;
            flex-wrap: wrap;
        }
        
        .legend-item {
            display: flex;
            align-items: center;
            gap: 8px;
        }
        
        .legend-color {
            width: 20px;
            height: 20px;
            border: 1px solid #333;
            border-radius: 3px;
        }
        
        .instructions {
            background-color: #f9f9f9;
            padding: 15px;
            border-radius: 5px;
            margin: 20px 0;
            border-left: 4px solid #4CAF50;
        }
        
        .status {
            text-align: center;
            margin: 10px 0;
            padding: 10px;
            border-radius: 5px;
            font-weight: bold;
        }
        
        .status.solved {
            background-color: #d4edda;
            color: #155724;
            border: 1px solid #c3e6cb;
        }
        
        .status.unsolved {
            background-color: #f8d7da;
            color: #721c24;
            border: 1px solid #f5c6cb;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>Interactive Maze MDP</h1>
        
        <div class="instructions">
            <h3>Instructions:</h3>
            <ul>
                <li>Click on any cell to cycle through field types: Normal → Wall → Goal → Pit → Normal</li>
                <li>Click "Solve Maze" to run value iteration and see the optimal policy</li>
                <li>Blue arrows show the optimal actions</li>
                <li>Cell values show the computed state values</li>
                <li>Click "Reset Maze" to clear everything</li>
            </ul>
        </div>
        
        <div class="controls">
            <button onclick="solveMaze()">Solve Maze</button>
            <button class="reset-btn" onclick="resetMaze()">Reset Maze</button>
        </div>
        
        <div class="status" id="status">Click "Solve Maze" to compute the optimal policy</div>
        
        <div class="maze-container">
            <div class="maze-grid" id="maze-grid">
                <!-- Maze cells will be generated here -->
            </div>
        </div>
        
        <div class="legend">
            <div class="legend-item">
                <div class="legend-color cell-normal"></div>
                <span>Normal Field (-1 reward)</span>
            </div>
            <div class="legend-item">
                <div class="legend-color cell-wall"></div>
                <span>Wall (impassable)</span>
            </div>
            <div class="legend-item">
                <div class="legend-color cell-goal"></div>
                <span>Goal (0 reward)</span>
            </div>
            <div class="legend-item">
                <div class="legend-color cell-pit"></div>
                <span>Pit (-5 reward)</span>
            </div>
        </div>
    </div>

    <script>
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
            grid.style.gridTemplateColumns = `repeat(\${mazeData.width}, 1fr)`;
            grid.innerHTML = '';
            
            for (let i = 0; i < mazeData.height; i++) {
                for (let j = 0; j < mazeData.width; j++) {
                    const cell = mazeData.grid[i][j];
                    const cellElement = document.createElement('div');
                    cellElement.className = `maze-cell cell-\${cell.type}`;
                    cellElement.onclick = () => clickCell(i, j);
                    
                    // Cell symbol
                    const symbol = getSymbol(cell.type);
                    cellElement.innerHTML = `<div>\${symbol}</div>`;
                    
                    // Add value and policy if solved
                    if (mazeData.solved && cell.value !== 0) {
                        cellElement.innerHTML += `<div class="cell-value">\${cell.value.toFixed(1)}</div>`;
                        if (cell.policy && cell.type !== 'wall') {
                            cellElement.innerHTML += `<div class="cell-policy">\${policyArrows[cell.policy] || ''}</div>`;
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
                const response = await fetch(`/maze/click/\${row}/\${col}`, {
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
    </script>
</body>
</html>
    """
end

# Define routes
route("/") do
    maze_html()
end

route("/maze/state") do
    if GLOBAL_MAZE[] === nothing
        init_maze()
    end
    json(maze_to_json(GLOBAL_MAZE[]))
end

route("/maze/click/:row/:col", method = POST) do
    if GLOBAL_MAZE[] === nothing
        init_maze()
    end
    
    maze = GLOBAL_MAZE[]
    row = parse(Int, params()[:row]) + 1  # Convert from 0-based to 1-based
    col = parse(Int, params()[:col]) + 1
    
    # Check bounds
    if 1 <= row <= maze.height && 1 <= col <= maze.width
        # Cycle the field type
        old_field = maze.grid[row, col]
        new_field = cycle_field_type(old_field)
        maze.grid[row, col] = new_field
        
        # Clear solution when maze changes
        maze.solved = false
        maze.current_values = Dict{Tuple{Int,Int}, Float64}()
        maze.current_policy = Dict{Tuple{Int,Int}, Symbol}()
    end
    
    json(maze_to_json(maze))
end

route("/maze/solve", method = POST) do
    if GLOBAL_MAZE[] === nothing
        init_maze()
    end
    
    maze = GLOBAL_MAZE[]
    solve_interactive_maze!(maze)
    
    json(maze_to_json(maze))
end

route("/maze/reset", method = POST) do
    if GLOBAL_MAZE[] === nothing
        init_maze()
    end
    
    maze = GLOBAL_MAZE[]
    for i in 1:maze.height, j in 1:maze.width
        maze.grid[i, j] = NormalField()
    end
    maze.solved = false
    maze.current_values = Dict{Tuple{Int,Int}, Float64}()
    maze.current_policy = Dict{Tuple{Int,Int}, Symbol}()
    
    json(maze_to_json(maze))
end

# Function to start the web server
function start_maze_server(port=8080)
    println("🚀 Starting Interactive Maze MDP Server...")
    println("📍 Open your browser and go to: http://localhost:$port")
    println("🎮 Instructions:")
    println("   - Click on cells to change field types")
    println("   - Use 'Solve Maze' button to run value iteration")
    println("   - See optimal policy displayed with arrows")
    println("   - Use 'Reset Maze' to start over")
    println("\n⏹️  Press Ctrl+C to stop the server")
    
    # Initialize maze
    init_maze()
    
    # Start server with correct Genie configuration
    Genie.config.server_port = port
    Genie.config.run_as_server = true
    
    up()
end

# ====================================================================
# USAGE EXAMPLE
# ====================================================================

println("""
\\n=== Interactive Maze MDP Web GUI ===
To start the web-based GUI, run:

start_maze_server(8080)

Then open your browser to: http://localhost:8080

Features:
✅ Click cells to cycle through field types
✅ Real-time maze editing
✅ Value iteration solver
✅ Optimal policy visualization
✅ Responsive web interface
✅ Works in any modern browser
""")
