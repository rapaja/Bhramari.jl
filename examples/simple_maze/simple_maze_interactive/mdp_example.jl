# ====================================================================
# INTERACTIVE WEB GUI WITH GENIE - Backend Logic
# ====================================================================
# This interactive web application provides a GUI for creating and
# solving mazes using value iteration with real-time visualization.
# ====================================================================

using Genie, Genie.Router, Genie.Renderer.Json

import Bhramari
using Bhramari.MarkovDecisionProcesses

# Load shared maze definitions
include("../simple_maze.jl")

# ====================================================================
# DOMAIN MODEL
# ====================================================================

# Mutable wrapper for the maze to allow modifications
mutable struct InteractiveMaze
    grid::Matrix{MazeField}
    γ::Float64
    height::Int
    width::Int
    current_values::Dict{Tuple{Int,Int},Float64}
    current_policy::Dict{Tuple{Int,Int},Symbol}
    solved::Bool
end

function InteractiveMaze(height::Int, width::Int; γ=0.9)
    grid = Matrix{MazeField}(undef, height, width)
    # Initialize with normal fields
    for i in 1:height, j in 1:width
        grid[i, j] = NormalField()
    end

    return InteractiveMaze(grid, γ, height, width,
        Dict{Tuple{Int,Int},Float64}(),
        Dict{Tuple{Int,Int},Symbol}(),
        false)
end

# ====================================================================
# BUSINESS LOGIC
# ====================================================================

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
    alg = ValueIterationAlgorithm(maze_mdp; tol=1e-6)
    num_iterations = 0
    for progress in alg
        num_iterations = progress.iteration
    end
    values = alg.v
    policy = greedy_policy(values, maze_mdp)

    println("Value iteration converged in $num_iterations iterations")

    # Store results - convert to Dict
    for s in get_states(maze_mdp)
        interactive_maze.current_values[s] = values[s]
        interactive_maze.current_policy[s] = policy[s]
    end
    interactive_maze.solved = true

    return values, policy
end

# ====================================================================
# STATE MANAGEMENT
# ====================================================================

# Global maze state
const GLOBAL_MAZE = Ref{Union{InteractiveMaze,Nothing}}(nothing)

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

# ====================================================================
# DATA SERIALIZATION
# ====================================================================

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

# ====================================================================
# WEB API ROUTES
# ====================================================================

# Serve static files from public directory
Genie.config.server_document_root = "public"

# Main page - serve index.html
route("/") do
    serve_static_file("index.html")
end

# Serve CSS
route("/assets/style.css") do
    serve_static_file("style.css")
end

# Serve JavaScript
route("/assets/app.js") do
    serve_static_file("app.js")
end

# API: Get current maze state
route("/maze/state") do
    if GLOBAL_MAZE[] === nothing
        init_maze()
    end
    json(maze_to_json(GLOBAL_MAZE[]))
end

# API: Handle cell click (cycle field type)
route("/maze/click/:row/:col", method=POST) do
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
        maze.current_values = Dict{Tuple{Int,Int},Float64}()
        maze.current_policy = Dict{Tuple{Int,Int},Symbol}()
    end

    json(maze_to_json(maze))
end

# API: Solve the maze
route("/maze/solve", method=POST) do
    if GLOBAL_MAZE[] === nothing
        init_maze()
    end

    maze = GLOBAL_MAZE[]
    solve_interactive_maze!(maze)

    json(maze_to_json(maze))
end

# API: Reset the maze
route("/maze/reset", method=POST) do
    if GLOBAL_MAZE[] === nothing
        init_maze()
    end

    maze = GLOBAL_MAZE[]
    for i in 1:maze.height, j in 1:maze.width
        maze.grid[i, j] = NormalField()
    end
    maze.solved = false
    maze.current_values = Dict{Tuple{Int,Int},Float64}()
    maze.current_policy = Dict{Tuple{Int,Int},Symbol}()

    json(maze_to_json(maze))
end

# ====================================================================
# SERVER STARTUP
# ====================================================================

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
# USAGE INFORMATION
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

Architecture:
📁 public/
   ├── index.html  - HTML structure
   ├── style.css   - CSS styling
   └── app.js      - JavaScript logic
📄 mdp_example.jl - Julia backend (this file)
""")
