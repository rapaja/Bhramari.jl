# ====================================================================
# CONSOLE APPLICATION FOR MAZE MDP
# ====================================================================
# This console application demonstrates solving a maze using value
# iteration and displays the results in the terminal.
# ====================================================================

using Printf

import Bhramari
using Bhramari.MarkovDecisionProcesses

# Load shared maze definitions
include("simple_maze.jl")

# ====================================================================
# UTILITY FUNCTIONS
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

    return MazeMDP(grid, 1.0)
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
function print_policy(maze::MazeMDP, policy::Policy)
    println("\nOptimal Policy:")
    for i in 1:size(maze.grid, 1)
        for j in 1:size(maze.grid, 2)
            if maze.grid[i, j] isa WallField
                print("█ ")
            elseif maze.grid[i, j] isa GoalField
                print("G ")
            else
                action = policy((i, j))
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

# ====================================================================
# MAIN FUNCTION -- MAZE SOLVING EXAMPLE
# ====================================================================

# Example function to solve the maze
function solve_maze_example()
    println("=== Maze MDP Dynamic Programming Example ===")

    # Create the maze
    maze = create_simple_maze()
    print_maze(maze)

    println("\nSolving using Value Iteration...")

    # Solve using value iteration
    alg = ValueIterationAlgorithm(maze)
    num_iterations = 0
    deltas = Float64[]
    for progress in alg
        num_iterations = progress.iteration
        push!(deltas, progress.delta)
    end
    optimal_values = alg.v
    optimal_policy = greedy_policy(optimal_values, maze)

    println("\nConvergence:")
    println("  - Iterations: $num_iterations")
    println("  - Final delta: $(deltas[end])")

    # Display results
    println("\nOptimal Values:")
    for row in 1:size(maze.grid, 1)
        for col in 1:size(maze.grid, 2)
            if maze.grid[row, col] isa WallField
                print("    █  ")
            elseif maze.grid[row, col] isa GoalField
                print("   G  ")
            else
                val = optimal_values[(row, col)]
                print(@sprintf("%6.2f ", val))
            end
        end
        println()
    end

    print_policy(maze, optimal_policy)

    return maze, optimal_values, optimal_policy
end


solve_maze_example()
