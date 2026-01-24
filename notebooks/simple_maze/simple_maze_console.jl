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
# CONSOLE-SPECIFIC FUNCTIONS
# ====================================================================

# Example function to solve the maze
function solve_maze_example()
    println("=== Maze MDP Dynamic Programming Example ===")

    # Create the maze
    maze = create_simple_maze()
    print_maze(maze)

    println("\nSolving using Value Iteration...")

    # Solve using value iteration
    optimal_values, _, _ = v_by_value_iteration(maze)
    optimal_policy = greedy_policy(optimal_values, maze)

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
