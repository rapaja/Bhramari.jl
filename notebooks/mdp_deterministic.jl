# Deterministic Markov Decision Process (DMDP) implementation in Julia

using Printf

import Bhramari
using Bhramari.MarkovDecisionProcesses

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
# The reward is given upon entering the field.
get_reward(field::NormalField) = field.reward
get_reward(::WallField) = -Inf  # Should never happen due to transition function
get_reward(::GoalField) = 0.0


# Maze MDP structure
struct MazeMDP <: DeterministicMarkovDecisionProcess{Tuple{Int,Int},Symbol}
    grid::Matrix{MazeField}
    γ::Float64  # discount factor
end

# Constructor with default parameters
function MazeMDP(grid::Matrix{MazeField}; γ=0.9)
    return MazeMDP(grid, γ)
end

# Each maze state is a (row, col) tuple.
# Only normal fields are valid states.
function Bhramari.MarkovDecisionProcesses.get_states(maze::MazeMDP)
    states = Tuple{Int,Int}[]
    for row in 1:size(maze.grid, 1)
        for col in 1:size(maze.grid, 2)
            if maze.grid[row, col] isa NormalField
                push!(states, (row, col))
            end
        end
    end
    return states
end

Bhramari.MarkovDecisionProcesses.get_actions(::MazeMDP) = [:up, :down, :left, :right]
Bhramari.MarkovDecisionProcesses.get_discount_factor(maze::MazeMDP) = maze.γ
Bhramari.MarkovDecisionProcesses.is_terminal_state(maze::MazeMDP, state::Tuple{Int,Int}) =
    maze.grid[state[1], state[2]] isa GoalField

# Check if a position is valid (within bounds and not a wall)
function is_valid_position(maze::MazeMDP, pos::Tuple{Int,Int})
    row, col = pos
    return (1 ≤ row ≤ size(maze.grid, 1) &&
            1 ≤ col ≤ size(maze.grid, 2) &&
            !(maze.grid[row, col] isa WallField))
end

# Transition function: returns next state given current state and action
Bhramari.MarkovDecisionProcesses.get_transition_function(maze::MazeMDP) =
    (state::Tuple{Int,Int}, action::Symbol) -> begin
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
Bhramari.MarkovDecisionProcesses.get_reward_function(maze::MazeMDP) =
    (state::Tuple{Int,Int}, action::Symbol) -> begin
        row, col = state
        field = maze.grid[row, col]
        return get_reward(field)
    end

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

    # println("\n=== Comparison with Policy Iteration ===")
    # policy_iter_result = policy_iteration(maze; tol=1e-6)

    # println("\nPolicy Iteration Result:")
    # print_policy(maze, policy_iter_result)

    # return maze, optimal_values, optimal_policy
end

# ====================================================================
# RUN EXAMPLES
# ====================================================================

solve_maze_example()
