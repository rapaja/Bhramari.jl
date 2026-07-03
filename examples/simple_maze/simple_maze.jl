# ====================================================================
# SIMPLE MAZE - SHARED DEFINITIONS
# ====================================================================
# This file contains the maze field definitions and MDP implementation
# that can be reused by both console and interactive applications.
# ====================================================================

using Printf

import Bhramari
using Bhramari.MarkovDecisionProcesses

# ====================================================================
# MAZE FIELD TYPES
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

# ====================================================================
# MAZE MDP STRUCTURE
# ====================================================================

# Maze MDP structure
struct MazeMDP <: DeterministicMarkovDecisionProcess{Tuple{Int,Int},Symbol}
    grid::Matrix{MazeField}
    γ::Float64  # discount factor
end

# Constructor with default parameters
function MazeMDP(grid::Matrix{MazeField}; γ=0.9)
    return MazeMDP(grid, γ)
end

# ====================================================================
# MDP INTERFACE IMPLEMENTATION
# ====================================================================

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

# Reward function: returns immediate reward for entering the next field
Bhramari.MarkovDecisionProcesses.get_reward_function(maze::MazeMDP) =
    (state::Tuple{Int,Int}, action::Symbol) -> begin
        next_pos = get_transition_function(maze)(state, action)
        next_row, next_col = next_pos
        next_field = maze.grid[next_row, next_col]
        return get_reward(next_field)
    end
