# ====================================================================
# CONSOLE APPLICATION FOR MAZE MDP
# ====================================================================
# This console application demonstrates solving a maze using value
# iteration, policy iteration, and generalized policy iteration.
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
    maze_size = (6, 16)
    grid = Matrix{MazeField}(undef, maze_size...)

    # Pre-fill the entire maze with normal fields
    for i in 1:maze_size[1], j in 1:maze_size[2]
        grid[i, j] = NormalField()
    end

    # Place difficulties in the maze
    for i in 2:maze_size[1]-2, j in 3:maze_size[2]-1
        grid[i, j] = NormalField(-5.0)  # Difficult fields with -5 reward
    end

    # Add walls
    for j in [2, 3, 4, 5, 6, 8, 9, 10, 12, 13, 14, 15, 16]
        grid[maze_size[1]-1, j] = WallField()
    end

    # Add goal
    grid[maze_size[1], maze_size[2]] = GoalField()

    return MazeMDP(grid, 1.0)
end

# Visualize the maze
function print_maze(maze::MazeMDP)
    println("Maze Layout:")
    for i in 1:size(maze.grid, 1)
        for j in 1:size(maze.grid, 2)
            field = maze.grid[i, j]
            symbol = if (field isa NormalField && field.reward == -1.0)
                "."
            elseif (field isa NormalField && field.reward == -5.0)
                "*"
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
function print_policy(maze::MazeMDP, policy::Policy; title="Policy")
    println("\n$title:")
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

function solve_with_value_iteration(maze::MazeMDP)
    alg = ValueIterationAlgorithm(maze)
    num_iterations = 0
    deltas = Float64[]
    for progress in alg
        num_iterations = progress.iteration
        push!(deltas, progress.delta)
    end

    return (
        name="Value Iteration",
        iterations=num_iterations,
        delta=isempty(deltas) ? NaN : deltas[end],
        values=alg.v,
        policy=greedy_policy(alg.v, maze),
        deltas=deltas,
    )
end

function solve_with_policy_iteration(maze::MazeMDP)
    policy0 = initialize_policy(maze)
    v0 = initialize_v_function(maze)
    policy, values, iterations = policy_iteration!(maze, v0, policy0)

    return (
        name="Policy Iteration",
        iterations=iterations,
        delta=NaN,
        values=values,
        policy=policy,
        deltas=Float64[],
    )
end

function solve_with_gpi(maze::MazeMDP)
    policy0 = initialize_policy(maze)
    v0 = initialize_v_function(maze)
    policy, values, iterations = generalized_policy_iteration!(maze, v0, policy0)

    return (
        name="Generalized Policy Iteration",
        iterations=iterations,
        delta=NaN,
        values=values,
        policy=policy,
        deltas=Float64[],
    )
end

function solve_with_policy_evaluation_down(maze::MazeMDP)
    maze_eval = MazeMDP(copy(maze.grid), 0.5)
    policy_down = DictPolicy(Dict(s => :down for s in get_states(maze_eval)))
    alg = PolicyEvaluationAlgorithm(maze_eval, policy_down)
    deltas = Float64[]
    iterations = 0
    for progress in alg
        iterations = progress.iteration
        push!(deltas, progress.delta)
        if progress.converged
            break
        end
    end
    values = alg.v

    return (
        name="Policy Evaluation (always down, gamma=0.5)",
        iterations=iterations,
        delta=isempty(deltas) ? NaN : deltas[end],
        values=values,
        policy=policy_down,
        deltas=deltas,
    )
end

# Example function to solve the maze
function solve_maze_example()
    println("=== Maze MDP Dynamic Programming Example ===")

    # Create the maze
    maze = create_simple_maze()
    print_maze(maze)

    results = [
        solve_with_value_iteration(maze),
        solve_with_policy_iteration(maze),
        solve_with_gpi(maze),
        solve_with_policy_evaluation_down(maze),
    ]

    println("\nSolver comparison:")
    for result in results
        println("  - $(result.name): iterations=$(result.iterations) final_delta=$(result.delta)")
    end

    println("\nState values from Value Iteration:")
    values = results[1].values
    for row in 1:size(maze.grid, 1)
        for col in 1:size(maze.grid, 2)
            if maze.grid[row, col] isa WallField
                print("    █  ")
            elseif maze.grid[row, col] isa GoalField
                print("   G  ")
            else
                val = values[(row, col)]
                print(@sprintf("%6.2f ", val))
            end
        end
        println()
    end

    println("\nState values from Policy Evaluation (always down, gamma=0.5):")
    values = results[4].values
    for row in 1:size(maze.grid, 1)
        for col in 1:size(maze.grid, 2)
            if maze.grid[row, col] isa WallField
                print("    █  ")
            elseif maze.grid[row, col] isa GoalField
                print("   G  ")
            else
                val = values[(row, col)]
                print(@sprintf("%6.2f ", val))
            end
        end
        println()
    end

    println("\nPolicy Evaluation delta history (always down, gamma=0.5):")
    println(results[4].deltas)

    print_policy(maze, results[1].policy, title="Value Iteration Policy")
    print_policy(maze, results[2].policy, title="Policy Iteration Policy")
    print_policy(maze, results[3].policy, title="Generalized Policy Iteration Policy")
    print_policy(maze, results[4].policy, title="Policy Evaluation Policy (always down, gamma=0.5)")

    return maze, results
end

maze, results = solve_maze_example();
