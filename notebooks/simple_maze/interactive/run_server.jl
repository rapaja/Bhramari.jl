println("Loading Bhramari MDP implementation...")
include("../simple_maze_console.jl")

println("Loading web GUI...")
include("mdp_example.jl")

println("\nTesting basic functionality...")
try
    # Test creating a maze
    maze = InteractiveMaze(4, 4)
    println("✓ InteractiveMaze creation works")

    # Test maze to JSON conversion
    json_data = maze_to_json(maze)
    println("✓ JSON conversion works")

    # Test MDP solving
    solve_interactive_maze!(maze)
    println("✓ MDP solving works")

    println("\nStarting web server...")
    start_maze_server(8080)

catch e
    println("Error: ", e)
    println("Stacktrace:")
    for (exc, bt) in Base.catch_stack()
        showerror(stdout, exc, bt)
        println()
    end
end