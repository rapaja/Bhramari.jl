# Simple Maze - Shared Architecture

This directory contains a modular implementation of a maze MDP solver with both console and interactive web applications sharing common maze definitions.

## Architecture

### Core Module

- **`simple_maze.jl`**: Shared maze definitions and MDP implementation
  - Maze field types (NormalField, WallField, GoalField)
  - MazeMDP structure and MDP interface implementation
  - Utility functions (create_simple_maze, print_maze, print_policy)

### Applications

#### Console Application

- **`simple_maze_console.jl`**: Terminal-based maze solver
  - Loads shared maze definitions
  - Demonstrates value iteration
  - Displays results in terminal with ASCII graphics

#### Interactive Web Application

- **`simple_maze_interactive/`**: Web-based GUI
  - **`mdp_example.jl`**: Julia backend (loads shared maze definitions)
  - **`public/`**: Frontend assets
    - `index.html`: HTML structure
    - `style.css`: Styling
    - `app.js`: JavaScript logic
  - **`run_server.jl`**: Server launcher

## File Structure

```
simple_maze/
├── simple_maze.jl              # Shared maze definitions (core)
├── simple_maze_console.jl      # Console application
└── simple_maze_interactive/    # Web application
    ├── mdp_example.jl         # Backend (uses shared definitions)
    ├── run_server.jl          # Server launcher
    ├── public/
    │   ├── index.html        # HTML structure
    │   ├── style.css         # CSS styling
    │   └── app.js            # JavaScript logic
    └── README.md              # Documentation
```

## Usage

### Running Console Application

```bash
julia --project=. notebooks/simple_maze/simple_maze_console.jl
```

Output:

- Maze layout visualization
- Optimal state values
- Optimal policy as directional arrows

### Running Interactive Web Application

```bash
cd notebooks/simple_maze/simple_maze_interactive
julia --project=. run_server.jl
```

Then open <http://localhost:8080> in your browser.

Features:

- Click cells to cycle through field types
- Solve button runs value iteration
- Visual policy display with arrows
- Real-time maze editing

## Benefits of Shared Architecture

1. **DRY Principle**: Maze definitions maintained in one place
2. **Consistency**: Both applications use identical maze logic
3. **Maintainability**: Bug fixes propagate to both applications
4. **Testability**: Core logic can be tested independently
5. **Extensibility**: Easy to add new field types or applications
6. **Clear Dependencies**: Explicit include statements show relationships

## Maze Definition Components

### Field Types

- **NormalField**: Standard cell with configurable reward (default: -1)
- **WallField**: Impassable obstacle
- **GoalField**: Terminal state (reward: 0)

### MazeMDP Structure

- Grid-based representation
- Discount factor (γ)
- State space: (row, col) tuples
- Actions: :up, :down, :left, :right
- Deterministic transitions

### Utility Functions

- `create_simple_maze()`: Creates a 4×4 example maze
- `print_maze()`: ASCII visualization
- `print_policy()`: Policy visualization with arrows
- `is_valid_position()`: Position validation

## Extending the System

### Adding a New Application

1. Create new file (e.g., `simple_maze_<app_name>.jl`)
2. Include shared definitions:

   ```julia
   include("simple_maze.jl")
   ```

3. Implement application-specific logic
4. Reuse maze types and utilities

### Adding New Field Types

In `simple_maze.jl`:

```julia
struct CustomField <: MazeField
    # custom properties
end

get_reward(::CustomField) = # custom reward
```

### Creating Custom Mazes

```julia
include("simple_maze.jl")

grid = Matrix{MazeField}(undef, height, width)
# Configure grid...
maze = MazeMDP(grid, γ=0.9)
```

## Dependencies

- Julia packages:
  - Bhramari.jl (MDP solver)
  - Genie.jl (web framework, for interactive app only)
  - Printf (console output)
