# Interactive Maze MDP Web GUI

A web-based interactive visualization for solving Markov Decision Process (MDP) problems using value iteration on a customizable maze grid.

## Architecture

This application follows a clean separation of concerns:

### Backend (Julia)
- **`mdp_example.jl`**: Contains all server-side logic
  - Domain models (InteractiveMaze)
  - Business logic (MDP solving, field cycling)
  - State management (global maze state)
  - Data serialization (JSON API)
  - Web API routes
  - Server configuration

### Frontend (Static files in `/public`)
- **`index.html`**: HTML structure and semantic markup
- **`style.css`**: All styling and visual presentation
- **`app.js`**: Client-side JavaScript logic and API interactions

## File Structure

```
interactive/
├── mdp_example.jl          # Julia backend server
├── public/                 # Static assets
│   ├── index.html         # HTML structure
│   ├── style.css          # CSS styling
│   └── app.js             # JavaScript logic
└── README.md              # This file
```

## Features

- **Interactive Grid Editor**: Click cells to cycle through field types
  - Normal Field (gray): -1 reward per step
  - Wall (black): Impassable obstacle
  - Goal (gold): Terminal state with 0 reward
  - Pit (red): -5 reward penalty

- **Value Iteration Solver**: Computes optimal state values and policy
- **Policy Visualization**: Displays optimal actions as arrows
- **Real-time Updates**: Dynamic maze editing with instant feedback
- **Responsive Design**: Works on desktop and mobile browsers

## Usage

1. Start the server from Julia:
```julia
include("mdp_example.jl")
start_maze_server(8080)
```

2. Open your browser to: http://localhost:8080

3. Interact with the maze:
   - Click cells to change their type
   - Click "Solve Maze" to compute optimal policy
   - Click "Reset Maze" to clear the grid

## API Endpoints

### GET `/`
Serves the main HTML page

### GET `/assets/style.css`
Serves the CSS stylesheet

### GET `/assets/app.js`
Serves the JavaScript application

### GET `/maze/state`
Returns current maze state as JSON

### POST `/maze/click/:row/:col`
Cycles the field type at the specified position

### POST `/maze/solve`
Runs value iteration and returns solved maze

### POST `/maze/reset`
Resets all cells to normal fields

## Benefits of This Architecture

1. **Separation of Concerns**: Logic, presentation, and behavior are cleanly separated
2. **Maintainability**: Each file has a single responsibility
3. **Reusability**: Frontend can be easily adapted to other backends
4. **Testing**: Components can be tested independently
5. **Scalability**: Easy to extend with new features
6. **Caching**: Static assets can be cached by browsers
7. **Collaboration**: Frontend and backend developers can work independently

## Dependencies

- Julia packages:
  - Genie.jl (web framework)
  - Bhramari.jl (MDP implementation)

- Browser:
  - Modern browser with ES6+ support
  - JavaScript enabled
