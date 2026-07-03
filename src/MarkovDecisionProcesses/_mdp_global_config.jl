export CONFIG, set_config!, reset_config!, get_config


"""
    Config

Configuration parameters for MDP algorithms.

# Fields
- `tol::Float64`: Convergence tolerance for iterative algorithms (default: 1e-6)
- `max_iter::Int`: Maximum iterations for value iteration algorithms (default: 1000)
- `max_iter_policy::Int`: Maximum iterations for policy iteration algorithms (default: 100)

# Examples
```julia
# Get current configuration
config = Bhramari.get_config()

# Change defaults globally
Bhramari.set_config!(tol=1e-8, max_iter=5000)

# Reset to defaults
Bhramari.reset_config!()
```
"""
Base.@kwdef mutable struct Config
    tol::Float64 = 1e-6
    max_iter::Int = 1000
    max_iter_policy::Int = 100
end

const _CONFIG = Config()
const CONFIG = _CONFIG

"""
    get_config() -> Config

Get the current global configuration.

# Example
```julia
config = Bhramari.get_config()
println("Current tolerance: \$(config.tol)")
```
"""
get_config() = _CONFIG

"""
    set_config!(; tol=nothing, max_iter=nothing, max_iter_policy=nothing)

Update global configuration parameters. Only specified parameters are changed.

# Arguments
- `tol::Float64`: Convergence tolerance for iterative algorithms
- `max_iter::Int`: Maximum iterations for value iteration algorithms
- `max_iter_policy::Int`: Maximum iterations for policy iteration algorithms

# Example
```julia
# Change only tolerance
Bhramari.set_config!(tol=1e-8)

# Change multiple parameters
Bhramari.set_config!(tol=1e-8, max_iter=5000)
```
"""
function set_config!(; tol=nothing, max_iter=nothing, max_iter_policy=nothing)
    !isnothing(tol) && (_CONFIG.tol = tol)
    !isnothing(max_iter) && (_CONFIG.max_iter = max_iter)
    !isnothing(max_iter_policy) && (_CONFIG.max_iter_policy = max_iter_policy)
    return _CONFIG
end

"""
    reset_config!()

Reset all configuration parameters to their default values.

# Example
```julia
Bhramari.reset_config!()
```
"""
function reset_config!()
    _CONFIG.tol = 1e-6
    _CONFIG.max_iter = 1000
    _CONFIG.max_iter_policy = 100
    return _CONFIG
end


