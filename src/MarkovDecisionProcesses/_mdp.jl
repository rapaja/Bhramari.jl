export MarkovDecisionProcess, DeterministicMarkovDecisionProcess, StochasticMarkovDecisionProcess
export Policy, TabularPolicy, PolicyDistribution
export VFunction, TabularVFunction, QFunction, TabularQFunction
export get_states, get_actions, get_transition_function, get_reward_function, get_discount_factor
export to_std_tuple
export initialize_policy, initialize_v_function, initialize_q_function
export randomized_policy
export DictPolicy, DictVFunction
export greedy_policy, value_update!, evaluate_policy
export bellman_update!, v_by_value_iteration, v_by_value_iteration_with_progress, run_value_iteration_with_progress
export v_by_policy_iteration


# Abstract data types
# ---------------------------------------------------------

"""Base abstract type for Markov Decision Processes (MDPs).
Parametrized by state type `S` and action type `A`."""
abstract type MarkovDecisionProcess{S,A} end

"""Base abstract type for deterministic MDPs.
Parametrized by state type `S` and action type `A`."""
abstract type DeterministicMarkovDecisionProcess{S,A} <: MarkovDecisionProcess{S,A} end

"""Base abstract type for stochastic MDPs.
Parametrized by state type `S` and action type `A`."""
abstract type StochasticMarkovDecisionProcess{S,A} <: MarkovDecisionProcess{S,A} end

"""Base abstract type for policies.
Parametrized by state type `S` and action type `A`.

A policy maps states to actions. 
The mapping can be static or dynamic, deterministic or stochastic.
"""
abstract type Policy{S,A} end

"""Base abstract type for policy distributions.
Parametrized by state type `S` and action type `A`."""
abstract type PolicyDistribution{S,A} end

"""Base abstract type for state value functions.
Parametrized by state type `S`."""
abstract type VFunction{S} end

"""Base abstract type for action value functions.
Parametrized by state type `S` and action type `A`."""
abstract type QFunction{S,A} end

"""Base abstract type for tabular state value functions.
Parametrized by state type `S`.

A tabular value function can independently store and update
the value estimates for each state."""
abstract type TabularVFunction{S} <: VFunction{S} end

"""Base abstract type for tabular action value functions.
Parametrized by state type `S` and action type `A`.

A tabular Q function can independently store and update
the value estimates for each state-action pair."""
abstract type TabularQFunction{S,A} <: QFunction{S,A} end

"""Base abstract type for tabular policies.
Parametrized by state type `S` and action type `A`.

A tabular policy can independently store and update
the action selected in each state."""
abstract type TabularPolicy{S,A} <: Policy{S,A} end


# Basic interfaces
# ---------------------------------------------------------

"""Convert MDP to standard tuple representation:
(states, actions, transition_function, reward_function, discount_factor)"""
to_std_tuple(mdp::MarkovDecisionProcess) = error("Not implemented for type $(typeof(mdp))")

# Policies and value functions can be copied
Base.copy(p::Policy) = error("Not implemented for Policy type $(typeof(p))")
Base.copy(p::PolicyDistribution) = error("Not implemented for PolicyDistribution type $(typeof(p))")
Base.copy(v::VFunction) = error("Not implemented for VFunction type $(typeof(v))")
Base.copy(q::QFunction) = error("Not implemented for QFunction type $(typeof(q))")

# Policies and value functions can be indexed by state
# In case of policies and V functions, indexing returns a single action and value.
# In case of policy distributions and Q functions, indexing returns a distribution over actions and all action values, respectively.
Base.getindex(p::Policy, s) = error("Not implemented for Policy type $(typeof(p))")
Base.getindex(p::PolicyDistribution, s) = error("Not implemented for PolicyDistribution type $(typeof(p))")
Base.getindex(v::VFunction, s) = error("Not implemented for VFunction type $(typeof(v))")
Base.getindex(q::QFunction, s) = error("Not implemented for QFunction type $(typeof(q))")

# Policies and value functions can be called as functions
# In all cases, a single value is returned.
# In case of policies and V functions, the argument is a state.
# In case of policy distributions and Q functions, the arguments are state and action.
(p::Policy)(s) = error("Not implemented for Policy type $(typeof(p))")
(p::PolicyDistribution)(s, a) = error("Not implemented for PolicyDistribution type $(typeof(p))")
(v::VFunction)(s) = error("Not implemented for VFunction type $(typeof(v))")
(q::QFunction)(s, a) = error("Not implemented for QFunction type $(typeof(q))")

"""
    get_states(obj)

Get the collection of states associated with the given MDP, policy, policy distribution, or value function.
"""
get_states(dmdp::MarkovDecisionProcess) = error("Not implemented for MDP type $(typeof(dmdp))")
get_states(policy::Policy) = error("Not implemented for Policy type $(typeof(policy))")
get_states(policy_dist::PolicyDistribution) = error("Not implemented for PolicyDistribution type $(typeof(policy_dist))")
get_states(v::VFunction) = error("Not implemented for VFunction type $(typeof(v))")
get_states(q::QFunction) = error("Not implemented for QFunction type $(typeof(q))")

"""
    get_actions(obj)

Get the collection of actions associated with the given MDP, policy, policy distribution, or Q function.
"""
get_actions(dmdp::MarkovDecisionProcess) = error("Not implemented for MDP type $(typeof(dmdp))")
get_actions(policy::Policy) = error("Not implemented for Policy type $(typeof(policy))")
get_actions(policy_dist::PolicyDistribution) = error("Not implemented for PolicyDistribution type $(typeof(policy_dist))")
get_actions(q::QFunction) = error("Not implemented for QFunction type $(typeof(q))")

# MDPs can provide their discount factor
get_discount_factor(dmdp::MarkovDecisionProcess) = error("Not implemented for MDP type $(typeof(dmdp))")

# Deterministic MDPs can provide their transition and reward functions
get_transition_function(dmdp::DeterministicMarkovDecisionProcess) = error("Not implemented for MDP type $(typeof(dmdp))")
get_reward_function(dmdp::DeterministicMarkovDecisionProcess) = error("Not implemented for MDP type $(typeof(dmdp))")

is_terminal_state(dmdp::MarkovDecisionProcess, s) = error("Not implemented for MDP type $(typeof(dmdp))")

# Tabular policies and value functions can be initialized
initialize_policy(T::Type{<:TabularPolicy}, ::MarkovDecisionProcess) = error("Not implemented for Policy type $T")
initialize_v_function(T::Type{<:TabularVFunction}, ::MarkovDecisionProcess) = error("Not implemented for VFunction type $T")
initialize_q_function(T::Type{<:TabularQFunction}, ::MarkovDecisionProcess) = error("Not implemented for QFunction type $T")

# Tabular V and Q functions, as well as tabular policies, can be mutated by indexing
Base.setindex!(v::TabularVFunction, val, s) = error("Not implemented for tabular VFunction type $(typeof(v))")
Base.setindex!(q::TabularQFunction, val, s, a) = error("Not implemented for tabular QFunction type $(typeof(q))")
Base.setindex!(p::TabularPolicy, a, s) = error("Not implemented for tabular Policy type $(typeof(p))")


# Utility functions
# ---------------------------------------------------------

# Standard tuple representation of MDPs
to_std_tuple(mdp::DeterministicMarkovDecisionProcess) = get_states(mdp), get_actions(mdp), get_transition_function(mdp), get_reward_function(mdp), get_discount_factor(mdp)

# Policy obtained from another policy by randomization.
struct RandomizedPolicy{S,A} <: Policy{S,A}
    inner::Policy{S,A}
    ε::Float64
end

Base.getindex(p::RandomizedPolicy, s) = rand() > p.ε ? p.inner(s) : rand(get_actions(p.inner))
(p::RandomizedPolicy)(s) = p[s]
Base.copy(p::RandomizedPolicy) = RandomizedPolicy(copy(p.inner), p.ε)
get_states(p::RandomizedPolicy) = get_states(p.inner)
get_actions(p::RandomizedPolicy) = get_actions(p.inner)

randomized_policy(policy::Policy; ε=0.1) = RandomizedPolicy(policy, ε)


# Basic, dictionary-backed implementations of tabular
# policies and value functions.
# ---------------------------------------------------------

struct DictPolicy{S,A} <: TabularPolicy{S,A}
    dict::Dict{S,A}
end

Base.getindex(p::DictPolicy, s) = p.dict[s]
Base.setindex!(p::DictPolicy, a, s) = (p.dict[s] = a)
Base.copy(p::DictPolicy) = DictPolicy(copy(p.dict))
get_actions(p::DictPolicy) = unique(collect(values(p.dict)))
get_states(p::DictPolicy) = collect(keys(p.dict))
(p::DictPolicy)(s) = p.dict[s]

initialize_policy(::Type{<:DictPolicy}, mdp::MarkovDecisionProcess) = DictPolicy(Dict(s => rand(get_actions(mdp)) for s in get_states(mdp)))
initialize_policy(mdp::MarkovDecisionProcess) = initialize_policy(DictPolicy, mdp)

struct DictVFunction{S} <: TabularVFunction{S}
    dict::Dict{S,Float64}
end

Base.getindex(v::DictVFunction, s) = v.dict[s]
Base.setindex!(v::DictVFunction, val, s) = (v.dict[s] = val)
(v::DictVFunction)(s) = v.dict[s]
Base.copy(v::DictVFunction) = DictVFunction(copy(v.dict))
get_states(v::DictVFunction) = collect(keys(v.dict))

initialize_v_function(::Type{<:DictVFunction}, mdp::MarkovDecisionProcess) = DictVFunction(Dict(s => rand() for s in get_states(mdp)))
initialize_v_function(mdp::MarkovDecisionProcess) = initialize_v_function(DictVFunction, mdp)

# Core functions and algorithms
# ---------------------------------------------------------

# Tabular policy can be derived from VFunction and environment model
function greedy_policy(T::Type{<:TabularPolicy}, v::VFunction, dmdp::DeterministicMarkovDecisionProcess)
    states, actions, next_state, reward, discount = to_std_tuple(dmdp)
    policy = initialize_policy(T, dmdp)
    for s in states
        policy[s] = argmax(a -> begin
                ns = next_state(s, a)
                r = reward(s, a)
                is_terminal_state(dmdp, ns) ? r : r + discount * v[ns]
            end, actions)
    end
    return policy
end
greedy_policy(v::VFunction, dmdp::DeterministicMarkovDecisionProcess) = greedy_policy(DictPolicy, v, dmdp)

function value_update!(dmdp::DeterministicMarkovDecisionProcess, v::TabularVFunction, policy::Policy)
    states, _, next_state, reward, discount = to_std_tuple(dmdp)  # actions are unused here because policy already selects action per state
    δ = 0.0
    for s in states
        a = policy[s]
        ns = next_state(s, a)
        r = reward(s, a)
        v_new = is_terminal_state(dmdp, ns) ? r : r + discount * v[ns]
        δ = max(δ, abs(v_new - v[s]))
        v[s] = v_new
    end
    return δ
end

function evaluate_policy(dmdp::DeterministicMarkovDecisionProcess, v0::VFunction, policy::Policy; tol=_CONFIG.tol, max_iter=_CONFIG.max_iter)
    v, δ, iter = copy(v0), Inf, 0
    while iter < max_iter
        δ = value_update!(dmdp, v, policy)
        if δ < tol
            break
        end
        iter += 1
    end
    return v, δ, iter
end
evaluate_policy(T::Type{<:TabularVFunction}, dmdp::DeterministicMarkovDecisionProcess, policy::Policy; tol=_CONFIG.tol, max_iter=_CONFIG.max_iter) =
    evaluate_policy(dmdp, initialize_v_function(T, dmdp), policy; tol=tol, max_iter=max_iter)
evaluate_policy(dmdp::DeterministicMarkovDecisionProcess, policy::Policy; tol=_CONFIG.tol, max_iter=_CONFIG.max_iter) =
    evaluate_policy(DictVFunction, dmdp, policy; tol=tol, max_iter=max_iter)

function bellman_update!(dmdp::DeterministicMarkovDecisionProcess, v::TabularVFunction)
    states, actions, next_state, reward, discount = to_std_tuple(dmdp)
    δ = 0.0
    for s in states
        v_new = maximum(a -> begin
                ns = next_state(s, a)
                r = reward(s, a)
                is_terminal_state(dmdp, ns) ? r : r + discount * v[ns]
            end, actions)
        δ = max(δ, abs(v_new - v[s]))
        v[s] = v_new
    end
    return δ
end

function v_by_value_iteration(dmdp::DeterministicMarkovDecisionProcess, v0::TabularVFunction; tol=_CONFIG.tol, max_iter=_CONFIG.max_iter)
    v, δ, iter = copy(v0), Inf, 0
    while iter < max_iter
        δ = bellman_update!(dmdp, v)
        if δ < tol
            break
        end
        iter += 1
    end
    return v, δ, iter
end

"""
    v_by_value_iteration_with_progress(dmdp, v0; tol, max_iter)

Generator-based value iteration that yields progress information during computation.

Yields a named tuple `(iteration, delta, value_function, converged, elapsed_time)` 
after each iteration.

# Arguments
- `dmdp`: Deterministic Markov Decision Process
- `v0`: Initial value function
- `tol`: Convergence tolerance (default: from global config)
- `max_iter`: Maximum iterations (default: from global config)

# Returns
Generator that yields progress information and finally returns `(v, δ, iter)`

# Examples
```julia
# Basic usage - handle progress yourself
for progress in v_by_value_iteration_with_progress(mdp, v0)
    println("Iteration: \$(progress.iteration), δ = \$(progress.delta)")
    if progress.converged
        println("Converged!")
        break
    end
end

# Get final result
result = nothing
for progress in v_by_value_iteration_with_progress(mdp, v0)
    result = progress
end
final_v, final_delta, final_iter = result.value_function, result.delta, result.iteration
```
"""
function v_by_value_iteration_with_progress(
    dmdp::DeterministicMarkovDecisionProcess, 
    v0::TabularVFunction; 
    tol=_CONFIG.tol, 
    max_iter=_CONFIG.max_iter
)
    return Channel() do ch
        v, δ, iter = copy(v0), Inf, 0
        start_time = time()
        
        while iter < max_iter
            δ = bellman_update!(dmdp, v)
            iter += 1
            
            progress = (
                iteration = iter,
                delta = δ,
                value_function = copy(v),
                converged = δ < tol,
                elapsed_time = time() - start_time
            )
            
            put!(ch, progress)
            
            if δ < tol
                break
            end
        end
    end
end
v_by_value_iteration(T::Type{<:TabularVFunction}, dmdp::DeterministicMarkovDecisionProcess; tol=_CONFIG.tol, max_iter=_CONFIG.max_iter) =
    v_by_value_iteration(dmdp, initialize_v_function(T, dmdp); tol=tol, max_iter=max_iter)
v_by_value_iteration(dmdp::DeterministicMarkovDecisionProcess; tol=_CONFIG.tol, max_iter=_CONFIG.max_iter) =
    v_by_value_iteration(DictVFunction, dmdp; tol=tol, max_iter=max_iter)

# Convenience functions for generator-based value iteration
v_by_value_iteration_with_progress(T::Type{<:TabularVFunction}, dmdp::DeterministicMarkovDecisionProcess; kwargs...) =
    v_by_value_iteration_with_progress(dmdp, initialize_v_function(T, dmdp); kwargs...)
v_by_value_iteration_with_progress(dmdp::DeterministicMarkovDecisionProcess; kwargs...) =
    v_by_value_iteration_with_progress(DictVFunction, dmdp; kwargs...)

function v_by_policy_iteration(VFuncType::Type{<:TabularVFunction}, PolicyType::Type{<:TabularPolicy}, dmdp::DeterministicMarkovDecisionProcess, policy0::Policy; tol=_CONFIG.tol, max_iter=_CONFIG.max_iter_policy, max_iter_value=_CONFIG.max_iter)
    states = get_states(dmdp)
    @assert Set(states) == Set(get_states(policy0)) "States of MDP and initial policy must match."
    policy = policy0
    v, _, _ = evaluate_policy(VFuncType, dmdp, policy; tol=tol, max_iter=max_iter_value)
    iter = 0
    while iter < max_iter
        policy_new = greedy_policy(PolicyType, v, dmdp)
        if all(policy[s] == policy_new[s] for s in states)
            break
        end
        v_new, _, _ = evaluate_policy(VFuncType, dmdp, policy_new; tol=tol, max_iter=max_iter_value)
        δ = maximum(abs(v_new[s] - v[s]) for s in states)
        v = v_new
        policy = policy_new
        iter += 1
        if δ < tol
            break
        end
    end
    return policy, v, iter
end
v_by_policy_iteration(VFuncType::Type{<:TabularVFunction}, dmdp::DeterministicMarkovDecisionProcess, policy0::Policy; tol=_CONFIG.tol, max_iter=_CONFIG.max_iter_policy, max_iter_value=_CONFIG.max_iter) =
    v_by_policy_iteration(VFuncType, DictPolicy, dmdp, policy0; tol=tol, max_iter=max_iter, max_iter_value=max_iter_value)
v_by_policy_iteration(dmdp::DeterministicMarkovDecisionProcess, policy0::Policy; tol=_CONFIG.tol, max_iter=_CONFIG.max_iter_policy, max_iter_value=_CONFIG.max_iter) =
    v_by_policy_iteration(DictVFunction, DictPolicy, dmdp, policy0; tol=tol, max_iter=max_iter, max_iter_value=max_iter_value)
v_by_policy_iteration(dmdp::DeterministicMarkovDecisionProcess; tol=_CONFIG.tol, max_iter=_CONFIG.max_iter_policy, max_iter_value=_CONFIG.max_iter) =
    v_by_policy_iteration(DictVFunction, DictPolicy, dmdp, initialize_policy(DictPolicy, dmdp); tol=tol, max_iter=max_iter, max_iter_value=max_iter_value)
