export MarkovDecisionProcess, DeterministicMarkovDecisionProcess, StochasticMarkovDecisionProcess
export Policy, TabularPolicy, PolicyDistribution
export VFunction, TabularVFunction, QFunction, TabularQFunction
export get_states, get_actions, get_transition_function, get_reward_function, get_discount_factor
export to_std_tuple
export initialize_policy, initialize_v_function, initialize_q_function
export randomized_policy
export DictPolicy, DictVFunction
export greedy_policy, get_policy, value_update!, evaluate_policy, evaluate_policy_with_deltas
export bellman_update!, find_optimal_value, find_policy_value
export ValueIterationAlgorithm, PolicyEvaluationAlgorithm, PolicyIterationAlgorithm, GeneralizedPolicyIterationAlgorithm
export policy_iteration!, generalized_policy_iteration!
export PolicyFromVFunction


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
# =========================================================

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
# =========================================================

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

"""Policy derived from a value function and an MDP model.

The policy acts greedily by default and can optionally take a random action
with probability `ε`.
"""
struct PolicyFromVFunction{S,A} <: Policy{S,A}
    dmdp::DeterministicMarkovDecisionProcess{S,A}
    v::VFunction{S}
    ε::Float64
end

function _greedy_action(dmdp::DeterministicMarkovDecisionProcess, v::VFunction, s)
    _, actions, next_state, reward, discount = to_std_tuple(dmdp)
    return argmax(actions) do a
        ns = next_state(s, a)
        r = reward(s, a)
        is_terminal_state(dmdp, ns) ? r : r + discount * v[ns]
    end
end

Base.getindex(p::PolicyFromVFunction, s) = rand() < p.ε ? rand(get_actions(p.dmdp)) : _greedy_action(p.dmdp, p.v, s)
(p::PolicyFromVFunction)(s) = p[s]
Base.copy(p::PolicyFromVFunction) = PolicyFromVFunction(p.dmdp, copy(p.v), p.ε)
get_states(p::PolicyFromVFunction) = get_states(p.dmdp)
get_actions(p::PolicyFromVFunction) = get_actions(p.dmdp)

get_policy(dmdp::DeterministicMarkovDecisionProcess, v::VFunction; ε=0.0) = PolicyFromVFunction(dmdp, copy(v), ε)
get_policy(dmdp::DeterministicMarkovDecisionProcess, v::VFunction, ε::Real) = get_policy(dmdp, v; ε=ε)


# Basic, dictionary-backed implementations of tabular
# policies and value functions.
# =========================================================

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

function _copy_tabular_policy(T::Type{<:TabularPolicy}, dmdp::MarkovDecisionProcess, policy::Policy)
    copied_policy = initialize_policy(T, dmdp)
    for s in get_states(dmdp)
        copied_policy[s] = policy[s]
    end
    return copied_policy
end

function _copy_tabular_v_function(T::Type{<:TabularVFunction}, dmdp::MarkovDecisionProcess, v::VFunction)
    copied_v = initialize_v_function(T, dmdp)
    for s in get_states(dmdp)
        copied_v[s] = v[s]
    end
    return copied_v
end

# Core functions and algorithms
# =========================================================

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

function find_optimal_value(dmdp::DeterministicMarkovDecisionProcess, v0::VFunction; tol=_CONFIG.tol, max_iter=_CONFIG.max_iter)
    v = copy(v0)
    δ = Inf
    iter = 0
    while iter < max_iter
        δ = bellman_update!(dmdp, v)
        iter += 1
        if δ < tol
            break
        end
    end
    return v, δ, iter
end


# Policy evaluation via iterative value updates
# ----------------------------------------------------------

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
    v, deltas, iter = evaluate_policy_with_deltas(dmdp, v0, policy; tol=tol, max_iter=max_iter)
    δ = isempty(deltas) ? Inf : deltas[end]
    return v, δ, iter
end

function evaluate_policy_with_deltas(dmdp::DeterministicMarkovDecisionProcess, v0::VFunction, policy::Policy; tol=_CONFIG.tol, max_iter=_CONFIG.max_iter)
    alg = PolicyEvaluationAlgorithm(dmdp, _copy_tabular_v_function(DictVFunction, dmdp, v0), policy; tol=tol, max_iter=max_iter)
    deltas = Float64[]
    iter = 0
    for progress in alg
        iter = progress.iteration
        push!(deltas, progress.delta)
        if progress.converged
            break
        end
    end
    return alg.v, deltas, iter
end
evaluate_policy(T::Type{<:TabularVFunction}, dmdp::DeterministicMarkovDecisionProcess, policy::Policy; tol=_CONFIG.tol, max_iter=_CONFIG.max_iter) =
    evaluate_policy(dmdp, initialize_v_function(T, dmdp), policy; tol=tol, max_iter=max_iter)
evaluate_policy(dmdp::DeterministicMarkovDecisionProcess, policy::Policy; tol=_CONFIG.tol, max_iter=_CONFIG.max_iter) =
    evaluate_policy(DictVFunction, dmdp, policy; tol=tol, max_iter=max_iter)
find_policy_value(dmdp::DeterministicMarkovDecisionProcess, v0::VFunction, policy::Policy; tol=_CONFIG.tol, max_iter=_CONFIG.max_iter) =
    evaluate_policy(dmdp, v0, policy; tol=tol, max_iter=max_iter)


struct PolicyEvaluationAlgorithm
    tol::Float64
    max_iter::Int
    dmdp::DeterministicMarkovDecisionProcess
    v::TabularVFunction
    policy::Policy
end

PolicyEvaluationAlgorithm(dmdp::DeterministicMarkovDecisionProcess, v0::TabularVFunction, policy::Policy; tol=_CONFIG.tol, max_iter=_CONFIG.max_iter) =
    PolicyEvaluationAlgorithm(tol, max_iter, dmdp, copy(v0), policy)
PolicyEvaluationAlgorithm(VFuncType::Type{<:TabularVFunction}, dmdp::DeterministicMarkovDecisionProcess, policy::Policy; tol=_CONFIG.tol, max_iter=_CONFIG.max_iter) =
    PolicyEvaluationAlgorithm(dmdp, initialize_v_function(VFuncType, dmdp), policy; tol=tol, max_iter=max_iter)
PolicyEvaluationAlgorithm(dmdp::DeterministicMarkovDecisionProcess, policy::Policy; tol=_CONFIG.tol, max_iter=_CONFIG.max_iter) =
    PolicyEvaluationAlgorithm(DictVFunction, dmdp, policy; tol=tol, max_iter=max_iter)

function Base.iterate(alg::PolicyEvaluationAlgorithm, state=0)
    if state >= alg.max_iter
        return nothing
    end

    δ = value_update!(alg.dmdp, alg.v, alg.policy)
    iter = state + 1

    progress = (
        iteration=iter,
        delta=δ,
        converged=δ < alg.tol,
    )

    return progress, iter
end


# Value iteration algorithm
# ----------------------------------------------------------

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

struct ValueIterationAlgorithm
    tol::Float64
    max_iter::Int
    dmdp::DeterministicMarkovDecisionProcess
    v::TabularVFunction
end

ValueIterationAlgorithm(dmdp::DeterministicMarkovDecisionProcess, v0::TabularVFunction; tol=_CONFIG.tol, max_iter=_CONFIG.max_iter) =
    ValueIterationAlgorithm(tol, max_iter, dmdp, copy(v0))
ValueIterationAlgorithm(VFuncType::Type{<:TabularVFunction}, dmdp::DeterministicMarkovDecisionProcess; tol=_CONFIG.tol, max_iter=_CONFIG.max_iter) =
    ValueIterationAlgorithm(dmdp, initialize_v_function(VFuncType, dmdp); tol=tol, max_iter=max_iter)
ValueIterationAlgorithm(dmdp::DeterministicMarkovDecisionProcess; tol=_CONFIG.tol, max_iter=_CONFIG.max_iter) =
    ValueIterationAlgorithm(DictVFunction, dmdp; tol=tol, max_iter=max_iter)

function Base.iterate(alg::ValueIterationAlgorithm, state=0)
    if state >= alg.max_iter
        return nothing
    end

    δ = bellman_update!(alg.dmdp, alg.v)
    iter = state + 1

    if δ < alg.tol
        return nothing
    end

    progress = (
        iteration=iter,
        delta=δ,
        converged=δ < alg.tol,
    )

    return progress, iter
end

struct PolicyIterationAlgorithm
    tol::Float64
    max_iter::Int
    max_iter_value::Int
    dmdp::DeterministicMarkovDecisionProcess
    policy::TabularPolicy
    v::TabularVFunction
end

PolicyIterationAlgorithm(dmdp::DeterministicMarkovDecisionProcess, v0::TabularVFunction, policy0::Policy; tol=_CONFIG.tol, max_iter=_CONFIG.max_iter_policy, max_iter_value=_CONFIG.max_iter) =
    PolicyIterationAlgorithm(tol, max_iter, max_iter_value, dmdp, _copy_tabular_policy(DictPolicy, dmdp, policy0), copy(v0))
PolicyIterationAlgorithm(VFuncType::Type{<:TabularVFunction}, dmdp::DeterministicMarkovDecisionProcess, policy0::Policy; tol=_CONFIG.tol, max_iter=_CONFIG.max_iter_policy, max_iter_value=_CONFIG.max_iter) =
    PolicyIterationAlgorithm(dmdp, initialize_v_function(VFuncType, dmdp), policy0; tol=tol, max_iter=max_iter, max_iter_value=max_iter_value)
PolicyIterationAlgorithm(dmdp::DeterministicMarkovDecisionProcess, policy0::Policy; tol=_CONFIG.tol, max_iter=_CONFIG.max_iter_policy, max_iter_value=_CONFIG.max_iter) =
    PolicyIterationAlgorithm(DictVFunction, dmdp, policy0; tol=tol, max_iter=max_iter, max_iter_value=max_iter_value)
PolicyIterationAlgorithm(dmdp::DeterministicMarkovDecisionProcess; tol=_CONFIG.tol, max_iter=_CONFIG.max_iter_policy, max_iter_value=_CONFIG.max_iter) =
    PolicyIterationAlgorithm(DictVFunction, dmdp, initialize_policy(DictPolicy, dmdp); tol=tol, max_iter=max_iter, max_iter_value=max_iter_value)

function Base.iterate(alg::PolicyIterationAlgorithm, state=(0, false))
    iter, done = state
    if done || iter >= alg.max_iter
        return nothing
    end

    iter += 1
    v_new, δ, _ = evaluate_policy(alg.dmdp, alg.v, alg.policy; tol=alg.tol, max_iter=alg.max_iter_value)
    policy_new = greedy_policy(typeof(alg.policy), v_new, alg.dmdp)
    policy_stable = all(alg.policy[s] == policy_new[s] for s in get_states(alg.dmdp))

    for s in get_states(alg.dmdp)
        alg.policy[s] = policy_new[s]
        alg.v[s] = v_new[s]
    end

    progress = (
        iteration=iter,
        delta=δ,
        policy_stable=policy_stable,
        converged=policy_stable,
    )

    return progress, (iter, policy_stable)
end

function policy_iteration!(dmdp::DeterministicMarkovDecisionProcess, v0::VFunction, policy0::Policy; tol=_CONFIG.tol, max_iter=_CONFIG.max_iter_policy, max_iter_value=_CONFIG.max_iter)
    v = _copy_tabular_v_function(DictVFunction, dmdp, v0)
    policy = _copy_tabular_policy(DictPolicy, dmdp, policy0)
    iter = 0
    while iter < max_iter
        v, _, _ = evaluate_policy(dmdp, v, policy; tol=tol, max_iter=max_iter_value)
        policy_new = greedy_policy(typeof(policy), v, dmdp)
        iter += 1
        if all(policy[s] == policy_new[s] for s in get_states(dmdp))
            policy = policy_new
            break
        end
        policy = policy_new
    end
    return policy, v, iter
end

policy_iteration!(dmdp::DeterministicMarkovDecisionProcess, policy0::Policy; tol=_CONFIG.tol, max_iter=_CONFIG.max_iter_policy, max_iter_value=_CONFIG.max_iter) =
    policy_iteration!(dmdp, initialize_v_function(DictVFunction, dmdp), policy0; tol=tol, max_iter=max_iter, max_iter_value=max_iter_value)

struct GeneralizedPolicyIterationAlgorithm
    tol::Float64
    max_iter::Int
    dmdp::DeterministicMarkovDecisionProcess
    policy::TabularPolicy
    v::TabularVFunction
end

GeneralizedPolicyIterationAlgorithm(dmdp::DeterministicMarkovDecisionProcess, v0::TabularVFunction, policy0::Policy; tol=_CONFIG.tol, max_iter=_CONFIG.max_iter) =
    GeneralizedPolicyIterationAlgorithm(tol, max_iter, dmdp, _copy_tabular_policy(DictPolicy, dmdp, policy0), copy(v0))
GeneralizedPolicyIterationAlgorithm(dmdp::DeterministicMarkovDecisionProcess, policy0::Policy; tol=_CONFIG.tol, max_iter=_CONFIG.max_iter) =
    GeneralizedPolicyIterationAlgorithm(dmdp, initialize_v_function(DictVFunction, dmdp), policy0; tol=tol, max_iter=max_iter)
GeneralizedPolicyIterationAlgorithm(dmdp::DeterministicMarkovDecisionProcess; tol=_CONFIG.tol, max_iter=_CONFIG.max_iter) =
    GeneralizedPolicyIterationAlgorithm(dmdp, initialize_policy(DictPolicy, dmdp); tol=tol, max_iter=max_iter)

function Base.iterate(alg::GeneralizedPolicyIterationAlgorithm, state=(0, false))
    iter, done = state
    if done || iter >= alg.max_iter
        return nothing
    end

    iter += 1
    δ = value_update!(alg.dmdp, alg.v, alg.policy)
    policy_new = greedy_policy(typeof(alg.policy), alg.v, alg.dmdp)
    policy_stable = all(alg.policy[s] == policy_new[s] for s in get_states(alg.dmdp))

    for s in get_states(alg.dmdp)
        alg.policy[s] = policy_new[s]
    end

    progress = (
        iteration=iter,
        delta=δ,
        policy_stable=policy_stable,
        converged=policy_stable && δ < alg.tol,
    )

    return progress, (iter, progress.converged)
end

function generalized_policy_iteration!(dmdp::DeterministicMarkovDecisionProcess, v0::VFunction, policy0::Policy; tol=_CONFIG.tol, max_iter=_CONFIG.max_iter)
    v = _copy_tabular_v_function(DictVFunction, dmdp, v0)
    policy = _copy_tabular_policy(DictPolicy, dmdp, policy0)
    iter = 0
    while iter < max_iter
        δ = value_update!(dmdp, v, policy)
        policy_new = greedy_policy(typeof(policy), v, dmdp)
        iter += 1
        if all(policy[s] == policy_new[s] for s in get_states(dmdp)) && δ < tol
            policy = policy_new
            break
        end
        policy = policy_new
    end
    return policy, v, iter
end

generalized_policy_iteration!(dmdp::DeterministicMarkovDecisionProcess, policy0::Policy; tol=_CONFIG.tol, max_iter=_CONFIG.max_iter) =
    generalized_policy_iteration!(dmdp, initialize_v_function(DictVFunction, dmdp), policy0; tol=tol, max_iter=max_iter)
