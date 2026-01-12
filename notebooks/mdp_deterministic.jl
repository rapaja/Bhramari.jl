# Deterministic Markov Decision Process (DMDP) implementation in Julia

# Establishing basic interface of a DMDP object


"""
	dmdp_to_tuple(dmdp::Tuple)

Converts a DMDP to standard tuple containing: 
    - state space, 
    - action space, 
    - transition function, 
    - reward function, and 
    - discount factor.

Throws error if conversion is not successful.
"""
dmdp_to_tuple(dmdp) = error("`dmdp_to_tuple` not implemented for $(typeof(dmdp))")
dmdp_to_tuple(dmdp::Tuple) = length(dmdp) == 5 ? (dmdp[1], dmdp[2], dmdp[3], dmdp[4], dmdp[5]) : error("DMDP tuple must have 5 elements: (states, actions, transition, reward, discount)")

function bellman_operator(dmdp, v)
    S, A, f, h, γ = dmdp_to_tuple(dmdp)
    v_new = similar(v)
    for s in S
        v_new[s] = maximum([h(s, a) + γ * v[f(s, a)] for a in A])
    end
    return v_new
end

function bellman_operator!(dmdp, v)
    S, A, f, h, γ = dmdp_to_tuple(dmdp)
    δ = 0.0
    for s in S
        v_new = maximum([h(s, a) + γ * v[f(s, a)] for a in A])
        δ = max(δ, abs(v_new - v[s]))
        v_new[s] = v_new
    end
    return δ
end

function initial_value_function(dmdp)
    S, _, _, _, _ = dmdp_to_tuple(dmdp)
    # Return a dict so v[s] is valid for arbitrary state labels s
    return Dict(s => 0.0 for s in S)
end

function value_iteration(dmdp; tol=1e-6, max_iter=1000)
    v = initial_value_function(dmdp)
    for _ in 1:max_iter
        δ = bellman_operator!(dmdp, v)
        if δ < tol
            break
        end
    end
    return v
end

function extract_policy(dmdp, v)
    S, A, f, h, γ = dmdp_to_tuple(dmdp)
    policy = Dict{eltype(S), eltype(A)}()
    for s in S
        best_a = nothing
        q = Dict(a => h(s, a) + γ * v[f(s, a)] for a in A)
        best_a = argmax(q)
        policy[s] = best_a
    end
    return policy
end

function policy_evaluation(dmdp, policy; tol=1e-6, max_iter=1000)
    S, _, f, h, γ = dmdp_to_tuple(dmdp)
    v = initial_value_function(dmdp)
    for _ in 1:max_iter
        δ = 0.0
        for s in S
            a = policy[s]
            v_new = h(s, a) + γ * v[f(s, a)]
            δ = max(δ, abs(v_new - v[s]))
            v[s] = v_new
        end
        if δ < tol
            break
        end
    end
    return v
end

function policy_iteration(dmdp; tol=1e-6, max_iter=100)
    S, A, f, h, γ = dmdp_to_tuple(dmdp)
    # Initialize arbitrary policy
    policy = Dict(s => first(A) for s in S)
    for _ in 1:max_iter
        v = policy_evaluation(dmdp, policy; tol=tol)
        policy_stable = true
        for s in S
            old_a = policy[s]
            q = Dict(a => h(s, a) + γ * v[f(s, a)] for a in A)
            best_a = argmax(q)
            policy[s] = best_a
            if old_a != best_a
                policy_stable = false
            end
        end
        if policy_stable
            break
        end
    end
    return policy
end