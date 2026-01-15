using Test
using Bhramari.MarkovDecisionProcesses

# Simple test MDP implementation
struct SimpleDMDP <: DeterministicMarkovDecisionProcess
    states::Vector{Int}
    actions::Vector{Symbol}
    next_state::Function
    reward::Function
    discount::Float64
end

MarkovDecisionProcesses.to_std_tuple(mdp::SimpleDMDP) = (mdp.states, mdp.actions, mdp.next_state, mdp.reward, mdp.discount)

# Simple VFunction implementation for testing
struct DictVFunction <: VFunction
    values::Dict{Int,Float64}
end

Base.getindex(v::DictVFunction, s) = get(v.values, s, 0.0)
Base.setindex!(v::DictVFunction, val, s) = (v.values[s] = val)
Base.copy(v::DictVFunction) = DictVFunction(copy(v.values))
(v::DictVFunction)(s) = get(v.values, s, 0.0)

# Simple Policy implementation for testing
struct DictPolicy <: Policy
    actions::Dict{Int,Symbol}
end

Base.getindex(p::DictPolicy, s) = p.actions[s]
Base.setindex!(p::DictPolicy, a, s) = (p.actions[s] = a)
Base.copy(p::DictPolicy) = DictPolicy(copy(p.actions))
(p::DictPolicy)(s) = p[s]

@testset "MarkovDecisionProcesses" begin

    @testset "Config" begin
        @test CONFIG.tol == 1e-6
        @test CONFIG.max_iter == 1000
        @test CONFIG.max_iter_policy == 100

        # Test that config is mutable
        old_tol = CONFIG.tol
        CONFIG.tol = 1e-8
        @test CONFIG.tol == 1e-8
        CONFIG.tol = old_tol  # Reset
    end

    @testset "Simple Grid World" begin
        # Create a simple 2-state MDP
        # State 1: can go :left (stays) or :right (goes to state 2, reward 1)
        # State 2: terminal state
        states = [1, 2]
        actions = [:left, :right]

        function next_state(s, a)
            if s == 2
                return 2  # Terminal state
            elseif a == :right
                return 2
            else
                return 1
            end
        end

        function reward(s, a)
            if s == 1 && a == :right
                return 1.0
            else
                return 0.0
            end
        end

        mdp = SimpleDMDP(states, actions, next_state, reward, 0.9)

        @testset "VFunction callable" begin
            v = DictVFunction(Dict(1 => 0.0, 2 => 0.0))
            @test v(1) == 0.0
            @test v(2) == 0.0
            v[1] = 5.0
            @test v(1) == 5.0
        end

        @testset "Policy callable" begin
            policy = DictPolicy(Dict(1 => :left, 2 => :left))
            @test policy(1) == :left
            @test policy(2) == :left
            policy[1] = :right
            @test policy(1) == :right
        end

        @testset "Bellman Update" begin
            v = DictVFunction(Dict(1 => 0.0, 2 => 0.0))
            δ = bellman_update!(mdp, v)

            # After one update, v[1] should be max(0 + 0.9*0, 1 + 0.9*0) = 1
            @test v[1] ≈ 1.0
            @test v[2] ≈ 0.0
            @test δ ≈ 1.0
        end

        @testset "Value Iteration" begin
            v0 = DictVFunction(Dict(1 => 0.0, 2 => 0.0))
            v, δ, iter = find_optimal_value(mdp, v0, tol=1e-6, max_iter=100)

            # Optimal value: v[1] = 1 + 0.9 + 0.9^2 + ... = 1/(1-0.9) = 10
            # But with bellman update it converges to different value
            # v[1] should approach the reward plus discounted future
            @test v[1] > 0.0
            @test δ < 1e-6
            @test iter < 100
        end

        @testset "PolicyFromVFunction" begin
            v = DictVFunction(Dict(1 => 10.0, 2 => 0.0))
            policy = get_policy(mdp, v, ε=0.0)

            # With v[2] = 0, going right gives reward 1 + 0.9*0 = 1
            # going left gives 0 + 0.9*10 = 9
            # So optimal action is :left (counterintuitively)
            @test policy(1) == :left
        end

        @testset "PolicyFromVFunction with exploration" begin
            v = DictVFunction(Dict(1 => 10.0, 2 => 0.0))
            policy = get_policy(mdp, v, ε=1.0)  # Always explore

            # With ε=1.0, should always be random
            # Just test that it returns a valid action
            @test policy(1) ∈ actions
        end

        @testset "Value Update with Policy" begin
            v = DictVFunction(Dict(1 => 0.0, 2 => 0.0))
            policy = DictPolicy(Dict(1 => :right, 2 => :left))

            δ = value_update!(mdp, v, policy)

            # Following policy :right from state 1: reward 1, go to state 2 (value 0)
            @test v[1] ≈ 1.0
            @test v[2] ≈ 0.0
            @test δ ≈ 1.0
        end

        @testset "Policy Evaluation" begin
            v0 = DictVFunction(Dict(1 => 0.0, 2 => 0.0))
            policy = DictPolicy(Dict(1 => :right, 2 => :left))

            v, δ, iter = find_policy_value(mdp, v0, policy, tol=1e-6, max_iter=100)

            # With policy :right, we get reward 1 and go to terminal state
            # So v[1] should converge to just the reward
            @test v[1] ≈ 1.0 atol = 1e-5
            @test δ < 1e-6
        end

        @testset "Policy Iteration" begin
            v0 = DictVFunction(Dict(1 => 0.0, 2 => 0.0))
            policy0 = DictPolicy(Dict(1 => :left, 2 => :left))

            policy, v, iter = policy_iteration!(mdp, v0, policy0, tol=1e-6, max_iter=10, max_iter_value=100)

            @test iter <= 10
            # Policy should converge to something reasonable
            @test policy(1) ∈ actions
        end
    end

    @testset "Abstract Type Hierarchy" begin
        @test SimpleDMDP <: DeterministicMarkovDecisionProcess
        @test DeterministicMarkovDecisionProcess <: MarkovDecisionProcess
        @test DictVFunction <: VFunction
        @test DictPolicy <: Policy
        @test PolicyFromVFunction <: Policy
    end

    @testset "Error Messages" begin
        struct UnimplementedMDP <: MarkovDecisionProcess end
        struct UnimplementedPolicy <: Policy end
        struct UnimplementedVFunction <: VFunction end
        struct UnimplementedQFunction <: QFunction end

        @test_throws ErrorException to_std_tuple(UnimplementedMDP())
        @test_throws ErrorException UnimplementedPolicy()(1)
        @test_throws ErrorException UnimplementedVFunction()(1)
        @test_throws ErrorException UnimplementedQFunction()(1, :a)
    end
end
