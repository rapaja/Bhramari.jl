module Bhramari

"""Module defining abstract types and basic interfaces for
Markov Decision Processes (MDPs), policies, and value functions,
as well as some basic implementations and algorithms."""
module MarkovDecisionProcesses
include("MarkovDecisionProcesses/_mdp_global_config.jl")
include("MarkovDecisionProcesses/_mdp.jl")
end # module MarkovDecisionProcesses

module ReinforcementLearning
include("ReinforcementLearning/_rl.jl")
end # module ReinforcementLearning

end # module Bhramari
