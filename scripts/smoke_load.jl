using Dates

const ROOT = normpath(joinpath(@__DIR__, ".."))

function mark(label)
    println("[$(Dates.format(now(), "HH:MM:SS"))] $(label)")
    flush(stdout)
end

cd(ROOT)
mark("start")
include(joinpath(ROOT, "paper_rl_cdo_controller.jl"))
mark("loaded paper_rl_cdo_controller.jl")
include(joinpath(ROOT, "run_shmpc_case_cde.jl"))
mark("loaded run_shmpc_case_cde.jl")
include(joinpath(ROOT, "shmpc_modified_core.jl"))
mark("loaded shmpc_modified_core.jl")
include(joinpath(ROOT, "run_shmpc_modified_cases.jl"))
mark("loaded run_shmpc_modified_cases.jl")
include(joinpath(ROOT, "run_paper_rl_cdo_cases.jl"))
mark("loaded run_paper_rl_cdo_cases.jl")
