import Pkg

# Activate the local Julia environment and install exact dependencies.
Pkg.activate(joinpath(@__DIR__, ".julia_env"))
Pkg.instantiate()
Pkg.precompile()
