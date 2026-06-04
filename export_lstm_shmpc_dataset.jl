if pwd() != @__DIR__
    cd(@__DIR__)
end

using JSON

include("run_shmpc_case_cde.jl")

const LSTM_DATASET_OUTPUT_DIR = joinpath(@__DIR__, "outputs", "lstm_shmpc_dataset")
const LSTM_REQUIRED_ROLLOUT_COLUMNS = Set([
    "time_s",
    "heli_U_mps", "heli_V_mps", "heli_W_mps",
    "heli_X_m", "heli_Y_m", "heli_Z_m",
    "target_U_mps", "target_V_mps", "target_W_mps",
    "target_X_m", "target_Y_m", "target_Z_m",
    "theta_c_deg", "theta_s_deg", "theta_0_deg", "theta_T_deg",
])

function _parse_meta_value(text::AbstractString)
    value = strip(text)
    lower = lowercase(value)
    if lower == "true"
        return true
    elseif lower == "false"
        return false
    end
    try
        return parse(Float64, value)
    catch
        return value
    end
end

function parse_metadata_file(path::AbstractString)
    data = Dict{String, Any}()
    current_block = ""
    for raw_line in eachline(path)
        line = rstrip(raw_line)
        isempty(line) && continue
        if endswith(line, ":") && !occursin("=", line)
            current_block = strip(line[1:end-1])
            continue
        end
        if !isempty(current_block) && startswith(raw_line, "  ") && occursin("=", line)
            key, value = split(line, "="; limit=2)
            data["$(current_block).$(strip(key))"] = _parse_meta_value(value)
            continue
        end
        if !startswith(raw_line, "  ")
            current_block = ""
        end
        if occursin("=", line)
            key, value = split(line, "="; limit=2)
            data[strip(key)] = _parse_meta_value(value)
        end
    end
    return data
end

function deterministic_split(scenario_id::AbstractString)
    bucket = sum(Int(c) for c in scenario_id) % 10
    return bucket <= 6 ? "train" : (bucket <= 8 ? "val" : "test")
end

function infer_case_name(csv_path::AbstractString)
    m = match(r"case_([a-z])_timeseries\.csv", lowercase(basename(csv_path)))
    m === nothing && return "?"
    return uppercase(m.captures[1])
end

function infer_approach_type(case_name::AbstractString)
    key = uppercase(strip(case_name))
    if key == "A"
        return "straight"
    elseif key == "B"
        return "diagonal"
    elseif key in ("C", "D", "E")
        return "lateral"
    end
    return "unknown"
end

function infer_controller_family(csv_path::AbstractString)
    text = lowercase(csv_path)
    if occursin("lstm_shmpc", text)
        return "lstm_shmpc"
    elseif occursin("modified", text)
        return "modified_shmpc"
    end
    return "baseline_shmpc"
end

function find_metadata_for_csv(csv_path::AbstractString)
    dir = dirname(csv_path)
    case_name = lowercase(infer_case_name(csv_path))
    for candidate in (
        joinpath(dir, "case_$(case_name)_metadata.txt"),
        joinpath(dir, "case_$(case_name)_modified_metadata.txt"),
    )
        isfile(candidate) && return candidate
    end
    return nothing
end

function csv_has_required_columns(csv_path::AbstractString)
    open(csv_path, "r") do io
        eof(io) && return false
        header = split(strip(readline(io)), ",")
        header_set = Set(strip.(header))
        return all(col -> col in header_set, LSTM_REQUIRED_ROLLOUT_COLUMNS)
    end
end

function refresh_benchmark_rollouts!(output_dir::AbstractString; include_e::Bool=false)
    source_root = joinpath(output_dir, "sources", "current_as_is")
    ab_out = joinpath(source_root, "case_ab")
    cde_out = joinpath(source_root, "case_cde")
    mkpath(ab_out)
    mkpath(cde_out)

    for case_name in ("A", "B")
        cfg = default_case_config(case_name)
        cfg.output_dir = ab_out
        result = run_case(cfg)
        write_case_csv(result)
        write_case_metadata(result)
    end

    case_names = include_e ? ("C", "D", "E") : ("C", "D")
    for case_name in case_names
        cfg = default_cde_config(case_name)
        cfg.output_dir = cde_out
        result = run_cde_case(cfg)
        write_case_csv(result)
        write_cde_metadata(result)
    end
    return source_root
end

function collect_rollout_entries(search_roots::Vector{String})
    entries = Vector{Dict{String, Any}}()
    seen = Set{String}()
    for root in search_roots
        isdir(root) || continue
        for (dirpath, _, filenames) in walkdir(root)
            for filename in filenames
                endswith(filename, "_timeseries.csv") || continue
                csv_path = normpath(joinpath(dirpath, filename))
                csv_path in seen && continue
                csv_has_required_columns(csv_path) || continue
                metadata_path = find_metadata_for_csv(csv_path)
                metadata_path === nothing && continue
                meta = parse_metadata_file(metadata_path)
                scenario_id = replace(relpath(csv_path, @__DIR__), '\\' => '/')
                push!(entries, Dict(
                    "scenario_id" => replace(scenario_id, ".csv" => ""),
                    "csv_path" => csv_path,
                    "metadata_path" => metadata_path,
                    "split" => deterministic_split(scenario_id),
                    "case_name" => infer_case_name(csv_path),
                    "approach_type" => infer_approach_type(infer_case_name(csv_path)),
                    "controller_family" => infer_controller_family(csv_path),
                    "target_vx_ms" => Float64(get(meta, "target_vx_ms", 0.0)),
                    "deck_motion_scale" => Float64(get(meta, "deck_motion_scale", 1.0)),
                    "constrained" => Bool(get(meta, "constrained", true)),
                    "enable_ceti" => Bool(get(meta, "enable_ceti", false)),
                    "ceti_sigma_w_ms" => Float64(get(meta, "ceti_sigma_w_ms", 0.0)),
                    "seed" => Int(round(Float64(get(meta, "ceti_seed", 0.0)))),
                ))
                push!(seen, csv_path)
            end
        end
    end
    sort!(entries; by=entry -> (entry["split"], entry["case_name"], entry["scenario_id"]))
    return entries
end

function write_manifest_summary(output_dir::AbstractString, entries::Vector{Dict{String, Any}})
    split_counts = Dict{String, Int}()
    family_counts = Dict{String, Int}()
    case_counts = Dict{String, Int}()
    for entry in entries
        split_counts[entry["split"]] = get(split_counts, entry["split"], 0) + 1
        family_counts[entry["controller_family"]] = get(family_counts, entry["controller_family"], 0) + 1
        case_counts[entry["case_name"]] = get(case_counts, entry["case_name"], 0) + 1
    end
    summary_path = joinpath(output_dir, "manifest_summary.md")
    open(summary_path, "w") do io
        println(io, "# LSTM-SHMPC Dataset Manifest")
        println(io)
        println(io, "entries = $(length(entries))")
        println(io)
        println(io, "## By Split")
        for key in sort(collect(keys(split_counts)))
            println(io, "- $(key): $(split_counts[key])")
        end
        println(io)
        println(io, "## By Controller Family")
        for key in sort(collect(keys(family_counts)))
            println(io, "- $(key): $(family_counts[key])")
        end
        println(io)
        println(io, "## By Case")
        for key in sort(collect(keys(case_counts)))
            println(io, "- $(key): $(case_counts[key])")
        end
    end
    return summary_path
end

function parse_export_args(args::Vector{String})
    output_dir = LSTM_DATASET_OUTPUT_DIR
    search_roots = String[
        joinpath(@__DIR__, "outputs"),
        joinpath(@__DIR__, "tuning_probe_fast"),
        joinpath(@__DIR__, "tuning_probe_paper_a"),
        joinpath(@__DIR__, "cde_smoke"),
    ]
    replay_benchmark = false
    include_e = false
    for arg in args
        startswith(arg, "--") || error("Expected --key or --key=value, got $(arg)")
        if arg == "--replay-benchmark"
            replay_benchmark = true
            continue
        elseif arg == "--include-e"
            include_e = true
            continue
        end
        key, value = split(arg[3:end], "="; limit=2)
        if key == "output-dir"
            output_dir = abspath(value)
        elseif key == "search-roots"
            search_roots = [abspath(strip(x)) for x in split(value, ";") if !isempty(strip(x))]
        else
            error("Unknown argument --$(key)")
        end
    end
    return output_dir, search_roots, replay_benchmark, include_e
end

function main(args::Vector{String})
    output_dir, search_roots, replay_benchmark, include_e = parse_export_args(args)
    mkpath(output_dir)
    if replay_benchmark
        refresh_benchmark_rollouts!(output_dir; include_e=include_e)
    end
    entries = collect_rollout_entries(search_roots)
    manifest_path = joinpath(output_dir, "manifest.json")
    open(manifest_path, "w") do io
        JSON.print(io, Dict("entries" => entries), 2)
    end
    summary_path = write_manifest_summary(output_dir, entries)
    println("manifest=$(manifest_path)")
    println("summary=$(summary_path)")
    println("entry_count=$(length(entries))")
end

if lowercase(basename(PROGRAM_FILE)) == lowercase(basename(@__FILE__))
    main(ARGS)
end
