# // # FILE: .\src\IO\ExportVTK.jl

module ExportVTK 

using Printf 

export export_mesh, export_solution 

function export_solution(nodes::Matrix{Float32}, 
                         elements::Matrix{Int}, 
                         U_full::Vector{Float32}, 
                         F::Vector{Float32}, 
                         bc_indicator::Matrix{Float32}, 
                         principal_field::Matrix{Float32}, 
                         vonmises_field::Vector{Float32}, 
                         full_stress_voigt::Matrix{Float32}, 
                         l1_stress_norm_field::Vector{Float32},
                         principal_dir_field::Matrix{Float32}; 
                         density::Union{Vector{Float32}, Nothing}=nothing,
                         scale::Float32=Float32(1.0),
                         threshold::Float32=0.01f0, 
                         filename::String="solution_output.vtu",
                         save_principal_vectors::Bool=false) 

    function sanitize_data(data) 
        data = replace(data, NaN => Float32(0.0), Inf => Float32(0.0), -Inf => Float32(0.0)) 
        max_val = maximum(abs.(data)) 
        if max_val > Float32(1.0e10) 
            return clamp.(data, Float32(-1.0e10), Float32(1.0e10)) 
        end 
        return data 
    end 
      
    U_full = sanitize_data(U_full) 
    F_sanitized = sanitize_data(F) 
    bc_sanitized = sanitize_data(bc_indicator)
    nodes = sanitize_data(nodes) 
    
    l1_stress_norm_field = sanitize_data(l1_stress_norm_field) 

    nNodes = size(nodes, 1) 
    nElem  = size(elements, 1) 

    valid_elements = Int[] 
    
    # 1. Filter Active Elements
    export_threshold = threshold
    if density !== nothing
        for e = 1:nElem 
            if density[e] >= export_threshold 
                push!(valid_elements, e) 
            end
        end 
    else
        valid_elements = collect(1:nElem)
    end

    nElem_valid = length(valid_elements) 

    # 2. Prepare Nodal Data
    displacement = zeros(Float32, nNodes, 3) 
    forces_vec   = zeros(Float32, nNodes, 3)
    bcs_vec      = zeros(Float32, nNodes, 3)
      
    for i in 1:nNodes 
        base_idx = 3*(i-1)
        if base_idx + 3 <= length(U_full) 
            displacement[i, 1] = U_full[base_idx + 1] 
            displacement[i, 2] = U_full[base_idx + 2] 
            displacement[i, 3] = U_full[base_idx + 3] 
        end 
        
        if base_idx + 3 <= length(F_sanitized)
            forces_vec[i, 1] = F_sanitized[base_idx + 1]
            forces_vec[i, 2] = F_sanitized[base_idx + 2]
            forces_vec[i, 3] = F_sanitized[base_idx + 3]
        end

        if i <= size(bc_sanitized, 1)
            bcs_vec[i, 1] = bc_sanitized[i, 1]
            bcs_vec[i, 2] = bc_sanitized[i, 2]
            bcs_vec[i, 3] = bc_sanitized[i, 3]
        end
    end 
    
    disp_mag = sqrt.(sum(displacement.^2, dims=2))[:,1]         

    # 3. Filter Elemental Data
    l1_valid = l1_stress_norm_field[valid_elements] 
    vm_valid = vonmises_field[valid_elements]
    
    if endswith(lowercase(filename), ".vtu"); combined_filename = filename[1:end-4] * ".vtk"
    elseif !endswith(lowercase(filename), ".vtk"); combined_filename = filename * ".vtk"
    else; combined_filename = filename; end

    try 
        open(combined_filename, "w") do file 
            write(file, "# vtk DataFile Version 3.0\n") 
            write(file, "HEXA FEM Solution (Undeformed)\n") 
            write(file, "BINARY\n") 
            write(file, "DATASET UNSTRUCTURED_GRID\n") 
              
            # --- Grid Geometry ---
            write(file, "POINTS $(nNodes) float\n") 
            coords_flat = vec(nodes') 
            write(file, hton.(Float32.(coords_flat))) 
              
            write(file, "\nCELLS $(nElem_valid) $(nElem_valid * 9)\n") 
            cell_data = Vector{Int32}(undef, nElem_valid * 9)
            idx = 1
            for e in valid_elements
                cell_data[idx] = Int32(8) 
                idx += 1
                for j in 1:8 
                    cell_data[idx] = Int32(elements[e, j] - 1) 
                    idx += 1
                end
            end
            write(file, hton.(cell_data)) 
              
            write(file, "\nCELL_TYPES $(nElem_valid)\n") 
            cell_types = fill(Int32(12), nElem_valid) 
            write(file, hton.(cell_types)) 
              
            # --- Point Data ---
            write(file, "\nPOINT_DATA $(nNodes)\n") 
              
            write(file, "VECTORS Displacement float\n") 
            disp_flat = vec(displacement')
            write(file, hton.(Float32.(disp_flat))) 
              
            write(file, "\nVECTORS External_Forces float\n")
            forces_flat = vec(forces_vec')
            write(file, hton.(Float32.(forces_flat)))

            write(file, "\nVECTORS Boundary_Conditions float\n")
            bcs_flat = vec(bcs_vec')
            write(file, hton.(Float32.(bcs_flat)))

            write(file, "\nSCALARS Displacement_Magnitude float 1\n") 
            write(file, "LOOKUP_TABLE default\n") 
            write(file, hton.(Float32.(disp_mag))) 
              
            # --- Cell Data ---
            write(file, "\nCELL_DATA $(nElem_valid)\n") 
              
            write(file, "SCALARS l1_stress_norm float 1\n") 
            write(file, "LOOKUP_TABLE default\n") 
            write(file, hton.(Float32.(l1_valid))) 
            
            write(file, "\nSCALARS Von_Mises float 1\n") 
            write(file, "LOOKUP_TABLE default\n") 
            write(file, hton.(Float32.(vm_valid))) 

            # --- OPTIMIZATION: Principal Stress Vector ---
            # Exports Vector = Direction * Magnitude (Major Principal Stress)
            # This allows visualizing "Flow of Force" (Tension/Compression) efficiently
            if save_principal_vectors && !isempty(principal_field) && !isempty(principal_dir_field)
                # We calculate this on the fly to save memory
                ps_vec_flat = zeros(Float32, nElem_valid * 3)
                
                # Using scalar loop for speed
                for (i, e) in enumerate(valid_elements)
                    # Major Principal Stress (s1)
                    mag = principal_field[1, e] 
                    # Direction Vector
                    dx = principal_dir_field[1, e]
                    dy = principal_dir_field[2, e]
                    dz = principal_dir_field[3, e]
                    
                    ps_vec_flat[3*(i-1)+1] = dx * mag
                    ps_vec_flat[3*(i-1)+2] = dy * mag
                    ps_vec_flat[3*(i-1)+3] = dz * mag
                end
                
                write(file, "\nVECTORS Major_Principal_Stress float\n")
                write(file, hton.(ps_vec_flat))
                
                # Also export Scalar Principal Values
                s1_valid = principal_field[1, valid_elements]
                s3_valid = principal_field[3, valid_elements] # Min (Compression)
                
                write(file, "\nSCALARS Principal_Stress_Max float 1\n")
                write(file, "LOOKUP_TABLE default\n")
                write(file, hton.(Float32.(s1_valid)))
                
                write(file, "\nSCALARS Principal_Stress_Min float 1\n")
                write(file, "LOOKUP_TABLE default\n")
                write(file, hton.(Float32.(s3_valid)))
            end
              
            if density !== nothing
                write(file, "\nSCALARS Element_Density float 1\n")
                write(file, "LOOKUP_TABLE default\n")
                density_valid = density[valid_elements]
                write(file, hton.(Float32.(density_valid)))
            end
        end 
    catch e 
        @error "Failed to save combined VTK file: $e" 
    end 
    return nothing 
end 

function export_binary_for_web(filename::String, 
                               nodes::Matrix{Float32}, 
                               elements::Matrix{Int}, 
                               density::Vector{Float32}, 
                               l1_stress::Vector{Float32},
                               principal_field::Matrix{Float32},
                               geom,
                               threshold::Float32,
                               iter::Int,
                               current_radius::Float32,
                               config::Dict)
    
    valid_indices = findall(x -> x >= threshold, density)
    count = length(valid_indices)
    if count == 0; return; end

    centroids_flat = zeros(Float32, count * 3)
    densities_out = density[valid_indices]
    signed_l1_out = zeros(Float32, count)

    Threads.@threads for i in 1:count
        idx = valid_indices[i]
        c = MeshUtilities.element_centroid(idx, nodes, elements)
        centroids_flat[3*(i-1)+1] = c[1]
        centroids_flat[3*(i-1)+2] = c[2]
        centroids_flat[3*(i-1)+3] = c[3]

        s1 = principal_field[1, idx]
        s2 = principal_field[2, idx]
        s3 = principal_field[3, idx]

        abs_max = abs(s1); sign_val = sign(s1)
        if abs(s2) > abs_max; abs_max = abs(s2); sign_val = sign(s2); end
        if abs(s3) > abs_max; abs_max = abs(s3); sign_val = sign(s3); end
        
        signed_l1_out[i] = l1_stress[idx] * sign_val
    end

    meta = deepcopy(config)
    meta["iteration"] = iter
    meta["radius"] = current_radius
    meta["threshold"] = threshold
    
    if haskey(meta, "geometry") && isa(meta["geometry"], Dict)
        for (key, shape) in meta["geometry"]
            if isa(shape, Dict) && haskey(shape, "type")
                if !haskey(shape, "action") && haskey(shape, "stiffness_ratio")
                    ratio = Float32(shape["stiffness_ratio"])
                    shape["action"] = ratio > 0 ? "add" : "remove"
                end
            end
        end
    end

    meta["loads"] = get(config, "external_forces", [])
    meta["bcs"] = get(config, "boundary_conditions", [])
    meta["settings"] = get(config, "optimization_parameters", Dict())
    
    json_str = JSON.json(meta)
    json_bytes = Vector{UInt8}(json_str)
    json_len = UInt32(length(json_bytes))

    io_buf = IOBuffer()
    write(io_buf, 0x48455841) # Magic "HEXA"
    write(io_buf, UInt32(2))  
    write(io_buf, Int32(iter))
    write(io_buf, Float32(current_radius))
    write(io_buf, Float32(threshold))
    write(io_buf, UInt32(count))
    write(io_buf, Float32(geom.dx))
    write(io_buf, Float32(geom.dy))
    write(io_buf, Float32(geom.dz))
    write(io_buf, Float32.(centroids_flat)) 
    write(io_buf, Float32.(densities_out))
    write(io_buf, Float32.(signed_l1_out))
    write(io_buf, json_len)
    write(io_buf, json_bytes)
    
    open(filename, "w") do f
        write(f, take!(io_buf))
    end
end

function export_iteration_results(iter::Int, base_name::String, RESULTS_DIR::String, 
                                  nodes::Matrix{Float32}, elements::Matrix{Int}, 
                                  U_full::Vector{Float32}, F::Vector{Float32}, 
                                  bc_indicator::Matrix{Float32}, principal_field::Matrix{Float32}, 
                                  vonmises_field::Vector{Float32}, full_stress_voigt::Matrix{Float32}, 
                                  l1_stress_norm_field::Vector{Float32}, principal_dir_field::Matrix{Float32},
                                  density::Vector{Float32}, E::Float32, geom; 
                                  iso_threshold::Float32=0.8f0,
                                  current_radius::Float32=0.0f0,
                                  config::Dict=Dict(),
                                  save_bin::Bool=true,
                                  save_stl::Bool=true,
                                  save_vtk::Bool=true)
      
    iter_prefix = "iter_$(iter)_"

    if save_bin
        print("      > Writing Checkpoint/Web Binary...")
        t_web = time()
        bin_filename = joinpath(RESULTS_DIR, "$(iter_prefix)$(base_name)_webdata.bin")
        export_binary_for_web(bin_filename, nodes, elements, density, l1_stress_norm_field, principal_field, geom, iso_threshold, iter, current_radius, config)
        @printf(" done (%.3fs)\n", time() - t_web)
    end

    if save_vtk
        print("      > Writing VTK (Paraview)...")
        t_vtk = time()
        solution_filename = joinpath(RESULTS_DIR, "$(iter_prefix)$(base_name)_solution") 
        
        # Check config for the new vector flag
        out_settings = get(config, "output_settings", Dict())
        save_vec_val = get(out_settings, "save_principal_stress_vectors", "no")
        save_vectors = (lowercase(save_vec_val) == "yes" || save_vec_val == true)

        ExportVTK.export_solution(nodes, elements, U_full, F, bc_indicator, 
                                  principal_field, vonmises_field, full_stress_voigt, 
                                  l1_stress_norm_field, principal_dir_field; 
                                  density=density, threshold=iso_threshold, scale=Float32(1.0), 
                                  filename=solution_filename,
                                  save_principal_vectors=save_vectors)
        @printf(" done (%.3fs)\n", time() - t_vtk)
    end

    if save_stl
        print("      > Writing Isosurface STL...")
        t_stl = time()
        stl_filename = joinpath(RESULTS_DIR, "$(iter_prefix)$(base_name)_isosurface.stl")
        
        out_settings = get(config, "output_settings", Dict())
        subdiv = get(out_settings, "stl_subdivision_level", 2)
        smooth = get(out_settings, "stl_smoothing_passes", 2)
        mesh_smooth = get(out_settings, "stl_mesh_smoothing_iters", 3)
        
        export_smooth_watertight_stl(density, geom, iso_threshold, stl_filename; 
                                     subdivision_level=subdiv, 
                                     smoothing_passes=smooth,
                                     mesh_smoothing_iters=mesh_smooth)
        @printf(" done (%.3fs)\n", time() - t_stl)
    end
end 

end