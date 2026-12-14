# Algeon cuGraph Fork

This repository is forked from NVIDIA [cuGraph](https://github.com/rapidsai/cugraph) at `v26.12.00`
on branch `algeon-26.12` ([diff](https://github.com/algeon-dev/cugraph/compare/v26.12.00...algeon-dev:cugraph:algeon-26.12)).
It carries the changes that [Algeon](https://github.com/algeon-dev/algeon) needs from the C and C++
APIs. Upstream documentation lives in the
[cuGraph repository](https://github.com/rapidsai/cugraph/blob/v26.12.00/README.md).

## Fork Modifications

### Features

- **Predicate-aware single-GPU BFS**: adds `cugraph_bfs_with_predicates` and
  `cugraph_bfs_predicate_result_t` across C++, C, and Python APIs with vertex include/exclude
  filters, device-resident edge-ID mask lowering (`bfs_edge_id_mask.cu`), and target early exit.
- **Typed C API error contract and query-domain OOM attribution**: adds
  `cugraph_error_allocation_source`, `cugraph_error_failure_source`, `cugraph_error_domain_id`,
  `cugraph_error_member_id`, `cugraph_error_generation`, `cugraph_error_requested_bytes`,
  `cugraph_error_alignment`, `cugraph_error_cuda_error`, and `CUGRAPH_INVALID_STATE`. Maps
  `cugraph::logic_error` (preserving location-free `reason()`) and `std::invalid_argument` to
  `CUGRAPH_INVALID_INPUT`, maps `rmm::out_of_memory`, `rmm::bad_alloc`, and `std::bad_alloc` to
  `CUGRAPH_ALLOC_ERROR`, and propagates `cudf::rust::memory::attributed_out_of_memory` metadata.
- **Runtime effective device memory provider**: adds `cugraph::detail::effective_device_memory`
  registration hooks and routes all 16 internal `totalGlobalMem` sizing sites through the active
  query memory budget.
- **Non-convergence reporting for centrality algorithms**: adds `allow_nonconvergence` C/C++ entry
  points for eigenvector centrality, Katz centrality, and HITS, plus
  `cugraph_hits_result_converged`.
- **Packed 64-bit radix edge sorting**: packs renumbered `(major, minor)` endpoint offsets into a
  single `uint64_t` key in `sort_and_compress_edgelist` when the combined bit widths fit in 64 bits,
  replacing comparison merge sort with Thrust radix sort and reducing 8-byte vertex-ID peak memory.
- **Deterministic multisource betweenness accumulation**: folds per-source contributions into
  single-GPU multisource betweenness centrality in source order instead of with floating-point
  atomics.
- **Fast renumbering and symmetric minor degrees**: computes single-GPU renumbering degrees from
  sort run lengths via `find_uniques_and_counts` and derives unmasked symmetric minor degrees
  directly from major offsets.

### Bug Fixes

- **Weighted shortest-path extraction (`cugraph_extract_paths`)**: reconstructs SSSP paths on
  device by walking predecessor chains instead of reading floating-point distances as `vertex_t`
  hop counts, validating missing, unreachable, and cyclic predecessors.
- **Multisource betweenness source batching and stride overflow**: stops
  `multisource_backward_pass` from zeroing accumulated centralities per batch, fixes the
  `batch_partition_frontier` `lower_bound`/`upper_bound` mismatch, and widens 2D BFS strides to
  `size_t`.
- **`cugraph_k_core` uninitialized `degree_type`**: reads member `degree_type_` when `core_result`
  is `NULL`.
- **PageRank C API null-result dereference**: returns immediately on `run_algorithm` failure in
  `cugraph_pagerank` and `cugraph_personalized_pagerank`.
- **Weighted cosine empty-intersection NaN and neighborhood normalization**: guards zero
  denominators in `cosine_functor_t` and normalizes cosine similarity over full neighborhoods.
- **BFS `depth_limit` clamping and hop counting**: clamps oversized `size_t depth_limit` values
  before narrowing to `vertex_t` and stops predicate BFS after `depth_limit` hops.
- **Leiden connectivity and modularity**: splits disconnected communities in flat Leiden output via
  WCC and recomputes modularity on the final flattened partition.
- **C API graph construction, result factory, and `transpose_storage` exception safety**: uses RAII
  ownership across `graph_sg.cpp`, `result_factory.hpp`, and `transpose_storage`, rejects
  transposing graphs carrying edge timestamps, and moves MG graph-creation collectives inside the
  C API exception boundary.
- **Weighted graph construction peak memory**: eliminates a redundant `E`-element temporary buffer
  and partitions sorting in `create_graph_from_edgelist_impl.cuh` and `structure_utils.cuh`.
- **`build.sh` empty `VERBOSE_FLAG` argument**: omits empty positional `""` arguments passed to
  `cmake --build` when `-v` is unset.

### Workarounds

- **Explicit symmetric-graph rejection in C API SCC**: rejects symmetric graphs with
  `CUGRAPH_INVALID_INPUT` in `cugraph_strongly_connected_components` before dispatch, directing
  callers to `cugraph_weakly_connected_components`.
- **Unweighted SSSP unit-weight synthesis**: synthesizes constant unit weights (`1`) in
  `cugraph_sssp` on unweighted graphs to avoid dereferencing a null `edge_weights_` pointer.
- **CMake `cudf_rust` header discovery and `extract_paths.cpp` CUDA compilation**: discovers
  `cudf_rust/error_boundary.hpp` and `cudf_rust/memory_resource.h` from `rmm_ROOT`, links
  `cugraph_c` privately against `cuco::cuco` for `bfs_edge_id_mask.cu`, marks
  `src/c_api/extract_paths.cpp` as `LANGUAGE CUDA`, and registers the fork's C++ contract tests.
