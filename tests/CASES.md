# Test case catalog

Each entry matches its executable test docstring.

## test_backbone.py

### B01a — test_channel_and_layer_counts_require_python_integers

This test aims to verify that build_operator rejects noninteger counts.

Method: `BackboneTests.test_channel_and_layer_counts_require_python_integers`.

- **Given:** Each channel or layer count supplied as True, 2.0, "2" or None.
- **When:** Construct an operator with that count.
- **Expect:** TypeError names the count instead of coercing its value.
- **Why:** An explicit architecture must not depend on implicit conversion.

### B01b — test_channel_and_layer_counts_enforce_their_lower_bounds

This test aims to verify that build_operator rejects counts below their minimum.

Method: `BackboneTests.test_channel_and_layer_counts_enforce_their_lower_bounds`.

- **Given:** Nonpositive channel/layer counts, or hidden_channels=1.
- **When:** Construct an operator with each count.
- **Expect:** ValueError names the count that is too small.
- **Why:** Empty layers and a zero-width channel MLP cannot implement the contract.

### B01c — test_mode_declaration_requires_a_tuple_or_list

This test aims to verify that build_operator rejects other mode containers.

Method: `BackboneTests.test_mode_declaration_requires_a_tuple_or_list`.

- **Given:** n_modes supplied as an integer, string, set, iterator or None.
- **When:** Construct the operator.
- **Expect:** TypeError identifies n_modes.
- **Why:** The two spatial axes need an explicit ordered mode declaration.

### B01d — test_mode_declaration_requires_exactly_two_axes

This test aims to verify that build_operator rejects a mode count for other ranks.

Method: `BackboneTests.test_mode_declaration_requires_exactly_two_axes`.

- **Given:** Empty, one-item and three-item mode declarations.
- **When:** Construct the two-dimensional operator.
- **Expect:** ValueError reports that exactly two integers are required.
- **Why:** A 1D or 3D declaration must not silently change the model dimension.

### B01e — test_each_mode_count_requires_a_python_integer

This test aims to verify that build_operator rejects noninteger mode counts.

Method: `BackboneTests.test_each_mode_count_requires_a_python_integer`.

- **Given:** Either axis count supplied as True, 4.0, "4" or None.
- **When:** Construct the operator.
- **Expect:** TypeError names the offending n_modes index.
- **Why:** Fourier truncation must not rely on an implicit numeric conversion.

### B01f — test_each_mode_count_must_be_positive

This test aims to verify that build_operator rejects nonpositive mode counts.

Method: `BackboneTests.test_each_mode_count_must_be_positive`.

- **Given:** Either axis count set to zero or minus one.
- **When:** Construct the operator.
- **Expect:** ValueError names the offending n_modes index.
- **Why:** Each spatial axis must retain a positive declared mode count.

### B01g — test_constructed_modules_are_not_accepted_as_layer_factories

This test aims to verify that build_operator rejects a module instance as a factory.

Method: `BackboneTests.test_constructed_modules_are_not_accepted_as_layer_factories`.

- **Given:** conv_module is an already constructed nn.Identity module.
- **When:** Construct the operator.
- **Expect:** TypeError explains that a layer factory is required.
- **Why:** Calling a module instance would run forward instead of constructing layers.

### B01h — test_layer_factory_must_be_callable

This test aims to verify that build_operator rejects a noncallable layer factory.

Method: `BackboneTests.test_layer_factory_must_be_callable`.

- **Given:** conv_module supplied as None, an integer or a string.
- **When:** Construct the operator.
- **Expect:** TypeError identifies the required layer factory.
- **Why:** Invalid plugins should fail before backend layer construction.

### B01i — test_unexposed_architecture_options_are_rejected

This test aims to verify that build_operator rejects unsupported architecture options.

Method: `BackboneTests.test_unexposed_architecture_options_are_rejected`.

- **Given:** Extra keyword arguments for padding, normalization or resolution scaling.
- **When:** Call build_operator with each keyword.
- **Expect:** TypeError names the unsupported argument.
- **Why:** A comparison backbone must not silently ignore architectural differences.

### B01j — test_later_edits_to_the_callers_mode_list_do_not_change_the_model

This test aims to verify that build_operator owns its mode declaration.

Method: `BackboneTests.test_later_edits_to_the_callers_mode_list_do_not_change_the_model`.

- **Given:** An operator constructed from the caller's list [4, 4].
- **When:** Replace both list entries with 8 after construction.
- **Expect:** Model and convolution mode counts retain their original values.
- **Why:** Editing a configuration list must not silently alter a built model.

### B01k — test_omitting_the_layer_count_builds_four_blocks

This test aims to verify that build_operator defaults to four operator blocks.

Method: `BackboneTests.test_omitting_the_layer_count_builds_four_blocks`.

- **Given:** Valid channel and mode counts without an n_layers argument.
- **When:** Construct the operator.
- **Expect:** Its backbone contains exactly four spectral convolution layers.
- **Why:** An omitted layer count must have one documented and reproducible meaning.

### B01l — test_positional_embedding_rejects_nonstring_values_other_than_none

This test aims to verify that build_operator rejects nonstring embedding selectors.

Method: `BackboneTests.test_positional_embedding_rejects_nonstring_values_other_than_none`.

- **Given:** True, an integer, a list, a tensor or a module instead of an embedding selector.
- **When:** Construct an operator with each positional_embedding value.
- **Expect:** TypeError names positional_embedding and its supported choices.
- **Why:** An arbitrary object must not silently enable, disable or replace coordinate channels.

### B01m — test_positional_embedding_rejects_unknown_strings

This test aims to verify that build_operator rejects unknown coordinate constructions.

Method: `BackboneTests.test_positional_embedding_rejects_unknown_strings`.

- **Given:** Empty, differently capitalized and unsupported embedding strings.
- **When:** Construct an operator with each positional_embedding value.
- **Expect:** ValueError names positional_embedding and its supported choices.
- **Why:** A misspelled coordinate choice must not change the architecture through a fallback.

### B01n — test_no_embedding_lifts_only_the_supplied_channels

This test aims to verify that build_operator with no embedding adds no input channels.

Method: `BackboneTests.test_no_embedding_lifts_only_the_supplied_channels`.

- **Given:** in_channels=6 and positional_embedding=None.
- **When:** Construct the operator and inspect its lifting input.
- **Expect:** No positional embedding and exactly six lifting input channels.
- **Why:** Caller-supplied periodic features must not acquire two extra raw coordinate channels.

### B02a — test_seeded_parameters_equal_the_native_fno_parameters

This test aims to verify that build_operator initializes the native architecture unchanged.

Method: `BackboneTests.test_seeded_parameters_equal_the_native_fno_parameters`.

- **Given:** The wrapper and an explicitly configured native FNO both seeded with 17.
- **When:** Compare their named parameters.
- **Expect:** Parameter names, shapes and numerical values are exactly equal.
- **Why:** The wrapper must preserve the backend's trainable architecture and initialization.

### B02b — test_forward_equals_an_explicitly_configured_native_fno

This test aims to verify that model forward preserves native FNO computation.

Method: `BackboneTests.test_forward_equals_an_explicitly_configured_native_fno`.

- **Given:** Equally seeded wrapper/native models and a shared float32 input on an 8 by 6 grid.
- **When:** Evaluate both models.
- **Expect:** Their output tensors are exactly equal.
- **Why:** Input validation must not change the Fourier or surrounding block computation.

### B02c — test_input_gradients_equal_the_native_fno_gradients

This test aims to verify that model forward preserves native input gradients.

Method: `BackboneTests.test_input_gradients_equal_the_native_fno_gradients`.

- **Given:** Equally seeded wrapper/native models and independent copies of one input.
- **When:** Differentiate the same squared-output objective with respect to each input.
- **Expect:** Both input-gradient tensors are exactly equal and finite.
- **Why:** Reusing the layer in differentiable scientific computations requires the same derivative.

### B02d — test_parameter_gradients_equal_the_native_fno_gradients

This test aims to verify that model forward preserves native parameter gradients.

Method: `BackboneTests.test_parameter_gradients_equal_the_native_fno_gradients`.

- **Given:** Equally seeded wrapper/native models and a shared input.
- **When:** Backpropagate the same squared-output objective through each model.
- **Expect:** Every named parameter receives the same finite gradient in both models.
- **Why:** Training the wrapper must optimize the same network as the explicit backend model.

### B02e — test_construction_consumes_the_same_rng_stream_as_native_fno

This test aims to verify that build_operator preserves native RNG consumption.

Method: `BackboneTests.test_construction_consumes_the_same_rng_stream_as_native_fno`.

- **Given:** Wrapper and native construction each begin from PyTorch seed 17.
- **When:** Read the RNG state immediately after each construction.
- **Expect:** The two RNG states are exactly equal.
- **Why:** The wrapper must neither reseed nor add hidden random draws to an experiment.

### B02f — test_serialized_state_dict_restores_the_same_predictions

This test aims to verify that a serialized model state restores its predictions.

Method: `BackboneTests.test_serialized_state_dict_restores_the_same_predictions`.

- **Given:** A constructed model and its state dictionary saved to an in-memory byte stream.
- **When:** Deserialize that trusted stream and load a copy into a fresh model.
- **Expect:** Predictions exactly match the original model's predictions.
- **Why:** Checkpoint reuse must preserve numerical behavior, including backend metadata.

### B02g — test_a_native_state_dict_loads_without_parameter_key_translation

This test aims to verify that native FNO states load directly into the wrapper.

Method: `BackboneTests.test_a_native_state_dict_loads_without_parameter_key_translation`.

- **Given:** An explicit native FNO state and a separately initialized wrapper.
- **When:** Load a copy of the native state into the wrapper with strict checking.
- **Expect:** The wrapper produces exactly the native model's predictions.
- **Why:** Reuse of backend parameter layouts must not require hidden checkpoint conversion.

### B02h — test_forward_does_not_mutate_the_callers_input

This test aims to verify that model forward leaves the caller's tensor unchanged.

Method: `BackboneTests.test_forward_does_not_mutate_the_callers_input`.

- **Given:** A float32 input tensor and a saved clone of its values.
- **When:** Run model forward on the input.
- **Expect:** The input remains exactly equal to its saved clone.
- **Why:** One scientific input may be reused by several model comparisons.

### B02i — test_no_embedding_forward_equals_explicit_native_fno

This test aims to verify that build_operator without coordinates retains native FNO computation.

Method: `BackboneTests.test_no_embedding_forward_equals_explicit_native_fno`.

- **Given:** Wrapper and explicit native FNO both use positional_embedding=None and seed 17.
- **When:** Evaluate the same two-channel float32 input on an 8 by 6 grid.
- **Expect:** Exactly equal output tensors.
- **Why:** Disabling automatic coordinates should select the native architecture without custom computation.

### B02j — test_no_embedding_checkpoint_restores_predictions

This test aims to verify that an operator without coordinates preserves predictions through serialization.

Method: `BackboneTests.test_no_embedding_checkpoint_restores_predictions`.

- **Given:** An operator with positional_embedding=None and its state saved to an in-memory stream.
- **When:** Deserialize that trusted stream and strictly load a copy into another no-embedding operator.
- **Expect:** Exactly equal predictions on the same 8 by 6 input.
- **Why:** Checkpoint replay must preserve the different lifting shape used by caller-supplied coordinate features.

### B02k — test_nested_operator_state_restores_through_a_plain_module

This test aims to verify that a parent PyTorch module can strictly restore an operator child.

Method: `BackboneTests.test_nested_operator_state_restores_through_a_plain_module`.

- **Given:** A plain nn.Sequential containing an operator with no automatic coordinates.
- **When:** Save its state and strictly load that state into a separately initialized parent.
- **Expect:** The restored parent's predictions exactly equal the original predictions.
- **Why:** Recursive PyTorch loading must not encounter an unexpected unprefixed backend metadata key.

### B02l — test_two_operator_children_save_without_metadata_collisions

This test aims to verify that two operator children keep their checkpoint keys separate.

Method: `BackboneTests.test_two_operator_children_save_without_metadata_collisions`.

- **Given:** A ModuleDict with a grid-coordinate operator and a no-coordinate operator.
- **When:** Save both children through their parent while recording warnings.
- **Expect:** No warnings and every dictionary key starts with its child's name.
- **Why:** Multiple operator children must not overwrite one shared construction-metadata entry.

### B02m — test_nested_operator_preserves_pytorch_version_metadata

This test aims to verify that a nested operator retains PyTorch's module-version metadata.

Method: `BackboneTests.test_nested_operator_preserves_pytorch_version_metadata`.

- **Given:** A plain Sequential containing an operator.
- **When:** Save the parent state dictionary.
- **Expect:** Its separate metadata attribute contains version entries for the child and its lifting module.
- **Why:** Removing incompatible backend construction metadata must not remove PyTorch's recursive version tracking.

### B02n — test_standalone_operator_retains_native_construction_metadata

This test aims to verify that a standalone operator still saves native construction metadata.

Method: `BackboneTests.test_standalone_operator_retains_native_construction_metadata`.

- **Given:** An operator with two input channels and positional_embedding=None.
- **When:** Save its state directly rather than through a parent module.
- **Expect:** The backend metadata dictionary records those constructor arguments.
- **Why:** Supporting nested checkpoints must preserve the standalone native checkpoint convention.

### B03a — test_forward_requires_a_pytorch_tensor

This test aims to verify that model forward rejects non-tensor input.

Method: `BackboneTests.test_forward_requires_a_pytorch_tensor`.

- **Given:** Input supplied as a nested list or None.
- **When:** Call the model.
- **Expect:** TypeError states that a PyTorch tensor is required.
- **Why:** Array conversion and data adaptation belong outside the model boundary.

### B03b — test_forward_requires_batch_channel_height_width_rank

This test aims to verify that model forward rejects tensors without four axes.

Method: `BackboneTests.test_forward_requires_batch_channel_height_width_rank`.

- **Given:** Tensors with zero, three or five dimensions.
- **When:** Call the model.
- **Expect:** ValueError states the required batch/channel/height/width shape.
- **Why:** Unmarked axes must not be interpreted as scientific channels or spatial dimensions.

### B03c — test_forward_requires_float32_values

This test aims to verify that model forward rejects unverified input dtypes.

Method: `BackboneTests.test_forward_requires_float32_values`.

- **Given:** BCHW inputs with float64, float16, bfloat16, integer, boolean or complex values.
- **When:** Call the model.
- **Expect:** TypeError requires float32 instead of silently changing precision.
- **Why:** The native full-precision FFT path currently computes with complex64.

### B03d — test_forward_rejects_each_empty_dimension

This test aims to verify that model forward rejects empty tensor dimensions.

Method: `BackboneTests.test_forward_rejects_each_empty_dimension`.

- **Given:** A BCHW tensor with one axis set to length zero.
- **When:** Call the model for each axis.
- **Expect:** ValueError reports that dimensions must be nonempty.
- **Why:** Empty batches, fields and spatial grids have no defined result in this contract.

### B03e — test_forward_requires_the_declared_input_channel_count

This test aims to verify that model forward rejects a different input channel count.

Method: `BackboneTests.test_forward_requires_the_declared_input_channel_count`.

- **Given:** A model with in_channels=2 and a tensor containing three channels.
- **When:** Call the model.
- **Expect:** ValueError reports that two channels are required.
- **Why:** Channel packing must be explicit rather than guessed inside a spectral layer.

### B03f — test_forward_rejects_odd_heights

This test aims to verify that model forward rejects odd grid heights.

Method: `BackboneTests.test_forward_rejects_odd_heights`.

- **Given:** Float32 BCHW inputs with heights one, five and seven.
- **When:** Call the model.
- **Expect:** ValueError explains that height must be even.
- **Why:** The pinned backend's inverse Fourier shift is incorrect for odd heights.

### B03g — test_forward_preserves_spatial_shape_when_width_is_odd

This test aims to verify that model forward accepts odd widths without resizing.

Method: `BackboneTests.test_forward_preserves_spatial_shape_when_width_is_odd`.

- **Given:** A two-channel input with shape (2, 2, 8, 7) and out_channels=3.
- **When:** Call the model.
- **Expect:** A finite float32 output with shape (2, 3, 8, 7).
- **Why:** The odd-height restriction must not unnecessarily exclude odd real-FFT widths.

### B03h — test_forward_rejects_extra_keywords_including_resizing

This test aims to verify that model forward rejects unsupported keyword arguments.

Method: `BackboneTests.test_forward_rejects_extra_keywords_including_resizing`.

- **Given:** An extra output_shape or output_features keyword.
- **When:** Call the model with that keyword.
- **Expect:** TypeError names the unsupported argument.
- **Why:** The verified public operation returns one tensor on the original spatial grid.

### B03i — test_partial_layer_configuration_reaches_the_native_backbone

This test aims to verify that a partial convolution factory retains its configuration.

Method: `BackboneTests.test_partial_layer_configuration_reaches_the_native_backbone`.

- **Given:** A functools.partial factory constructing native SpectralConv layers without bias.
- **When:** Build wrapper/native models with that factory from the same seed and evaluate them.
- **Expect:** All wrapper spectral biases are absent and predictions equal the native oracle.
- **Why:** Future reusable spectral layers need a configuration seam that does not reset options.

### B03j — test_each_block_constructs_an_independent_plugin_instance

This test aims to verify that the layer factory constructs a separate module per block.

Method: `BackboneTests.test_each_block_constructs_an_independent_plugin_instance`.

- **Given:** A convolution factory that records each native SpectralConv it constructs.
- **When:** Build a three-block operator.
- **Expect:** Its three convolution objects are the three distinct recorded instances.
- **Why:** Reusing one module would unintentionally tie parameters between operator blocks.

### B03k — test_plugin_construction_errors_propagate_unchanged

This test aims to verify that build_operator propagates a layer factory's exception.

Method: `BackboneTests.test_plugin_construction_errors_propagate_unchanged`.

- **Given:** A deliberately failing convolution factory with a specific RuntimeError object.
- **When:** Build the operator.
- **Expect:** That same exception reaches the caller.
- **Why:** Plugin programming failures must not be hidden by a fallback Fourier implementation.

### B03l — test_plugin_forward_and_transform_are_used_by_the_backbone

This test aims to verify that the backbone calls the convolution plugin's two operations.

Method: `BackboneTests.test_plugin_forward_and_transform_are_used_by_the_backbone`.

- **Given:** A native SpectralConv subclass recording forward and transform calls.
- **When:** Evaluate a two-block operator using that subclass.
- **Expect:** Each plugin receives a forward call and at least one transform call.
- **Why:** Replacement layers must participate in both spectral computation and skip alignment.

### B03m — test_smallest_accepted_configuration_produces_a_finite_field

This test aims to verify that the smallest accepted operator and grid can run.

Method: `BackboneTests.test_smallest_accepted_configuration_produces_a_finite_field`.

- **Given:** One input/output channel, two hidden channels, one layer, modes (1, 1), and a float32 input with shape (1, 1, 2, 1).
- **When:** Construct and evaluate the operator.
- **Expect:** A finite float32 tensor with the same shape as the input.
- **Why:** Accepted lower bounds must avoid an empty channel MLP or an unusable spatial grid.

## test_benchmark.py

### BM01a — test_example_expands_every_case_model_history_fold_combination

This test aims to verify that expand_benchmark produces the complete declared comparison matrix.

Method: `BenchmarkExpansionTests.test_example_expands_every_case_model_history_fold_combination`.

- **Given:** The checked-in example names fifteen cases, four models, two histories and five folds.
- **When:** Expand its configurations without executing a fit.
- **Expect:** All 600 case/model/history/fold combinations have distinct output directories.
- **Why:** Missing or duplicate runs would make the benchmark comparison incomplete or repeated.

### BM01b — test_example_preserves_common_simulation_budget

This test aims to verify that expand_benchmark applies the same configured generation budget to every case.

Method: `BenchmarkExpansionTests.test_example_preserves_common_simulation_budget`.

- **Given:** The checked-in example requests fifty trajectories, N=256, T=100 and dt=0.01.
- **When:** Inspect the generated source configuration for every expanded run.
- **Expect:** Every source retains those four exact settings.
- **Why:** Model comparisons must not silently use different population sizes, grids or observation schedules.

### BM01c — test_example_requests_five_seeded_group_folds

This test aims to verify that expand_benchmark requests the same five whole-trajectory folds for each fit.

Method: `BenchmarkExpansionTests.test_example_requests_five_seeded_group_folds`.

- **Given:** The checked-in benchmark uses fifty trajectories per case.
- **When:** Inspect each expanded split declaration.
- **Expect:** Every run requests group K-fold with five splits and seed 43.
- **Why:** The intended evaluation population must be determined before any trajectory is sliced.

### BM01d — test_models_and_histories_share_the_same_case_source_and_split

This test aims to verify that expand_benchmark gives all comparisons within a case identical scientific requests.

Method: `BenchmarkExpansionTests.test_models_and_histories_share_the_same_case_source_and_split`.

- **Given:** Eight model/history combinations across five folds per checked-in case.
- **When:** Compare their generated sources and split declarations within each case.
- **Expect:** Every comparison uses the same source parameters, generation seed and split seed.
- **Why:** Changing scientific populations between models would confound the intended model comparison.

### BM01e — test_scalar_cases_pack_one_channel_per_history_frame

This test aims to verify that expand_benchmark derives scalar model channel counts from history length.

Method: `BenchmarkExpansionTests.test_scalar_cases_pack_one_channel_per_history_frame`.

- **Given:** Every checked-in case except the two wave cases has one scientific channel.
- **When:** Inspect the derived parameters for histories one and five across all models.
- **Expect:** in_channels is one or five respectively, and out_channels is always one.
- **Why:** A scalar history must not be mistaken for simultaneous target channels.

### BM01f — test_wave_cases_keep_both_state_channels

This test aims to verify that expand_benchmark derives two-channel wave inputs and targets.

Method: `BenchmarkExpansionTests.test_wave_cases_keep_both_state_channels`.

- **Given:** Isotropic and anisotropic wave cases declare two state channels and histories one and five.
- **When:** Inspect all four model families' expanded channel parameters.
- **Expect:** Inputs contain two or ten channels, while each next-frame target retains two.
- **Why:** Dropping the second wave state would change the physical prediction task.

### BM01g — test_lagrangian_residuals_select_the_latest_history_frame

This test aims to verify that expand_benchmark selects the newest frame for LSNO and LFNO residuals.

Method: `BenchmarkExpansionTests.test_lagrangian_residuals_select_the_latest_history_frame`.

- **Given:** Scalar and two-channel wave histories packed oldest frame first.
- **When:** Inspect the derived residual_channels for histories one and five.
- **Expect:** Scalar residual indices are [0] or [4]; wave residual indices are [0,1] or [8,9].
- **Why:** Transporting the oldest frame as the residual would silently change window-to-next-frame prediction.

### BM01h — test_case_and_run_paths_resolve_relative_to_the_request

This test aims to verify that expand_benchmark places each comparison beneath its case beside the request.

Method: `BenchmarkExpansionTests.test_case_and_run_paths_resolve_relative_to_the_request`.

- **Given:** A temporary configuration requests output_dir bundles and one diffusion case.
- **When:** Expand its histories one and two.
- **Expect:** Shared data is at bundles/diffusion and runs are beneath that case's runs directory.
- **Why:** Launching from another working directory must not scatter an experiment's shared data and fits.

### BM01i — test_expansion_does_not_create_artifacts_or_probe_execution

This test aims to verify that expand_benchmark only reads its request before returning settings.

Method: `BenchmarkExpansionTests.test_expansion_does_not_create_artifacts_or_probe_execution`.

- **Given:** A temporary request and model construction, hardware resolution and generation patched to fail if invoked.
- **When:** Expand the benchmark matrix.
- **Expect:** Expansion succeeds and the request remains the only file or directory in the temporary root.
- **Why:** Inspecting the matrix must not start expensive simulation, allocate a model or require available GPUs.

### BM01j — test_expanded_run_settings_do_not_share_mutable_containers

This test aims to verify that expand_benchmark returns independently owned settings for each fit.

Method: `BenchmarkExpansionTests.test_expanded_run_settings_do_not_share_mutable_containers`.

- **Given:** Two expanded histories sharing the same declared diffusion source and FNO modes.
- **When:** Change the first run's source grid, model mode list and split seed.
- **Expect:** The second run remains exactly equal to its original deep copy.
- **Why:** Adjusting one experiment must not silently modify another model's data or architecture.

### BM01k — test_case_filter_keeps_only_requested_cases

This test aims to verify that expand_benchmark limits the matrix to explicitly selected case names.

Method: `BenchmarkExpansionTests.test_case_filter_keeps_only_requested_cases`.

- **Given:** The checked-in fifteen-case example and a filter for wave_isotropic and turbulence.
- **When:** Expand the filtered benchmark.
- **Expect:** Eighty runs cover those two cases with every model, history and fold.
- **Why:** A targeted run must neither launch unselected simulations nor omit selected comparisons.

### BM01l — test_unknown_or_empty_case_selection_is_rejected

This test aims to verify that expand_benchmark refuses a filter that cannot name a nonempty known case set.

Method: `BenchmarkExpansionTests.test_unknown_or_empty_case_selection_is_rejected`.

- **Given:** An empty case filter or the unknown name missing_case.
- **When:** Filter the checked-in benchmark.
- **Expect:** ValueError identifies the requirement to select known case names.
- **Why:** A spelling mistake or empty selection must not report a successful benchmark with no fits.

### BM01ag — test_array_indices_select_the_named_cases_in_campaign_order

This test aims to verify that expand_benchmark maps every array index to one complete case.

Method: `BenchmarkExpansionTests.test_array_indices_select_the_named_cases_in_campaign_order`.

- **Given:** Fifteen priority-ordered cases starting with turbulence and ending with anisotropic-ridge advection.
- **When:** Expand each zero-based index independently.
- **Expect:** Each index reproduces exactly the forty fits for its named case in the full campaign.
- **Why:** An off-by-one index could run a different problem or duplicate a neighbouring array task.

### BM01ah — test_invalid_array_indices_are_rejected

This test aims to verify that expand_benchmark refuses invalid numeric case selections.

Method: `BenchmarkExpansionTests.test_invalid_array_indices_are_rejected`.

- **Given:** Negative, out-of-range, boolean or fractional indices, or both a name and an index.
- **When:** Expand the checked-in benchmark with each selection.
- **Expect:** Every invalid selection raises an error before preparing cases.
- **Why:** A malformed array assignment must not silently train a different case.

### BM01ai — test_example_assigns_campaign_batch_size_and_patience_to_every_fit

This test aims to verify that expand_benchmark preserves the all-problems training budget.

Method: `BenchmarkExpansionTests.test_example_assigns_campaign_batch_size_and_patience_to_every_fit`.

- **Given:** The example requests batches of 32 per rank and early-stopping patience 30.
- **When:** Inspect the expanded loader and stopping settings.
- **Expect:** Every fit uses those two settings.
- **Why:** Losing either setting would change the optimizer batch or the allowed training duration.

### BM01m — test_case_names_cannot_escape_the_experiment_directory

This test aims to verify that expand_benchmark rejects case names unsuitable as safe directory components.

Method: `BenchmarkExpansionTests.test_case_names_cannot_escape_the_experiment_directory`.

- **Given:** Names ../outside, a/b, Upper, space name, a.b or an empty string.
- **When:** Expand each otherwise valid request.
- **Expect:** ValueError naming case.name.
- **Why:** A scientific case label must not select an unintended path or ambiguous directory name.

### BM01n — test_duplicate_case_names_are_rejected

This test aims to verify that expand_benchmark refuses two cases targeting the same directory.

Method: `BenchmarkExpansionTests.test_duplicate_case_names_are_rejected`.

- **Given:** Two diffusion declarations both named diffusion.
- **When:** Expand the benchmark.
- **Expect:** ValueError states that case names must be unique.
- **Why:** Independent scientific cases must not overwrite or reuse each other's preparation by accident.

### BM01o — test_duplicate_histories_are_rejected

This test aims to verify that expand_benchmark refuses repeated history lengths.

Method: `BenchmarkExpansionTests.test_duplicate_histories_are_rejected`.

- **Given:** Histories [1,1] in an otherwise valid benchmark.
- **When:** Expand the request.
- **Expect:** ValueError states that histories must be unique.
- **Why:** Duplicate histories would target the same model-run directory twice.

### BM01p — test_history_must_leave_a_target_frame

This test aims to verify that expand_benchmark rejects histories that consume all saved frames.

Method: `BenchmarkExpansionTests.test_history_must_leave_a_target_frame`.

- **Given:** Four saved frames and a history of four or five frames.
- **When:** Expand each request.
- **Expect:** ValueError states that every history must be smaller than T.
- **Why:** Every requested prediction requires a later target after its complete input history.

### BM01q — test_history_requires_a_positive_integer

This test aims to verify that expand_benchmark rejects nonpositive history counts.

Method: `BenchmarkExpansionTests.test_history_requires_a_positive_integer`.

- **Given:** A history of zero or minus one.
- **When:** Expand each request.
- **Expect:** ValueError identifies history.
- **Why:** A next-frame model must observe at least one complete input frame.

### BM01r — test_history_rejects_boolean_and_fractional_counts

This test aims to verify that expand_benchmark does not coerce history types into integer counts.

Method: `BenchmarkExpansionTests.test_history_rejects_boolean_and_fractional_counts`.

- **Given:** A history of True, 1.0 or the string 1.
- **When:** Expand each request.
- **Expect:** TypeError identifies history.
- **Why:** Ambiguous numeric declarations must not silently select different windows.

### BM01s — test_derived_model_parameters_cannot_be_overridden

This test aims to verify that expand_benchmark owns the model parameters determined by scientific fields.

Method: `BenchmarkExpansionTests.test_derived_model_parameters_cannot_be_overridden`.

- **Given:** A model attempts to set in_channels, out_channels, size or residual_channels.
- **When:** Expand each request.
- **Expect:** ValueError names the attempted derived parameter.
- **Why:** Manual overrides must not contradict history packing, target channels or the common grid.

### BM01t — test_case_parameters_cannot_override_common_numerics

This test aims to verify that expand_benchmark rejects case-local replacements for shared numerical settings.

Method: `BenchmarkExpansionTests.test_case_parameters_cannot_override_common_numerics`.

- **Given:** A case repeats N, T or dt already present in the common data parameters.
- **When:** Expand each request, even when the repeated value is equal.
- **Expect:** ValueError identifies a common-parameter override.
- **Why:** A shared grid and observation contract must have one unambiguous declaration.

### BM01u — test_unknown_structural_settings_are_rejected

This test aims to verify that expand_benchmark rejects misspelled structural settings.

Method: `BenchmarkExpansionTests.test_unknown_structural_settings_are_rejected`.

- **Given:** An invented_option key in the benchmark root, data, case or trainer object.
- **When:** Expand each otherwise valid request.
- **Expect:** ValueError names invented_option.
- **Why:** Unknown settings must not be silently ignored while a different experiment runs.

### BM01v — test_unknown_model_names_are_rejected

This test aims to verify that expand_benchmark refuses unsupported model families.

Method: `BenchmarkExpansionTests.test_unknown_model_names_are_rejected`.

- **Given:** A models entry named unknown_model.
- **When:** Expand the request.
- **Expect:** ValueError identifies model.name.
- **Why:** A mistyped family must not silently become another operator architecture.

### BM01w — test_no_trajectory_role_can_be_empty

This test aims to verify that expand_benchmark refuses a split with an empty scientific role.

Method: `BenchmarkExpansionTests.test_no_trajectory_role_can_be_empty`.

- **Given:** Zero validation groups, zero test groups or twenty records all assigned to validation and test.
- **When:** Expand each single-holdout request.
- **Expect:** ValueError before any preparation is generated.
- **Why:** Training and both held-out roles must each own whole trajectories.

### BM01x — test_repeated_holdout_requires_one_repeat

This test aims to verify that expand_benchmark rejects a request for multiple repeated holdouts.

Method: `BenchmarkExpansionTests.test_repeated_holdout_requires_one_repeat`.

- **Given:** A repeated holdout with two repeats.
- **When:** Expand the benchmark request.
- **Expect:** ValueError requires repeated_holdout with n_repeats=1.
- **Why:** Repeated holdout benchmarks support a single assignment per case.

### BM01af — test_group_kfold_requires_enough_trajectories

This test aims to verify that expand_benchmark rejects more group folds than generated trajectories.

Method: `BenchmarkExpansionTests.test_group_kfold_requires_enough_trajectories`.

- **Given:** A six-fold request for five trajectories.
- **When:** Expand the benchmark request.
- **Expect:** A ValueError identifying n_splits.
- **Why:** Every fold needs a trajectory to validate and test.

### BM01y — test_four_ranks_are_rejected_for_the_checked_in_validation_pairs

This test aims to verify that expand_benchmark rejects four-rank validation that would repeat examples.

Method: `BenchmarkExpansionTests.test_four_ranks_are_rejected_for_the_checked_in_validation_pairs`.

- **Given:** The checked-in fifty-trajectory request, ten validation trajectories and histories one and five.
- **When:** Request four GPU workers per node and expand the benchmark.
- **Expect:** ValueError identifies validation pair divisibility because 990 and 950 pairs do not divide by four.
- **Why:** Distributed sampler padding would bias checkpoint selection through repeated validation samples.

### BM01z — test_two_explicit_devices_are_accepted_for_all_example_histories

This test aims to verify that expand_benchmark accepts two explicitly selected devices without hardware probing.

Method: `BenchmarkExpansionTests.test_two_explicit_devices_are_accepted_for_all_example_histories`.

- **Given:** The checked-in example uses GPU indices [0,2], producing world size two.
- **When:** Expand the benchmark with hardware resolution patched to fail if called.
- **Expect:** All 600 runs retain [0,2], since both 990 and 950 validation pairs divide evenly.
- **Why:** Explicit visible-device selection must be supported while matrix inspection remains hardware independent.

### BM01aa — test_time_spacing_must_be_positive_and_finite

This test aims to verify that expand_benchmark refuses unusable common observation spacings.

Method: `BenchmarkExpansionTests.test_time_spacing_must_be_positive_and_finite`.

- **Given:** Common dt is zero, negative, NaN or positive infinity.
- **When:** Read and expand each JSON request.
- **Expect:** ValueError before a simulation is prepared.
- **Why:** Nonpositive or nonfinite observation intervals cannot define valid next-frame prediction times.

### BM01ac — test_time_spacing_does_not_coerce_booleans_or_strings

This test aims to verify that expand_benchmark rejects nonnumeric observation spacings.

Method: `BenchmarkExpansionTests.test_time_spacing_does_not_coerce_booleans_or_strings`.

- **Given:** Common dt is True, False or the string 0.01.
- **When:** Read and expand each otherwise valid request.
- **Expect:** TypeError identifies dt before any scientific preparation is created.
- **Why:** Boolean and string settings must not silently change the physical next-frame interval.

### BM01ab — test_checked_in_recipes_validate_and_sample_before_solver_execution

This test aims to verify that every checked-in benchmark recipe reaches real Datum sampling with valid parameters.

Method: `BenchmarkExpansionTests.test_checked_in_recipes_validate_and_sample_before_solver_execution`.

- **Given:** The fifteen expanded source recipes at N=256 and T=100, with numerical execution replaced by a first-job inspector.
- **When:** Dispatch each source through Datum and consume its first sampled initial-condition job without calling its solver.
- **Expect:** Every recipe supplies one initial-condition job, 100 times spaced by 0.01 and its declared one or two channels.
- **Why:** Structural benchmark parsing alone cannot detect unsupported numerical keywords or invalid sampler settings; this check does not attest solver accuracy.

### BM01ad — test_checked_in_models_construct_at_the_requested_grid

This test aims to verify that every distinct checked-in model configuration constructs at its requested spatial scale.

Method: `BenchmarkExpansionTests.test_checked_in_models_construct_at_the_requested_grid`.

- **Given:** The example's four model families, one- or two-channel fields, histories one and five, and 256-by-256 fixed grids.
- **When:** Construct each of the sixteen distinct models on CPU, releasing it before constructing the next without evaluating any fields.
- **Expect:** Every constructor returns a PyTorch module with the requested input and output channel counts.
- **Why:** Signature validation cannot establish that numerical builder settings and declared shearlet banks work at the actual requested scale; this checks construction, not forward accuracy or training capacity.

### BM01ae — test_example_pins_the_same_shear_schedule_for_sno_and_lsno

This test aims to verify that the benchmark explicitly fixes the same shearlet schedule for SNO and LSNO.

Method: `BenchmarkExpansionTests.test_example_pins_the_same_shear_schedule_for_sno_and_lsno`.

- **Given:** The checked-in 256-by-256 benchmark with both SNO and LSNO across fifteen cases and histories one and five.
- **When:** Expand its model configurations without constructing their banks.
- **Expect:** Every SNO and LSNO run contains the explicit list [1,1,2,2,4,4,8] for shears.
- **Why:** The experiment must retain its declared directional resolution even if package defaults change later.

### BM02a — test_preparation_is_generated_once_per_case

This test aims to verify that prepare_benchmark generates shared scientific data once for multiple history comparisons.

Method: `BenchmarkPreparationTests.test_preparation_is_generated_once_per_case`.

- **Given:** Two FNO histories of one fifty-trajectory diffusion case with no saved preparation.
- **When:** Prepare both runs with a counting wrapper around real generation.
- **Expect:** Exactly one generation call targets the case directory.
- **Why:** Comparisons must reuse one generated scientific population instead of independently simulating each fit.

### BM02b — test_prepared_holdout_has_disjoint_thirty_ten_ten_groups

This test aims to verify that prepare_benchmark saves the intended disjoint whole-trajectory assignment.

Method: `BenchmarkPreparationTests.test_prepared_holdout_has_disjoint_thirty_ten_ten_groups`.

- **Given:** Fifty generated diffusion trajectories and a fixed holdout requesting ten validation and ten test groups.
- **When:** Prepare the case and load its authoritative Datum memberships.
- **Expect:** Train, validation and test contain 30, 10 and 10 unique groups with no shared group or record ID.
- **Why:** Correct requested counts alone do not establish the persisted separation used by every model.

### BM02c — test_published_run_paths_are_relative_to_the_shared_case

This test aims to verify that prepare_benchmark publishes portable paths for every fit sharing a case.

Method: `BenchmarkPreparationTests.test_published_run_paths_are_relative_to_the_shared_case`.

- **Given:** Two history runs beneath one case's runs directory.
- **When:** Prepare the case and inspect each run's config.json.
- **Expect:** output_dir is '.', data.path is '../..', and both resolve to the actual run and case locations.
- **Why:** Moving the complete problem directory must preserve every fit's connection to its shared arrays and folds.

### BM02j — test_published_group_folds_share_one_rotating_partition

This test aims to verify that prepare_benchmark publishes each fit against its assigned shared fold.

Method: `BenchmarkPreparationTests.test_published_group_folds_share_one_rotating_partition`.

- **Given:** Fifty diffusion trajectories, five folds and two input histories.
- **When:** Prepare the case and read every fit's published configuration and its saved fold.
- **Expect:** Both histories use the same five disjoint 30/10/10 splits, with each trajectory validated and tested once.
- **Why:** Reusing fold zero for later fits would silently repeat the same validation population.

### BM02d — test_matching_preparation_and_configs_are_reused_without_writes

This test aims to verify that prepare_benchmark reuses identical scientific artifacts and run settings unchanged.

Method: `BenchmarkPreparationTests.test_matching_preparation_and_configs_are_reused_without_writes`.

- **Given:** An already prepared case and a generation function patched to raise if invoked.
- **When:** Prepare the same expanded runs again.
- **Expect:** No generation and exactly identical bytes for every scientific and configuration file.
- **Why:** Inspecting or scheduling existing comparisons must not redraw folds or replace their recorded inputs.

### BM02e — test_changed_source_is_rejected_without_overwrite

This test aims to verify that prepare_benchmark refuses a source that differs from saved scientific data.

Method: `BenchmarkPreparationTests.test_changed_source_is_rejected_without_overwrite`.

- **Given:** A prepared generation seed of 31 and otherwise identical run requests changed to seed 32.
- **When:** Prepare the changed requests.
- **Expect:** A source mismatch error and unchanged preparation/configuration bytes.
- **Why:** The same case directory must not silently substitute another initial-condition population.

### BM02f — test_changed_split_is_rejected_without_overwrite

This test aims to verify that prepare_benchmark refuses changed split settings for an existing case.

Method: `BenchmarkPreparationTests.test_changed_split_is_rejected_without_overwrite`.

- **Given:** A saved split seed of 43 and otherwise identical run requests changed to seed 44.
- **When:** Prepare the changed requests.
- **Expect:** A split mismatch error and unchanged scientific and configuration files.
- **Why:** Saved memberships must remain authoritative across model comparisons.

### BM02g — test_changed_run_settings_are_rejected_without_overwrite

This test aims to verify that prepare_benchmark refuses to replace an existing fit's different configuration.

Method: `BenchmarkPreparationTests.test_changed_run_settings_are_rejected_without_overwrite`.

- **Given:** Published run settings with the default optimizer and a later request changing the first fit's learning rate.
- **When:** Prepare the modified run matrix against the same scientific data.
- **Expect:** An existing-configuration error and exactly unchanged saved file bytes.
- **Why:** An experiment directory must not silently change its training meaning between preparation and execution.

### BM02h — test_corrupt_arrays_are_rejected_without_regeneration

This test aims to verify that prepare_benchmark detects corrupted saved scientific arrays before reuse.

Method: `BenchmarkPreparationTests.test_corrupt_arrays_are_rejected_without_regeneration`.

- **Given:** A prepared case with one NumPy byte changed and generation patched to raise if invoked.
- **When:** Prepare the same run matrix again.
- **Expect:** An array-checksum error and no change to the corrupted preparation or published configurations.
- **Why:** Integrity failures must not be concealed by silently generating a replacement scientific population.

### BM02i — test_every_run_in_one_call_must_match_its_shared_preparation

This test aims to verify that prepare_benchmark checks later runs against the same case's saved source.

Method: `BenchmarkPreparationTests.test_every_run_in_one_call_must_match_its_shared_preparation`.

- **Given:** Two histories share one case directory, but the second run requests generation seed 32 instead of 31.
- **When:** Prepare both requests together with no existing scientific data.
- **Expect:** A source mismatch error before the second run's config.json is published.
- **Why:** Preparing one case once must not bypass scientific-request checks for later fits that reuse its directory.

## test_benchmark_run.py

### BM03a — test_every_model_and_history_completes_for_scalar_and_wave_fields

This test aims to verify that train_benchmark_run fits all four models with one and five input frames.

Method: `SharedBenchmarkFits.test_every_model_and_history_completes_for_scalar_and_wave_fields`.

- **Given:** Six 8-by-8 diffusion records and six two-channel wave records, each containing six frames.
- **When:** Train FNO, SNO, LFNO and LSNO for one epoch with histories one and five.
- **Expect:** All sixteen run folders contain a completed result and existing best and last checkpoints.
- **Why:** Constructor compatibility alone cannot establish that each packed field reaches a real training step.

### BM03b — test_each_fit_updates_learned_parameters

This test aims to verify that train_benchmark_run changes a learned parameter in every model/history fit.

Method: `SharedBenchmarkFits.test_each_fit_updates_learned_parameters`.

- **Given:** Independently initialized models with the same seed as each of the sixteen runs.
- **When:** Compare their trainable tensors with the last checkpoints after one epoch.
- **Expect:** Every run has at least one changed trainable tensor.
- **Why:** A successfully written checkpoint could otherwise contain an entirely untrained model.

### BM03c — test_generation_occurs_once_per_problem

This test aims to verify that prepare_benchmark generates each problem only once for its eight fits.

Method: `SharedBenchmarkFits.test_generation_occurs_once_per_problem`.

- **Given:** Two missing problem preparations and sixteen requested model/history runs.
- **When:** Prepare both experiments with a counting wrapper around real Datum generation.
- **Expect:** Exactly two calls generate scientific preparations.
- **Why:** Repeated generation would waste simulation work and jeopardize a shared comparison population.

### BM03d — test_run_folders_do_not_duplicate_scientific_arrays

This test aims to verify that prepare_benchmark stores each problem's arrays outside the model run folders.

Method: `SharedBenchmarkFits.test_run_folders_do_not_duplicate_scientific_arrays`.

- **Given:** Six saved trajectories per problem shared by eight trained runs.
- **When:** Inspect the saved preparation and all model run directories.
- **Expect:** Each preparation loads six records and no run contains its own data directory or NumPy file.
- **Why:** Sharing trajectory files should save disk space across model and history comparisons.

### BM03e — test_all_models_record_the_same_authoritative_fold

This test aims to verify that train_benchmark_run records Datum's saved roles unchanged for every comparison.

Method: `SharedBenchmarkFits.test_all_models_record_the_same_authoritative_fold`.

- **Given:** One saved holdout for each of the two problem experiments.
- **When:** Compare each trained model's recorded memberships with load_prepared.
- **Expect:** Train, validation and test record/group identities equal the saved fold exactly.
- **Why:** Different model or history choices must not trigger different scientific partitions.

### BM03f — test_sliced_training_and_validation_samples_keep_their_roles

This test aims to verify that shared benchmark fits slice windows only from their own saved roles.

Method: `SharedBenchmarkFits.test_sliced_training_and_validation_samples_keep_their_roles`.

- **Given:** Whole-trajectory train, validation and test groups and histories one and five.
- **When:** Inspect every recorded training and validation sample's scientific group.
- **Expect:** Sample groups equal their saved role groups and never intersect the other roles.
- **Why:** Overlapping windows are safe only when all windows from each scientific trajectory stay together.

### BM03g — test_saved_pair_counts_follow_the_history_length

This test aims to verify that train_benchmark_run uses every admissible next-frame window in a saved role.

Method: `SharedBenchmarkFits.test_saved_pair_counts_follow_the_history_length`.

- **Given:** Two training and two validation trajectories with six frames each.
- **When:** Fit with history one and with history five.
- **Expect:** Each role supplies ten pairs for history one and two pairs for history five.
- **Why:** An off-by-one window boundary changes the intended training population.

### BM03h — test_each_fit_saves_its_observed_losses

This test aims to verify that train_benchmark_run saves separate finite train and validation losses for every fit.

Method: `SharedBenchmarkFits.test_each_fit_saves_its_observed_losses`.

- **Given:** Sixteen completed one-epoch fits sharing two preparations.
- **When:** Read each run's metrics CSV and completion score.
- **Expect:** A finite training loss and a validation loss equal to that run's best-checkpoint score.
- **Why:** Comparisons require metrics attributable to the individual model and history.

### BM03i — test_each_fit_saves_a_loss_plot

This test aims to verify that train_benchmark_run renders the loss plot named by each completed result.

Method: `SharedBenchmarkFits.test_each_fit_saves_a_loss_plot`.

- **Given:** Sixteen completed fits with saved metric observations.
- **When:** Read the loss_plot artifact named by each result.json.
- **Expect:** Every file has a PNG signature and nonempty image content.
- **Why:** The requested experiment folders must contain immediately inspectable training curves.

### BM03j — test_moving_a_problem_preserves_checkpoint_predictions

This test aims to verify that a shared benchmark model and its data remain usable after moving the problem folder.

Method: `SharedBenchmarkFits.test_moving_a_problem_preserves_checkpoint_predictions`.

- **Given:** A trained five-frame LSNO on two-channel wave data.
- **When:** Copy its whole problem directory, resolve the portable run settings and reload the best checkpoint in both locations.
- **Expect:** Both models predict exactly equal tensors on the corresponding saved validation window.
- **Why:** Shared-data paths must refer to the containing experiment rather than the original machine location.

### BM03k — test_completed_fit_cannot_be_overwritten

This test aims to verify that train_benchmark_run refuses a second fit in an already used run directory.

Method: `SharedBenchmarkFits.test_completed_fit_cannot_be_overwritten`.

- **Given:** A completed FNO fit and byte snapshots of every saved artifact.
- **When:** Invoke the same published run configuration again.
- **Expect:** FileExistsError and unchanged saved bytes.
- **Why:** Repeating a launch must not silently replace a model or mix training histories.

### BM04a — test_coordinator_launches_only_explicit_worker_commands

This test aims to verify that run_benchmark launches each fit with an explicit worker configuration.

Method: `BenchmarkLaunchTests.test_coordinator_launches_only_explicit_worker_commands`.

- **Given:** One tiny problem, one FNO and two histories, with child execution replaced by a command recorder.
- **When:** Run the coordinator through real shared-data preparation.
- **Expect:** Two sequential checked subprocess calls, each naming its own config.json and --worker.
- **Why:** Lightning's child re-execution must enter one fit instead of recursively launching the complete benchmark.

### BM04b — test_child_failure_stops_further_fits

This test aims to verify that run_benchmark stops launching fits after a child fails.

Method: `BenchmarkLaunchTests.test_child_failure_stops_further_fits`.

- **Given:** Two requested histories and a child process that raises CalledProcessError on the first fit.
- **When:** Run the benchmark coordinator.
- **Expect:** The error propagates and only one child launch is attempted.
- **Why:** A failed experiment must not be silently treated as a completed comparison.

### BM04c — test_prepare_only_publishes_configs_without_fitting

This test aims to verify that run_benchmark prepare_only creates reusable data and run settings without starting training.

Method: `BenchmarkLaunchTests.test_prepare_only_publishes_configs_without_fitting`.

- **Given:** A tiny two-history benchmark and child execution configured to fail if called.
- **When:** Invoke run_benchmark with prepare_only=True.
- **Expect:** Both config files and the shared preparation exist, but no request or result files exist.
- **Why:** External schedulers need a separate preparation step before launching distributed model jobs.

### BM04d — test_rank_environment_cannot_launch_the_coordinator

This test aims to verify that run_benchmark refuses to run the coordinator inside an external worker.

Method: `BenchmarkLaunchTests.test_rank_environment_cannot_launch_the_coordinator`.

- **Given:** RANK=0 in the environment and a new benchmark destination.
- **When:** Invoke run_benchmark rather than the single-run worker.
- **Expect:** A clear worker-launch error and no output directory.
- **Why:** Several external ranks must not race to generate data or launch the same comparison matrix.

### BM04e — test_multi_node_coordinator_requires_separate_preparation

This test aims to verify that run_benchmark refuses to invent remote workers for a multi-node fit.

Method: `BenchmarkLaunchTests.test_multi_node_coordinator_requires_separate_preparation`.

- **Given:** num_nodes=2 and no external launch environment.
- **When:** Request ordinary coordinator training.
- **Expect:** An error instructing prepare-only followed by an external worker launch, before data creation.
- **Why:** A local subprocess cannot allocate or start processes on a second machine.

### BM04f — test_cli_dry_run_has_no_generation_side_effect

This test aims to verify that the benchmark CLI dry-run prints its matrix without creating experiments.

Method: `BenchmarkLaunchTests.test_cli_dry_run_has_no_generation_side_effect`.

- **Given:** A new two-case, two-history CPU benchmark configuration and a shared output root.
- **When:** Run the actual module with --dry-run for case index one in a child process.
- **Expect:** JSON contains both wave runs beneath the shared root without creating any experiment directory.
- **Why:** Users need to inspect a large launch safely before paying simulation or training costs.

### BM04i — test_array_tasks_publish_and_launch_only_their_selected_case

This test aims to verify that the coordinator isolates array tasks beneath a shared output root.

Method: `BenchmarkLaunchTests.test_array_tasks_publish_and_launch_only_their_selected_case`.

- **Given:** A diffusion case and a wave case with two histories per case.
- **When:** Use the CLI to prepare index zero, then launch index one with a recording worker.
- **Expect:** Each task publishes its own named case, and the two worker commands point to the wave fits.
- **Why:** Array tasks sharing a filesystem must not launch another task's fits or replace its data.

### BM04g — test_local_ddp_coordinator_finishes_both_histories_once

This test aims to verify that the benchmark coordinator trains both histories with two real CPU ranks.

Method: `BenchmarkLaunchTests.test_local_ddp_coordinator_finishes_both_histories_once`.

- **Given:** Six diffusion trajectories, histories one and five, and two Lightning CPU workers per fit.
- **When:** Run the actual coordinator CLI with counted preparation and plotting operations.
- **Expect:** One preparation, two completed distributed fits and one rank-zero plot per fit.
- **Why:** DDP child re-execution must neither regenerate data nor recursively rerun the matrix.

### BM04h — test_torchrun_worker_uses_prepared_data_without_regeneration

This test aims to verify that a published benchmark run can train under an external torchrun launcher.

Method: `BenchmarkLaunchTests.test_torchrun_worker_uses_prepared_data_without_regeneration`.

- **Given:** A prepared three-fold diffusion experiment with five-frame FNO inputs and two CPU devices.
- **When:** Launch the fold-two configuration with torchrun and benchmark --worker.
- **Expect:** The two-rank fit records the saved fold-two memberships and uses the existing preparation.
- **Why:** Cluster scheduling requires the fit entry point to consume published shared data independently of the coordinator.

## test_evaluate.py

### EV01a — test_scores_saved_test_records_at_aligned_forecast_times

This test aims to verify that evaluate scores every held-out trajectory on the same forecast frames.

Method: `RolloutEvaluationTests.test_scores_saved_test_records_at_aligned_forecast_times`.

- **Given:** Four completed fits and eight untrained requests with histories one and two.
- **When:** Evaluate a three-step rollout for each completed fit.
- **Expect:** Each finished run scores just its saved test records at frames two through four with all four metrics.
- **Why:** Including train records or shifting forecast origins would confound comparisons.

### EV01b — test_saved_errors_match_recursive_checkpoint_predictions

This test aims to verify that evaluate measures the self-fed predictions of the selected saved checkpoint.

Method: `RolloutEvaluationTests.test_saved_errors_match_recursive_checkpoint_predictions`.

- **Given:** A trained one-history FNO and an original held-out diffusion trajectory.
- **When:** Independently step the saved model forward three times from the aligned initial frame.
- **Expect:** The recorded L2 errors match direct Euclidean norms at each forecast step.
- **Why:** Reading future ground truth or restoring the wrong parameters changes the measured rollout.

### EV01c — test_comparison_selects_by_validation_and_shares_an_independent_reference

This test aims to verify that evaluate compares the best family checkpoints against one unseen solution.

Method: `RolloutEvaluationTests.test_comparison_selects_by_validation_and_shares_an_independent_reference`.

- **Given:** The lowest validation scores belong to FNO on fold zero and SNO on fold one.
- **When:** Render the general comparison across the completed folds and histories.
- **Expect:** Both winning checkpoints are scored on one freshly seeded trajectory outside every original group.
- **Why:** Different folds' test populations are disjoint and can be training data for another winner.

### EV01d — test_common_fold_winners_reuse_a_saved_test_solution

This test aims to verify that evaluate uses a saved common test trajectory when both families share a fold.

Method: `RolloutEvaluationTests.test_common_fold_winners_reuse_a_saved_test_solution`.

- **Given:** A copied preparation with only the fold-zero FNO and SNO fits completed.
- **When:** Request a general comparison from that campaign.
- **Expect:** The common reference belongs to the saved fold-zero test records and groups.
- **Why:** The plot should use an existing held-out numerical solution whenever both winners share one.

### EV01e — test_all_finished_fits_and_comparison_publish_png_and_gif

This test aims to verify that evaluate publishes readable static and animated images for every fit and comparison.

Method: `RolloutEvaluationTests.test_all_finished_fits_and_comparison_publish_png_and_gif`.

- **Given:** Four finished fits of a scalar diffusion field and a three-step forecast.
- **When:** Open each individual and comparison artifact with Pillow.
- **Expect:** Each directory contains a readable PNG and a three-frame animated GIF.
- **Why:** An evaluation only written as metrics would omit the requested field and error comparisons.

### EV01f — test_api_and_cli_select_the_rollout_device

This test aims to verify that the evaluation API and CLI pass the selected device to each case.

Method: `EvaluationDeviceTests.test_api_and_cli_select_the_rollout_device`.

- **Given:** Simulated CUDA availability and automatic or explicit device requests.
- **When:** Invoke both entry points with a case worker that records its arguments.
- **Expect:** Automatic selection uses cuda:0 when available and cpu otherwise, and explicit requests take precedence.
- **Why:** A CPU default or an ignored override would put every rollout on the wrong device.

### EV01g — test_api_and_cli_evaluate_the_declared_case_index

This test aims to verify that rollout array indices follow the training recipe's case order.

Method: `EvaluationCaseTests.test_api_and_cli_evaluate_the_declared_case_index`.

- **Given:** Three cases declared out of alphabetical order with the middle case absent on disk.
- **When:** Evaluate index zero through the API and index two through the CLI.
- **Expect:** Each invocation dispatches its declared case to its own directory under the chosen output parent.
- **Why:** Directory discovery can change the mapping as array jobs finish.

### EV01h — test_index_requires_a_declared_and_available_case

This test aims to verify that invalid rollout selectors fail before scoring another case.

Method: `EvaluationCaseTests.test_index_requires_a_declared_and_available_case`.

- **Given:** A partial campaign and its three-case benchmark recipe.
- **When:** Request an invalid index, combine selectors, use a directory index, or select the missing case.
- **Expect:** Evaluation raises a selection or missing-data error before dispatching any case.
- **Why:** Silently falling back could score the wrong problem in an array job.

## test_execution_settings.py

### EX04a — test_defaults_keep_one_node_and_automatic_environment

This test aims to verify that load_experiment_config defaults to one node and automatic environment selection.

Method: `ExecutionSettingsTests.test_defaults_keep_one_node_and_automatic_environment`.

- **Given:** A JSON request specifying only max_epochs in its trainer section.
- **When:** Resolve the request.
- **Expect:** num_nodes is one and lightning_launcher is False.
- **Why:** Ordinary local runs should require no scheduler-specific configuration.

### EX04b — test_node_count_requires_positive_integer

This test aims to verify that load_experiment_config rejects nonpositive or noninteger node counts.

Method: `ExecutionSettingsTests.test_node_count_requires_positive_integer`.

- **Given:** num_nodes is zero, negative, Boolean, fractional or a string.
- **When:** Resolve each otherwise valid request.
- **Expect:** A TypeError or ValueError identifying num_nodes.
- **Why:** The requested number of distributed workers must be unambiguous.

### EX04c — test_launcher_override_requires_boolean

This test aims to verify that load_experiment_config accepts only a Boolean launcher override.

Method: `ExecutionSettingsTests.test_launcher_override_requires_boolean`.

- **Given:** lightning_launcher is zero, one, null, a string or a list.
- **When:** Resolve each request.
- **Expect:** A TypeError identifying lightning_launcher.
- **Why:** Truthy strings must not unexpectedly disable scheduler detection.

### EX04d — test_accepts_all_visible_gpu_request_without_probing_hardware

This test aims to verify that load_experiment_config preserves GPU devices=-1 without consulting CUDA.

Method: `ExecutionSettingsTests.test_accepts_all_visible_gpu_request_without_probing_hardware`.

- **Given:** A GPU request selecting all devices and CUDA probes that deliberately fail.
- **When:** Parse the JSON configuration.
- **Expect:** The request succeeds and retains devices=-1.
- **Why:** A configuration should be inspectable on a machine without its target GPUs.

### EX04e — test_accepts_ordered_gpu_indices

This test aims to verify that load_experiment_config preserves the requested GPU index order.

Method: `ExecutionSettingsTests.test_accepts_ordered_gpu_indices`.

- **Given:** A GPU request with devices=[3, 1].
- **When:** Resolve the configuration.
- **Expect:** devices remains [3, 1].
- **Why:** The first selected device determines the root GPU and must not be silently sorted.

### EX04f — test_cpu_rejects_gpu_style_device_selection

This test aims to verify that load_experiment_config rejects GPU selection syntax for CPU workers.

Method: `ExecutionSettingsTests.test_cpu_rejects_gpu_style_device_selection`.

- **Given:** CPU devices is -1 or a list of indices.
- **When:** Resolve each request.
- **Expect:** A TypeError or ValueError identifying devices.
- **Why:** CPU process counts have no meaning as visible CUDA indices.

### EX04g — test_gpu_selection_cannot_be_empty

This test aims to verify that load_experiment_config rejects an empty GPU selection.

Method: `ExecutionSettingsTests.test_gpu_selection_cannot_be_empty`.

- **Given:** A GPU request with devices=[].
- **When:** Resolve the configuration.
- **Expect:** A ValueError identifying devices.
- **Why:** A training process needs at least one selected device.

### EX04h — test_gpu_indices_cannot_repeat

This test aims to verify that load_experiment_config rejects repeated GPU indices.

Method: `ExecutionSettingsTests.test_gpu_indices_cannot_repeat`.

- **Given:** A GPU request with devices=[1, 1].
- **When:** Resolve the configuration.
- **Expect:** A ValueError identifying devices.
- **Why:** Two distributed ranks must not accidentally claim the same selected GPU.

### EX04i — test_gpu_indices_require_nonnegative_integers

This test aims to verify that load_experiment_config rejects invalid individual GPU indices.

Method: `ExecutionSettingsTests.test_gpu_indices_require_nonnegative_integers`.

- **Given:** A GPU list containing -1, True, 0.5, "0" or null.
- **When:** Resolve each request.
- **Expect:** A TypeError or ValueError identifying devices.
- **Why:** CUDA index selection must not coerce unrelated values into device numbers.

### EX04j — test_gpu_counts_reject_zero_and_other_negative_values

This test aims to verify that load_experiment_config reserves only -1 as the all-GPU sentinel.

Method: `ExecutionSettingsTests.test_gpu_counts_reject_zero_and_other_negative_values`.

- **Given:** A GPU request with devices equal to zero or -2.
- **When:** Resolve each request.
- **Expect:** A ValueError identifying devices.
- **Why:** Unsupported sentinels must not silently select a different number of workers.

### EX04k — test_node_count_selects_ddp_with_one_worker_per_node

This test aims to verify that trainer_options selects DDP for two nodes with one worker each.

Method: `ExecutionSettingsTests.test_node_count_selects_ddp_with_one_worker_per_node`.

- **Given:** CPU devices=1 and num_nodes=2.
- **When:** Resolve runtime Trainer options.
- **Expect:** num_nodes remains two and strategy is ddp.
- **Why:** Distributed work can span nodes even when each node has only one device.

### EX04l — test_single_worker_keeps_automatic_strategy

This test aims to verify that trainer_options leaves one CPU worker on the automatic strategy.

Method: `ExecutionSettingsTests.test_single_worker_keeps_automatic_strategy`.

- **Given:** One CPU device on one node without a launcher override.
- **When:** Resolve runtime Trainer options.
- **Expect:** strategy is auto.
- **Why:** A local training run should not initialize an unnecessary process group.

### EX04m — test_runtime_options_preserve_caller_configuration

This test aims to verify that trainer_options leaves the caller's request unchanged.

Method: `ExecutionSettingsTests.test_runtime_options_preserve_caller_configuration`.

- **Given:** Two CPU devices and an enabled Lightning launcher override.
- **When:** Resolve runtime Trainer options.
- **Expect:** The original request still equals an independent deep copy.
- **Why:** Saved configuration must retain user intent after runtime options are resolved.

### EX04n — test_runtime_options_retain_ordinary_training_controls

This test aims to verify that trainer_options forwards epochs, accumulation and clipping unchanged.

Method: `ExecutionSettingsTests.test_runtime_options_retain_ordinary_training_controls`.

- **Given:** Seven epochs, accumulation of three batches and clipping at 0.25.
- **When:** Resolve runtime Trainer options.
- **Expect:** Those controls retain their exact values and lightning_launcher is absent.
- **Why:** Resolving the launcher must not discard ordinary Trainer configuration.

### EX04o — test_all_gpu_sentinel_resolves_to_visible_count

This test aims to verify that trainer_options resolves devices=-1 to the number of visible CUDA devices.

Method: `ExecutionSettingsTests.test_all_gpu_sentinel_resolves_to_visible_count`.

- **Given:** A GPU request selecting all devices and CUDA reporting three visible GPUs.
- **When:** Resolve runtime Trainer options.
- **Expect:** devices is three and strategy is ddp.
- **Why:** World-size decisions must use a real worker count rather than the negative sentinel.

### EX04p — test_runtime_gpu_indices_retain_requested_order

This test aims to verify that trainer_options forwards selected visible CUDA indices without reordering.

Method: `ExecutionSettingsTests.test_runtime_gpu_indices_retain_requested_order`.

- **Given:** Four visible GPUs and a request for devices=[3, 1].
- **When:** Resolve runtime Trainer options.
- **Expect:** devices remains [3, 1] and two workers select ddp.
- **Why:** Explicit GPU placement must survive hardware validation.

### EX04q — test_unavailable_cuda_rejects_gpu_request

This test aims to verify that trainer_options rejects a GPU request when CUDA is unavailable.

Method: `ExecutionSettingsTests.test_unavailable_cuda_rejects_gpu_request`.

- **Given:** accelerator=gpu and a CUDA availability probe returning False.
- **When:** Resolve runtime Trainer options.
- **Expect:** A ValueError or RuntimeError identifying CUDA or GPU availability.
- **Why:** An impossible GPU request should fail before preparing scientific data.

### EX04r — test_gpu_count_cannot_exceed_visible_devices

This test aims to verify that trainer_options rejects a count larger than the visible GPU count.

Method: `ExecutionSettingsTests.test_gpu_count_cannot_exceed_visible_devices`.

- **Given:** A request for three GPUs while CUDA reports two visible devices.
- **When:** Resolve runtime Trainer options.
- **Expect:** A ValueError identifying devices or visible GPUs.
- **Why:** Device counts are interpreted within CUDA visibility, not the host's physical inventory.

### EX04s — test_gpu_index_cannot_exceed_visible_range

This test aims to verify that trainer_options rejects indices outside the visible CUDA range.

Method: `ExecutionSettingsTests.test_gpu_index_cannot_exceed_visible_range`.

- **Given:** devices=[2] while only indices zero and one are visible.
- **When:** Resolve runtime Trainer options.
- **Expect:** A ValueError identifying devices or visible GPUs.
- **Why:** A masked physical GPU number must not be mistaken for a visible logical index.

### EX04t — test_cpu_runtime_does_not_probe_cuda

This test aims to verify that trainer_options does not consult CUDA for CPU execution.

Method: `ExecutionSettingsTests.test_cpu_runtime_does_not_probe_cuda`.

- **Given:** Two CPU workers and deliberately failing CUDA probes.
- **When:** Resolve runtime Trainer options.
- **Expect:** Resolution succeeds with devices=2 and strategy=ddp.
- **Why:** CPU-only environments should not depend on GPU runtime initialization.

### EX04u — test_launcher_override_requires_distributed_world

This test aims to verify that trainer_options rejects a launcher override for a one-worker run.

Method: `ExecutionSettingsTests.test_launcher_override_requires_distributed_world`.

- **Given:** One CPU worker on one node with lightning_launcher=True.
- **When:** Resolve runtime Trainer options.
- **Expect:** A ValueError identifying the launcher or distributed worker requirement.
- **Why:** An inactive distributed setting should not appear to change a local run.

### EX04v — test_launcher_override_disables_unused_parameter_search

This test aims to verify that trainer_options creates the explicit DDP launcher without unused-parameter discovery.

Method: `ExecutionSettingsTests.test_launcher_override_disables_unused_parameter_search`.

- **Given:** Two CPU workers with lightning_launcher=True.
- **When:** Resolve runtime Trainer options.
- **Expect:** A DDPStrategy with find_unused_parameters=False.
- **Why:** The explicit launcher should retain the training model's ordinary DDP gradient contract.

### EX04w — test_automatic_environment_honors_slurm_launch

This test aims to verify that Trainer selects SLURMEnvironment when scheduler variables describe an srun launch.

Method: `ExecutionSettingsTests.test_automatic_environment_honors_slurm_launch`.

- **Given:** Two CPU tasks and a complete mocked SLURM process environment.
- **When:** Construct Trainer with the default automatic environment policy, without fitting.
- **Expect:** Its DDP strategy uses SLURMEnvironment and externally created processes.
- **Why:** Scheduler-owned ranks must remain under the scheduler's control by default.

### EX04x — test_explicit_launcher_overrides_slurm_detection

This test aims to verify that Trainer uses LightningEnvironment under SLURM when explicitly requested.

Method: `ExecutionSettingsTests.test_explicit_launcher_overrides_slurm_detection`.

- **Given:** A four-node SLURM allocation, a one-node/two-CPU request and lightning_launcher=True.
- **When:** Construct Trainer without fitting or opening a process group.
- **Expect:** Its DDP strategy uses LightningEnvironment and internally created processes.
- **Why:** A manually launched job inside an allocation needs an explicit way to bypass scheduler rank detection.

### EX04y — test_automatic_environment_honors_torchrun_launch

This test aims to verify that Trainer selects TorchElasticEnvironment for a torchrun process.

Method: `ExecutionSettingsTests.test_automatic_environment_honors_torchrun_launch`.

- **Given:** WORLD_SIZE=2, rank zero and a TORCHELASTIC_RUN_ID in a mocked environment.
- **When:** Construct a two-CPU-worker Trainer without fitting.
- **Expect:** Its DDP strategy uses TorchElasticEnvironment and externally created processes.
- **Why:** The default launcher must honor ranks supplied by torchrun instead of spawning duplicates.

### EX04z — test_runtime_device_failure_precedes_generation

This test aims to verify that run_training refuses unavailable GPUs before creating generated data.

Method: `ExecutionSettingsTests.test_runtime_device_failure_precedes_generation`.

- **Given:** A missing generated dataset, a GPU request and unavailable CUDA.
- **When:** Run the JSON experiment with generation patched to fail if called.
- **Expect:** A CUDA/GPU error, no generator call and no data/output directories.
- **Why:** A configuration that cannot train must not begin an expensive simulation first.

### EX04aa — test_external_world_size_must_match_requested_workers

This test aims to verify that trainer_options rejects a launched world size different from the requested worker total.

Method: `ExecutionSettingsTests.test_external_world_size_must_match_requested_workers`.

- **Given:** An external process with WORLD_SIZE=2 and a request for one CPU worker.
- **When:** Resolve runtime Trainer options.
- **Expect:** A ValueError identifying WORLD_SIZE or world size.
- **Why:** Selecting a local strategy inside a distributed launch could let every rank write the same output.

### EX04ab — test_external_local_world_size_must_match_devices

This test aims to verify that trainer_options rejects an external local worker count different from devices.

Method: `ExecutionSettingsTests.test_external_local_world_size_must_match_devices`.

- **Given:** WORLD_SIZE=2 and LOCAL_WORLD_SIZE=1 for a one-node request with two CPU workers.
- **When:** Resolve runtime Trainer options.
- **Expect:** A ValueError identifying LOCAL_WORLD_SIZE or the local worker count.
- **Why:** Matching total ranks alone does not establish the requested per-node placement.

### EX04ac — test_external_global_rank_must_be_within_world

This test aims to verify that trainer_options rejects an external rank outside its declared world.

Method: `ExecutionSettingsTests.test_external_global_rank_must_be_within_world`.

- **Given:** WORLD_SIZE=2 with RANK=-1 or RANK=2 and an otherwise matching request.
- **When:** Resolve runtime Trainer options.
- **Expect:** A ValueError identifying RANK or rank.
- **Why:** Every launched process must own a valid global worker identity.

### EX04ad — test_external_local_rank_must_be_within_device_count

This test aims to verify that trainer_options rejects an external local rank without a requested device.

Method: `ExecutionSettingsTests.test_external_local_rank_must_be_within_device_count`.

- **Given:** Two requested CPU workers with LOCAL_RANK=-1 or LOCAL_RANK=2.
- **When:** Resolve runtime Trainer options.
- **Expect:** A ValueError identifying LOCAL_RANK or rank.
- **Why:** A local process must map to one of the configured devices on its node.

### EX04ae — test_external_node_rank_must_be_within_node_count

This test aims to verify that trainer_options rejects an external node rank outside the configured cluster.

Method: `ExecutionSettingsTests.test_external_node_rank_must_be_within_node_count`.

- **Given:** Two nodes with one CPU worker each and GROUP_RANK=-1 or GROUP_RANK=2.
- **When:** Resolve runtime Trainer options.
- **Expect:** A ValueError identifying GROUP_RANK or node rank.
- **Why:** Multi-node execution must not accept a process assigned to an unconfigured node.

### EX04af — test_external_world_mismatch_precedes_generation

This test aims to verify that run_training refuses a mismatched distributed launch before generating data.

Method: `ExecutionSettingsTests.test_external_world_mismatch_precedes_generation`.

- **Given:** A missing generated dataset and WORLD_SIZE=2 for a one-worker CPU configuration.
- **When:** Run the experiment with generation patched to fail if called.
- **Expect:** A world-size error, no generator call and no created data/output directories.
- **Why:** Invalid rank configuration must not trigger duplicate dataset writes from separate processes.

### EX04ag — test_valid_nonzero_rank_can_resolve_a_multi_node_request

This test aims to verify that trainer_options accepts a consistent nonzero rank in a multi-node world.

Method: `ExecutionSettingsTests.test_valid_nonzero_rank_can_resolve_a_multi_node_request`.

- **Given:** Two workers on each of two nodes, with global rank three, node rank one and local rank one.
- **When:** Resolve runtime options inside a mocked TorchElastic process.
- **Expect:** Resolution succeeds with devices=2, num_nodes=2 and strategy=ddp.
- **Why:** Rank validation must permit ordinary workers beyond rank zero and the first node.

### EX04ah — test_global_rank_must_agree_with_node_and_local_rank

This test aims to verify that trainer_options rejects a global rank inconsistent with its node and local ranks.

Method: `ExecutionSettingsTests.test_global_rank_must_agree_with_node_and_local_rank`.

- **Given:** Two workers on one node with global rank one but local rank zero.
- **When:** Resolve runtime Trainer options.
- **Expect:** A ValueError identifying the inconsistent global rank.
- **Why:** Individually bounded rank numbers must also describe the same worker.

### EX04ai — test_launcher_override_does_not_rewrite_process_environment

This test aims to verify that trainer_options leaves scheduler environment variables unchanged when overriding detection.

Method: `ExecutionSettingsTests.test_launcher_override_does_not_rewrite_process_environment`.

- **Given:** SLURM variables and an explicit two-worker Lightning launcher request.
- **When:** Resolve runtime options and compare the process environment to a saved copy.
- **Expect:** Every environment name and value remains unchanged.
- **Why:** Choosing a Lightning environment must not corrupt scheduler information needed by other components.

### EX04aj — test_slurm_task_total_must_match_requested_workers

This test aims to verify that trainer_options rejects a SLURM task total different from the configured world size.

Method: `ExecutionSettingsTests.test_slurm_task_total_must_match_requested_workers`.

- **Given:** SLURM_NTASKS=4 while both the request and per-node scheduler settings describe two workers on one node.
- **When:** Resolve runtime options with automatic environment selection.
- **Expect:** A ValueError identifying SLURM_NTASKS.
- **Why:** Contradictory scheduler totals could leave ranks waiting for workers that are never launched.

### EX04ak — test_slurm_ranks_take_precedence_over_leftover_local_rank

This test aims to verify that trainer_options uses SLURM ranks when a stale LOCAL_RANK remains in the environment.

Method: `ExecutionSettingsTests.test_slurm_ranks_take_precedence_over_leftover_local_rank`.

- **Given:** A valid two-task SLURM environment with LOCAL_RANK=99 but no TorchElastic marker or launcher override.
- **When:** Resolve options and construct Trainer without fitting.
- **Expect:** Resolution succeeds and the strategy selects SLURMEnvironment.
- **Why:** Rank validation must follow the same environment precedence as Lightning's native selection.

### EX04al — test_parent_node_rank_is_bounded_before_local_workers_launch

This test aims to verify that trainer_options bounds NODE_RANK before a manual launch has assigned LOCAL_RANK.

Method: `ExecutionSettingsTests.test_parent_node_rank_is_bounded_before_local_workers_launch`.

- **Given:** A two-node Lightning launcher request with only NODE_RANK=-1 or NODE_RANK=2 in the environment.
- **When:** Resolve runtime Trainer options before starting local workers.
- **Expect:** A ValueError identifying node rank.
- **Why:** An invalid parent-node identity must fail before workers and their output writes are launched.

### EX04am — test_slurm_accepts_cyclic_global_rank_placement

This test aims to verify that trainer_options accepts a valid cyclic SLURM task placement.

Method: `ExecutionSettingsTests.test_slurm_accepts_cyclic_global_rank_placement`.

- **Given:** Two nodes with two workers each, where node zero's local rank one has global rank two.
- **When:** Resolve runtime options with automatic SLURM detection.
- **Expect:** Resolution succeeds with two devices, two nodes and strategy=ddp.
- **Why:** SLURM may distribute global ranks cyclically rather than in contiguous blocks per node.

### EX04an — test_slurm_global_rank_must_be_within_world

This test aims to verify that trainer_options rejects SLURM global ranks outside the declared worker count.

Method: `ExecutionSettingsTests.test_slurm_global_rank_must_be_within_world`.

- **Given:** A four-task SLURM world with SLURM_PROCID=-1 or SLURM_PROCID=4.
- **When:** Resolve a matching two-node request with two devices per node.
- **Expect:** A ValueError identifying global rank.
- **Why:** Allowing cyclic task placement must not permit a nonexistent worker identity.

### EX04ao — test_determinism_defaults_to_false

This test aims to verify that load_experiment_config leaves deterministic algorithms disabled by default.

Method: `ExecutionSettingsTests.test_determinism_defaults_to_false`.

- **Given:** A trainer request with no deterministic setting.
- **When:** Resolve the JSON configuration.
- **Expect:** deterministic is False.
- **Why:** Model operations without deterministic accelerator kernels must remain available unless explicitly restricted.

### EX04ap — test_determinism_requires_boolean

This test aims to verify that load_experiment_config accepts only a Boolean deterministic setting.

Method: `ExecutionSettingsTests.test_determinism_requires_boolean`.

- **Given:** deterministic is zero, one, null, a string or a list.
- **When:** Resolve each request.
- **Expect:** A TypeError identifying deterministic.
- **Why:** Truthy strings must not unexpectedly enable or disable deterministic kernels.

### EX04aq — test_runtime_options_forward_explicit_determinism

This test aims to verify that trainer_options retains an explicit request for deterministic algorithms.

Method: `ExecutionSettingsTests.test_runtime_options_forward_explicit_determinism`.

- **Given:** An otherwise ordinary single-worker request with deterministic=True.
- **When:** Resolve runtime Trainer options.
- **Expect:** deterministic remains True.
- **Why:** Launcher selection must not discard the user's reproducibility constraint.

## test_experiment.py

### EX01a — test_resolves_declared_defaults

This test aims to verify that load_experiment_config fills explicit run defaults.

Method: `ExperimentConfigurationTests.test_resolves_declared_defaults`.

- **Given:** A two-channel FNO request omitting optional training and loader settings.
- **When:** Read its JSON configuration.
- **Expect:** MSE, AdamW settings, batch size four, CPU, one device and no early stop.
- **Why:** Replaying a resolved request must not depend on hidden Trainer defaults.

### EX01b — test_paths_resolve_against_configuration_directory

This test aims to verify that load_experiment_config anchors paths to its file.

Method: `ExperimentConfigurationTests.test_paths_resolve_against_configuration_directory`.

- **Given:** Relative prepared/run paths in a temporary JSON file outside the cwd.
- **When:** Read relative and then absolute path declarations.
- **Expect:** Both identify the same absolute locations beside that JSON file.
- **Why:** Launching a run from another directory must not change its artifacts.

### EX01c — test_schema_version_requires_integer_one

This test aims to verify that load_experiment_config accepts only schema integer 1.

Method: `ExperimentConfigurationTests.test_schema_version_requires_integer_one`.

- **Given:** Version True, 1.0, "1", zero or two in otherwise valid JSON.
- **When:** Read each request.
- **Expect:** ValueError identifying the experiment version.
- **Why:** Similar-looking values must not silently select a different schema.

### EX01d — test_unknown_settings_are_rejected_in_every_section

This test aims to verify that load_experiment_config rejects unrecognized settings.

Method: `ExperimentConfigurationTests.test_unknown_settings_are_rejected_in_every_section`.

- **Given:** An invented spelling in each declared non-model configuration section.
- **When:** Read each otherwise valid request.
- **Expect:** ValueError naming the unknown setting.
- **Why:** Typographical errors must not leave the requested behavior unapplied.

### EX01e — test_required_settings_cannot_be_omitted

This test aims to verify that load_experiment_config rejects missing required declarations.

Method: `ExperimentConfigurationTests.test_required_settings_cannot_be_omitted`.

- **Given:** Requests lacking seed, data.field, model name or max_epochs.
- **When:** Read each request.
- **Expect:** ValueError identifying the missing key.
- **Why:** Scientific selections and training duration must be explicitly declared.

### EX01f — test_configuration_sections_require_objects

This test aims to verify that load_experiment_config rejects non-object sections.

Method: `ExperimentConfigurationTests.test_configuration_sections_require_objects`.

- **Given:** A list replacing the root, data, model, training, loader or trainer object.
- **When:** Read each request.
- **Expect:** TypeError identifying the JSON-object requirement.
- **Why:** Ordered sequences cannot provide named configuration contracts.

### EX01g — test_duplicate_json_keys_are_rejected

This test aims to verify that load_experiment_config rejects duplicate JSON keys.

Method: `ExperimentConfigurationTests.test_duplicate_json_keys_are_rejected`.

- **Given:** A request containing seed twice with values 17 and 99.
- **When:** Read the literal JSON text.
- **Expect:** ValueError naming duplicate key seed.
- **Why:** A parser must not silently discard the first experiment declaration.

### EX01h — test_nonfinite_json_numbers_are_rejected

This test aims to verify that load_experiment_config rejects nonfinite JSON numbers.

Method: `ExperimentConfigurationTests.test_nonfinite_json_numbers_are_rejected`.

- **Given:** NaN, Infinity, -Infinity or overflowing exponent 1e999 as optimizer.lr.
- **When:** Read each literal JSON number.
- **Expect:** ValueError before model construction or training.
- **Why:** JSON extension tokens and exponent overflow must obey the same finite contract.

### EX01i — test_seed_requires_an_integer

This test aims to verify that load_experiment_config rejects noninteger run seeds.

Method: `ExperimentConfigurationTests.test_seed_requires_an_integer`.

- **Given:** Run seed True, 1.5 or "17".
- **When:** Read each request.
- **Expect:** TypeError naming seed.
- **Why:** RNG identity must not be inferred by coercing booleans or strings.

### EX01j — test_seed_stays_within_lightning_range

This test aims to verify that load_experiment_config bounds the run seed.

Method: `ExperimentConfigurationTests.test_seed_stays_within_lightning_range`.

- **Given:** Run seeds -1 and 2**32, alongside boundary control 2**32-1.
- **When:** Read the configurations.
- **Expect:** The two out-of-range seeds fail and the upper valid seed is preserved.
- **Why:** Lightning must not replace an unsupported requested seed with another value.

### EX01k — test_fold_requires_an_integer

This test aims to verify that load_experiment_config rejects noninteger fold indices.

Method: `ExperimentConfigurationTests.test_fold_requires_an_integer`.

- **Given:** data.fold is True, 1.5 or "1".
- **When:** Read each configuration.
- **Expect:** TypeError naming data.fold.
- **Why:** Coercing a boolean or fractional value must not select another saved fold.

### EX01m — test_field_name_must_be_explicit

This test aims to verify that load_experiment_config requires a named scientific field.

Method: `ExperimentConfigurationTests.test_field_name_must_be_explicit`.

- **Given:** Empty, whitespace-only or numeric data.field declarations.
- **When:** Read each request.
- **Expect:** ValueError naming data.field.
- **Why:** The consumer must not choose an arbitrary field from a record.

### EX01n — test_distinct_source_and_output_paths_cannot_be_nested

This test aims to verify that load_experiment_config rejects nested import and experiment directories.

Method: `ExperimentConfigurationTests.test_distinct_source_and_output_paths_cannot_be_nested`.

- **Given:** An experiment inside its import source or an import source inside the experiment.
- **When:** Read each request.
- **Expect:** ValueError describing overlap.
- **Why:** Importing nested trees could recursively copy outputs or overwrite the source.

### EX01o — test_paths_require_nonblank_strings

This test aims to verify that load_experiment_config rejects ambiguous path values.

Method: `ExperimentConfigurationTests.test_paths_require_nonblank_strings`.

- **Given:** output_dir or data.path is whitespace, empty or numeric.
- **When:** Read each request.
- **Expect:** ValueError naming the path-string requirement.
- **Why:** Missing paths must not resolve silently to the configuration directory.

### EX01p — test_factory_parameter_names_follow_public_builders

This test aims to verify that load_experiment_config preserves public factory arguments.

Method: `ExperimentConfigurationTests.test_factory_parameter_names_follow_public_builders`.

- **Given:** FNO, SNO, LSNO and LFNO requests with their own spectral/grid arguments.
- **When:** Resolve model parameters and the IU-Net wrapper's public options.
- **Expect:** Explicit parameters survive and omitted builder/wrapper defaults are recorded.
- **Why:** Configuration must use the same names and meanings as direct model construction.

### EX01q — test_unknown_factory_parameter_names_fail

This test aims to verify that load_experiment_config rejects invented factory arguments.

Method: `ExperimentConfigurationTests.test_unknown_factory_parameter_names_fail`.

- **Given:** modes replacing no public option in the model or wrapper arguments.
- **When:** Resolve either factory signature.
- **Expect:** ValueError naming modes.
- **Why:** Arbitrary keyword forwarding must not bypass the public model contract.

### EX01r — test_required_factory_arguments_are_not_inferred

This test aims to verify that load_experiment_config requires public model arguments.

Method: `ExperimentConfigurationTests.test_required_factory_arguments_are_not_inferred`.

- **Given:** An FNO request without in_channels or n_modes.
- **When:** Resolve its builder signature.
- **Expect:** ValueError naming the omitted argument.
- **Why:** Channel counts and spectral budgets must not be guessed from future data.

### EX01s — test_unknown_model_family_is_rejected

This test aims to verify that load_experiment_config rejects unsupported model families.

Method: `ExperimentConfigurationTests.test_unknown_model_family_is_rejected`.

- **Given:** model.name is FNO, unknown or an import-style dotted path.
- **When:** Read each request.
- **Expect:** ValueError naming the supported model names.
- **Why:** Selecting a model must not execute arbitrary Python or hide spelling errors.

### EX01t — test_training_loss_must_be_supported

This test aims to verify that load_experiment_config rejects unsupported objectives.

Method: `ExperimentConfigurationTests.test_training_loss_must_be_supported`.

- **Given:** training.loss is relative, MSE or None.
- **When:** Read each request.
- **Expect:** ValueError naming training.loss.
- **Why:** A requested objective must never silently fall back to mean squared error.

### EX01u — test_scalar_optimization_settings_require_real_numbers

This test aims to verify that load_experiment_config rejects coerced optimization scalars.

Method: `ExperimentConfigurationTests.test_scalar_optimization_settings_require_real_numbers`.

- **Given:** Learning rate, weight decay, clipping or stopping delta is True or "0.1".
- **When:** Read each request.
- **Expect:** TypeError identifying the changed setting.
- **Why:** Numeric policy must be explicit rather than inferred from strings or booleans.

### EX01v — test_learning_rate_must_be_positive

This test aims to verify that load_experiment_config requires a positive learning rate.

Method: `ExperimentConfigurationTests.test_learning_rate_must_be_positive`.

- **Given:** training.optimizer.lr is zero or -0.1.
- **When:** Read each request.
- **Expect:** ValueError naming lr.
- **Why:** A disabled or negative update scale is outside this runner's optimizer contract.

### EX01w — test_nonnegative_optimization_scalars_reject_negative_values

This test aims to verify that load_experiment_config bounds nonnegative optimization scalars.

Method: `ExperimentConfigurationTests.test_nonnegative_optimization_scalars_reject_negative_values`.

- **Given:** Weight decay, gradient clipping or stopping delta is -0.1.
- **When:** Read each request.
- **Expect:** ValueError naming the changed setting.
- **Why:** Negative regularization and stopping thresholds would change their declared meanings.

### EX01x — test_execution_counts_require_integers

This test aims to verify that load_experiment_config rejects noninteger execution counts.

Method: `ExperimentConfigurationTests.test_execution_counts_require_integers`.

- **Given:** Batch, epoch, device, accumulation, worker or patience counts are True, 1.5 or "2".
- **When:** Read each request.
- **Expect:** TypeError naming the changed count.
- **Why:** The runner must not infer execution capacity from fractional values, booleans or strings.

### EX01y — test_zero_permitted_execution_counts_reject_negative_values

This test aims to verify that load_experiment_config bounds worker and patience counts.

Method: `ExperimentConfigurationTests.test_zero_permitted_execution_counts_reject_negative_values`.

- **Given:** num_workers or early-stopping patience is -1, with zero as a valid control.
- **When:** Read each request.
- **Expect:** Negative counts fail and zero is retained.
- **Why:** Synchronous loading and immediate stopping are valid explicit choices.

### EX01z — test_accelerator_must_be_explicit_cpu_or_gpu

This test aims to verify that load_experiment_config rejects other accelerator policies.

Method: `ExperimentConfigurationTests.test_accelerator_must_be_explicit_cpu_or_gpu`.

- **Given:** trainer.accelerator is auto, mps or None.
- **When:** Read each request.
- **Expect:** ValueError naming trainer.accelerator.
- **Why:** Hardware inference would weaken the runner's explicit device contract.

### EX01aa — test_repeated_holdout_request_is_normalized_without_resampling

This test aims to verify that load_experiment_config normalizes saved generation declarations.

Method: `ExperimentConfigurationTests.test_repeated_holdout_request_is_normalized_without_resampling`.

- **Given:** A fixed repeated holdout, omitted workers and source parameters None.
- **When:** Resolve the JSON while generation raises if invoked.
- **Expect:** Unchanged explicit split roles policy, parameters {}, and workers one.
- **Why:** Parsing must record defaults without generating arrays or redrawing membership.

### EX01ab — test_generated_provider_must_be_datum

This test aims to verify that load_experiment_config rejects unsupported generation providers.

Method: `ExperimentConfigurationTests.test_generated_provider_must_be_datum`.

- **Given:** An otherwise valid source declares provider external.
- **When:** Resolve the generation request.
- **Expect:** ValueError requiring provider datum.
- **Why:** This runner only composes the implemented Datum preparation operation.

### EX01ac — test_generated_split_policy_must_be_supported

This test aims to verify that load_experiment_config rejects unsupported split policies.

Method: `ExperimentConfigurationTests.test_generated_split_policy_must_be_supported`.

- **Given:** Generation requests a random_frames policy.
- **When:** Resolve the split declaration.
- **Expect:** ValueError naming the two supported whole-group policies.
- **Why:** A misspelled policy must not silently weaken scientific group ownership.

### EX01ad — test_fold_must_be_nonnegative

This test aims to verify that load_experiment_config rejects negative fold indices.

Method: `ExperimentConfigurationTests.test_fold_must_be_nonnegative`.

- **Given:** data.fold is -1.
- **When:** Read the otherwise valid request.
- **Expect:** ValueError naming data.fold.
- **Why:** Python's reverse indexing must not silently select a different saved fold.

### EX01ae — test_positive_execution_counts_reject_zero_and_negative_values

This test aims to verify that load_experiment_config bounds positive execution counts.

Method: `ExperimentConfigurationTests.test_positive_execution_counts_reject_zero_and_negative_values`.

- **Given:** Batch size, epochs, devices, accumulation or generation workers is zero or -1.
- **When:** Read each otherwise valid request.
- **Expect:** ValueError naming the changed count.
- **Why:** Required execution resources cannot be empty or negatively sized.

### EX01af — test_history_defaults_to_one_input_frame

This test aims to verify that load_experiment_config defaults history to one frame.

Method: `ExperimentConfigurationTests.test_history_defaults_to_one_input_frame`.

- **Given:** A data request with path, fold and field, omitting history.
- **When:** Resolve its JSON configuration.
- **Expect:** data.history equals one.
- **Why:** The default request must explicitly record adjacent frame-to-frame training.

### EX01ag — test_history_preserves_the_requested_input_frame_count

This test aims to verify that load_experiment_config preserves the requested history.

Method: `ExperimentConfigurationTests.test_history_preserves_the_requested_input_frame_count`.

- **Given:** data.history is three.
- **When:** Resolve the request without reading its trajectories.
- **Expect:** data.history equals three.
- **Why:** A three-frame input window must not be interpreted as three preceding frames plus one.

### EX01ah — test_history_requires_an_integer

This test aims to verify that load_experiment_config rejects noninteger history counts.

Method: `ExperimentConfigurationTests.test_history_requires_an_integer`.

- **Given:** data.history is True, False, 1.0, 1.5, "3" or null.
- **When:** Read each otherwise valid request.
- **Expect:** TypeError naming data.history.
- **Why:** Booleans, floats and strings must not silently change how many input frames are used.

### EX01ai — test_history_must_be_positive

This test aims to verify that load_experiment_config rejects empty or negative histories.

Method: `ExperimentConfigurationTests.test_history_must_be_positive`.

- **Given:** data.history is zero or -1.
- **When:** Read each otherwise valid request.
- **Expect:** ValueError naming data.history.
- **Why:** Every next-frame prediction must receive at least one observed input frame.

### EX01aj — test_fixed_frame_settings_are_not_accepted

This test aims to verify that load_experiment_config rejects obsolete fixed-frame settings.

Method: `ExperimentConfigurationTests.test_fixed_frame_settings_are_not_accepted`.

- **Given:** A data request adds input_frame or target_frame to its history declaration.
- **When:** Read each request.
- **Expect:** ValueError identifying the unknown fixed-frame key.
- **Why:** All adjacent windows must be selected without a second conflicting frame-selection API.

### EX01ak — test_omitted_data_path_uses_the_experiment_root

This test aims to verify that load_experiment_config defaults data.path to output_dir.

Method: `ExperimentConfigurationTests.test_omitted_data_path_uses_the_experiment_root`.

- **Given:** A generation request with output_dir runs/one and no data.path.
- **When:** Resolve the JSON configuration.
- **Expect:** The resolved data.path equals the absolute experiment directory.
- **Why:** Generated experiments should not require a separate storage destination.

### EX01al — test_saved_configuration_resolves_inside_its_current_folder

This test aims to verify that load_experiment_config resolves portable settings within a moved experiment.

Method: `ExperimentConfigurationTests.test_saved_configuration_resolves_inside_its_current_folder`.

- **Given:** Resolved settings converted with saved_experiment_config and written in a different directory.
- **When:** Read the relocated config.json.
- **Expect:** Both output_dir and data.path identify the new parent directory.
- **Why:** Moving an experiment must not leave its operational data path pointing to its old location.

### EX01am — test_saved_configuration_changes_only_operational_paths

This test aims to verify that saved_experiment_config preserves scientific and training settings.

Method: `ExperimentConfigurationTests.test_saved_configuration_changes_only_operational_paths`.

- **Given:** A fully resolved experiment with model, generation, split and training settings.
- **When:** Construct the configuration for its saved experiment folder.
- **Expect:** Its only changed values are output_dir and data.path, both equal to a single dot.
- **Why:** Making paths portable must not change the model or the scientific experiment.

### EX01an — test_saved_configuration_owns_nested_settings

This test aims to verify that saved_experiment_config leaves its caller's settings independent.

Method: `ExperimentConfigurationTests.test_saved_configuration_owns_nested_settings`.

- **Given:** Resolved settings with a mutable Fourier mode list.
- **When:** Create saved settings and change their first Fourier mode.
- **Expect:** Every original setting remains equal to the snapshot taken before conversion.
- **Why:** Saving portable metadata must not alter the live model configuration or later runs.

### EX01ao — test_dangling_output_symlink_is_refused_before_resolution

This test aims to verify that load_experiment_config refuses an existing dangling output symlink.

Method: `ExperimentConfigurationTests.test_dangling_output_symlink_is_refused_before_resolution`.

- **Given:** The requested experiment path is a symlink pointing to a nonexistent directory.
- **When:** Resolve the request.
- **Expect:** FileExistsError naming output directory, with the link retained and its target still absent.
- **Why:** Resolving the link first would conceal an existing destination and allow generation at an unintended target.

## test_experiment_distributed.py

### ED01a — test_cli_generates_shared_preparation_once_on_global_rank_zero

This test aims to verify that the experiment CLI generates missing data only on global rank zero.

Method: `DistributedExperimentTests.test_cli_generates_shared_preparation_once_on_global_rank_zero`.

- **Given:** Two CPU ranks, an absent shared preparation and a wrapper recording real preparation calls.
- **When:** Run the actual experiment module CLI using Lightning's own two-device launcher.
- **Expect:** Exactly one preparation call into output_dir with initialized distributed rank zero.
- **Why:** Concurrent generation would race on shared artifacts or produce inconsistent rank inputs.

### ED01b — test_cli_completes_a_two_rank_fit_with_checkpoints

This test aims to verify that the configured CLI runs training across two CPU ranks.

Method: `DistributedExperimentTests.test_cli_completes_a_two_rank_fit_with_checkpoints`.

- **Given:** Two three-frame training records supply four adjacent pairs, two per rank, for one epoch.
- **When:** Read the completed run metadata and checkpoint artifacts.
- **Expect:** world_size two, two optimizer steps, completed status, and existing best/last checkpoints.
- **Why:** Successful preparation alone does not establish that all ranks entered distributed optimization.

### ED01c — test_distributed_validation_matches_unique_pair_mean

This test aims to verify that the distributed experiment selects on the unique validation-pair mean.

Method: `DistributedExperimentTests.test_distributed_validation_matches_unique_pair_mean`.

- **Given:** Two three-frame validation records provide four adjacent pairs divided evenly across two CPU ranks.
- **When:** Rebuild the checkpoint model and independently evaluate every adjacent pair from both validation trajectories.
- **Expect:** The direct MSE matches result.json within 3e-6 relative and absolute tolerance.
- **Why:** Distributed bookkeeping must not omit later frames, duplicate pairs or weight local means incorrectly.

### ED01d — test_nondivisible_validation_pair_count_is_rejected

This test aims to verify that the distributed CLI rejects validation pair counts requiring sampler padding.

Method: `DistributedExperimentTests.test_nondivisible_validation_pair_count_is_rejected`.

- **Given:** Nine four-frame records split into three folds leave nine adjacent validation pairs for two ranks.
- **When:** Run the actual two-rank experiment CLI.
- **Expect:** A nonzero exit naming validation divisibility and no completed result.json.
- **Why:** Padding would repeat a validation pair and bias the score used to select checkpoints.

### ED01e — test_odd_record_count_with_even_pair_count_is_accepted

This test aims to verify that the distributed CLI checks validation pair counts rather than record counts.

Method: `DistributedExperimentTests.test_odd_record_count_with_even_pair_count_is_accepted`.

- **Given:** Nine three-frame records split into three folds leave three validation records and six adjacent validation pairs for two ranks.
- **When:** Run the actual two-rank experiment CLI for one epoch.
- **Expect:** Training completes three local optimizer steps and records six validation samples.
- **Why:** An odd trajectory count needs no sampler padding when its expanded pair count divides evenly across workers.

### ED01f — test_loss_plot_is_created_once_on_global_rank_zero

This test aims to verify that the distributed CLI renders its training-loss plot only on global rank zero.

Method: `DistributedExperimentTests.test_loss_plot_is_created_once_on_global_rank_zero`.

- **Given:** A completed two-rank CPU fit with a wrapper observing the real plotting function.
- **When:** Inspect the plot-call log and the result's image path.
- **Expect:** One plot call from rank zero and one saved plots/loss.png artifact.
- **Why:** Every worker must not render or overwrite the same shared experiment image.

### ED01g — test_distributed_run_contains_its_own_preparation

This test aims to verify that the distributed CLI stores generated scientific data inside its output bundle.

Method: `DistributedExperimentTests.test_distributed_run_contains_its_own_preparation`.

- **Given:** Two CPU ranks configured with a missing sibling data.path and a generated diffusion source.
- **When:** Inspect the completed output directory and saved active configuration.
- **Expect:** Canonical Datum artifacts live in output_dir, the sibling remains absent, and saved data.path is '.'.
- **Why:** All ranks must train the bundled preparation instead of depending on a separate generated directory.

### ED02a — test_explicit_lightning_launcher_ignores_inherited_slurm_detection

This test aims to verify that the experiment CLI explicitly selects Lightning's launcher inside a SLURM allocation.

Method: `EnvironmentDistributedExperimentTests.test_explicit_lightning_launcher_ignores_inherited_slurm_detection`.

- **Given:** Two configured CPU devices, lightning_launcher true and SLURM variables naming an unreachable scheduler host.
- **When:** Run the actual module directly and inspect its completed run metadata.
- **Expect:** DDPStrategy uses LightningEnvironment and Gloo with one node, two devices and world size two.
- **Why:** An explicit local launch must not accidentally interpret the allocation as an already launched SLURM job.

### ED02b — test_explicit_lightning_launcher_generates_once

This test aims to verify that the experiment CLI generates shared data once when the explicit launcher overrides SLURM detection.

Method: `EnvironmentDistributedExperimentTests.test_explicit_lightning_launcher_generates_once`.

- **Given:** Two CPU ranks launched by Lightning, inherited SLURM variables and missing generated data.
- **When:** Inspect the real Datum preparation calls recorded during the completed fit.
- **Expect:** Exactly one preparation call on initialized global rank zero.
- **Why:** Scheduler detection must not cause multiple processes to publish the same shared preparation.

### ED02c — test_torchrun_workers_use_the_external_environment

This test aims to verify that the experiment CLI recognizes actual torchrun workers without launching extra ranks.

Method: `EnvironmentDistributedExperimentTests.test_torchrun_workers_use_the_external_environment`.

- **Given:** A torchrun command launching two CPU workers with the default automatic environment selection.
- **When:** Train one epoch and inspect the completed execution metadata.
- **Expect:** DDPStrategy uses TorchElasticEnvironment and Gloo with one node, two devices and world size two.
- **Why:** Externally launched workers must retain their assigned ranks instead of spawning another worker group.

### ED02d — test_torchrun_generates_once

This test aims to verify that the experiment CLI generates missing data once under torchrun.

Method: `EnvironmentDistributedExperimentTests.test_torchrun_generates_once`.

- **Given:** Two actual torchrun workers and one missing shared Datum preparation.
- **When:** Inspect the preparation calls made during a completed one-epoch fit.
- **Expect:** Exactly one preparation call on initialized global rank zero.
- **Why:** Each external worker starts the Python entry point but only one may create the shared data.

### ED02e — test_two_node_layout_uses_global_world_size

This test aims to verify that the experiment CLI supports one device per node across two externally assigned nodes.

Method: `EnvironmentDistributedExperimentTests.test_two_node_layout_uses_global_world_size`.

- **Given:** Two processes on the same host simulate node ranks zero and one, each with LOCAL_RANK zero and LOCAL_WORLD_SIZE one.
- **When:** Train with num_nodes two and devices one using their shared rendezvous address.
- **Expect:** DDPStrategy uses TorchElasticEnvironment and Gloo with two nodes, one device per node and world size two.
- **Why:** A single local device still requires distributed training when multiple nodes participate; this checks rank layout, not physical networking.

### ED02f — test_two_node_layout_generates_on_global_rank_zero_only

This test aims to verify that the experiment CLI generates data once across two simulated nodes rather than once per local rank zero.

Method: `EnvironmentDistributedExperimentTests.test_two_node_layout_generates_on_global_rank_zero_only`.

- **Given:** Two externally launched processes both have LOCAL_RANK zero but distinct global ranks and node ranks.
- **When:** Complete a fit with num_nodes two and inspect the shared preparation call log.
- **Expect:** One preparation call on global rank zero and no call from global rank one.
- **Why:** A shared filesystem preparation must be published once even when every node has its own local rank zero.

### ED02g — test_torchrun_rejects_configured_world_size_mismatch_before_generation

This test aims to verify that the experiment CLI rejects a torchrun worker count that disagrees with the configured world size.

Method: `EnvironmentDistributedExperimentTests.test_torchrun_rejects_configured_world_size_mismatch_before_generation`.

- **Given:** Torchrun starts two workers while the configuration requests one node with one device.
- **When:** Run the actual experiment CLI with missing generated data and output directories.
- **Expect:** A nonzero exit naming WORLD_SIZE, with neither the preparation nor the output directory created.
- **Why:** Incorrect launcher geometry must fail before workers enter inconsistent training or create experiment artifacts.

### ED02h — test_launch_environments_plot_once_on_global_rank_zero

This test aims to verify that every supported launch environment renders the shared loss image once.

Method: `EnvironmentDistributedExperimentTests.test_launch_environments_plot_once_on_global_rank_zero`.

- **Given:** Completed two-worker runs under explicit Lightning, torchrun and two simulated node ranks.
- **When:** Read each wrapper's real plotting-call log.
- **Expect:** Each environment records exactly one call from global rank zero.
- **Why:** Local rank zero on multiple nodes must not cause concurrent writes to the same plot.

## test_experiment_run.py

### EX03a — test_missing_preparation_is_generated_once

This test aims to verify that run_training generates one missing Datum preparation.

Method: `ExperimentRunTests.test_missing_preparation_is_generated_once`.

- **Given:** Both the requested source directory and output directory are absent, with six diffusion records and a grouped split.
- **When:** Run the one-epoch CPU experiment with a counting wrapper around real preparation.
- **Expect:** One preparation call, six loadable records and three saved folds inside output_dir, with no sibling source created.
- **Why:** Repeated generation would waste work or change the scientific population used by training.

### EX03b — test_training_changes_model_parameters

This test aims to verify that run_training performs an actual optimizer update.

Method: `ExperimentRunTests.test_training_changes_model_parameters`.

- **Given:** An independently constructed FNO initialized with the configured seed 47.
- **When:** Compare its parameters with the real one-epoch experiment checkpoint.
- **Expect:** At least one trainable parameter differs and global_step is two, covering all four adjacent training pairs.
- **Why:** Producing output files alone would not show that scientific data reached optimization.

### EX03c — test_completed_run_identifies_best_and_last_checkpoints

This test aims to verify that run_training publishes usable best and last checkpoint paths.

Method: `ExperimentRunTests.test_completed_run_identifies_best_and_last_checkpoints`.

- **Given:** One completed CPU training epoch with two validation records.
- **When:** Read result.json and the paths it names relative to the output directory.
- **Expect:** Status completed, distinct best/last files and a finite validation score.
- **Why:** Consumers need explicit completed-run artifacts rather than guessing from filenames.

### EX03d — test_csv_records_the_validation_loss_used_for_selection

This test aims to verify that run_training saves the same validation objective it selects on.

Method: `ExperimentRunTests.test_csv_records_the_validation_loss_used_for_selection`.

- **Given:** A completed one-epoch run and its best-checkpoint validation score.
- **When:** Read the actual CSVLogger metrics rows.
- **Expect:** A finite train_loss and one val_loss equal to the saved best score.
- **Why:** Experiment comparisons require inspectable training metrics consistent with checkpoint selection.

### EX03e — test_metadata_preserves_authoritative_saved_memberships

This test aims to verify that run_training records exactly the selected saved fold roles.

Method: `ExperimentRunTests.test_metadata_preserves_authoritative_saved_memberships`.

- **Given:** Datum's three saved folds and configured fold zero.
- **When:** Compare run.json memberships to the public load_prepared result.
- **Expect:** Ordered train, val and test record/group identities match fold zero exactly.
- **Why:** New split draws or omitted identities would prevent auditing scientific leakage and reuse.

### EX03f — test_metadata_identifies_preparation_and_tensor_contract

This test aims to verify that run_training records the exact source manifest and frame contract.

Method: `ExperimentRunTests.test_metadata_identifies_preparation_and_tensor_contract`.

- **Given:** Every adjacent frame pair of field state is used on an 8-by-8 diffusion grid.
- **When:** Read run.json data identity, pairing policy and tensor-description fields.
- **Expect:** The manifest SHA-256 matches its bytes, and one-frame history with stride one, next-frame targets, axes and shape is explicit.
- **Why:** A model checkpoint alone cannot recover the scientific meaning of its input and output channels.

### EX03g — test_existing_preparation_reuses_bytes_without_generation

This test aims to verify that run_training reuses a verified preparation without regeneration.

Method: `ExperimentRunTests.test_existing_preparation_reuses_bytes_without_generation`.

- **Given:** Existing diffusion arrays prepared with one worker and a generator patched to raise if called.
- **When:** Run matching source/split settings with two requested generation workers in a new output directory.
- **Expect:** Training completes from a copied preparation and every existing source file retains identical bytes.
- **Why:** Reusing scientific arrays must remain independent of current generation execution.

### EX03h — test_existing_preparation_needs_no_generation_request

This test aims to verify that run_training accepts existing data without a generation recipe.

Method: `ExperimentRunTests.test_existing_preparation_needs_no_generation_request`.

- **Given:** The saved preparation and no data.generate key in a new run configuration.
- **When:** Train with preparation patched to raise if called.
- **Expect:** A completed result using the existing data.
- **Why:** Consuming validated artifacts should not require reconstructing the original generation request.

### EX03i — test_all_model_families_complete_real_training

This test aims to verify that run_training dispatches all four supported public model families.

Method: `ExperimentRunTests.test_all_model_families_complete_real_training`.

- **Given:** The same saved diffusion fold and small FNO, SNO, LSNO and LFNO configurations.
- **When:** Fit each family for one CPU epoch through run_training.
- **Expect:** Each model produces a completed run with two optimizer updates over four adjacent pairs.
- **Why:** Valid configuration names do not alone prove builder arguments and actual training are compatible.

### EX03j — test_unet_enhancements_complete_real_training

This test aims to verify that run_training applies configured U and IU enhancements before fitting.

Method: `ExperimentRunTests.test_unet_enhancements_complete_real_training`.

- **Given:** U-FNO and IU-LSNO with two hidden U-Net channels and one level.
- **When:** Fit each configured enhancement for one CPU epoch.
- **Expect:** A completed checkpoint contains U-Net block parameters for each variant.
- **Why:** Recording enhancement settings without composing the actual model would silently train the base model.

### EX03u — test_configured_gradient_accumulation_controls_optimizer_steps

This test aims to verify that run_training passes accumulation settings into actual optimization.

Method: `ExperimentRunTests.test_configured_gradient_accumulation_controls_optimizer_steps`.

- **Given:** Two three-frame training records provide four adjacent pairs, with batch size one and accumulation equal to two.
- **When:** Fit one CPU epoch from the JSON configuration.
- **Expect:** Exactly two optimizer updates are saved in result.json.
- **Why:** Ignoring accumulation would apply four updates and change the effective training batch size.

### EX03v — test_configured_gradient_clipping_limits_actual_gradient_norm

This test aims to verify that run_training applies the configured gradient norm limit.

Method: `ExperimentRunTests.test_configured_gradient_clipping_limits_actual_gradient_norm`.

- **Given:** Two FNO updates covering every adjacent training pair and gradient_clip_val equal to 0.0001.
- **When:** A wrapper observes the real norm-clipping operation and its resulting gradients.
- **Expect:** The initial norm exceeds 0.0001, the requested limit reaches clipping, and the final norm is at most 0.000101.
- **Why:** Merely storing a clipping value would leave optimization exposed to the unchanged large gradient.

### EX03w — test_configured_early_stopping_ends_fit_before_epoch_limit

This test aims to verify that run_training activates early stopping from its JSON section.

Method: `ExperimentRunTests.test_configured_early_stopping_ends_fit_before_epoch_limit`.

- **Given:** Five maximum epochs, patience zero and min_delta one million on the small finite-loss fixture.
- **When:** Fit the configured experiment.
- **Expect:** The first non-improving validation stops training after four updates at checkpoint epoch one.
- **Why:** Ignoring the callback would continue all five epochs despite the explicit stopping policy.

### EX03x — test_configured_plateau_scheduler_reaches_checkpoint

This test aims to verify that run_training installs the configured validation-loss scheduler.

Method: `ExperimentRunTests.test_configured_plateau_scheduler_reaches_checkpoint`.

- **Given:** Two FNO epochs with an Adam optimizer and a plateau scheduler using factor 0.3 and patience zero.
- **When:** Train from JSON and load the last checkpoint.
- **Expect:** One saved scheduler has factor 0.3, patience zero and a finite observed validation loss.
- **Why:** Parsing scheduler settings alone would not establish that the actual Trainer observes validation with them.

### EX03y — test_all_model_families_train_with_two_frame_history

This test aims to verify that run_training fits every model family using two-frame inputs and a next-frame target.

Method: `ExperimentRunTests.test_all_model_families_train_with_two_frame_history`.

- **Given:** Two three-frame training trajectories, history two, two model input channels and one output channel.
- **When:** Fit FNO, SNO, LSNO and LFNO for one CPU epoch; Lagrangian residuals select channel one, the latest input frame.
- **Expect:** Every run completes one optimizer update using its two available trajectory windows.
- **Why:** Multi-frame channel packing must work through the actual model interfaces, including explicit Lagrangian residual selection.

### EX03z — test_metadata_counts_all_adjacent_pairs

This test aims to verify that run_training records the number of generated training and validation samples.

Method: `ExperimentRunTests.test_metadata_counts_all_adjacent_pairs`.

- **Given:** Two three-frame trajectories in each selected train and validation role with history one.
- **When:** Read the completed run's sample_counts provenance.
- **Expect:** Four training pairs and four validation pairs are recorded.
- **Why:** Record counts alone do not disclose how many temporal examples actually contribute to optimization and model selection.

### EX03aa — test_metadata_identifies_every_pair_without_test_samples

This test aims to verify that run_training records each used pair's scientific identity, frames and times.

Method: `ExperimentRunTests.test_metadata_identifies_every_pair_without_test_samples`.

- **Given:** The authoritative saved fold and two adjacent pairs from each three-frame train or validation trajectory.
- **When:** Compare run.json samples to identities and observation times read independently from Datum records.
- **Expect:** Every train and validation pair appears exactly once in order, and no test sample list is included.
- **Why:** Pair provenance must allow auditing the data used for learning without moving held-out trajectories into development roles.

### EX03ac — test_saved_configuration_uses_bundle_relative_paths

This test aims to verify that run_training saves configuration paths relative to its experiment bundle.

Method: `ExperimentRunTests.test_saved_configuration_uses_bundle_relative_paths`.

- **Given:** A completed run requested with absolute output and source paths.
- **When:** Read config.json and run.json's configuration section.
- **Expect:** Both declare output_dir and data.path as '.', resolving to the bundle itself.
- **Why:** Moving the bundle must not leave its recorded training configuration pointing to the old location.

### EX03ad — test_request_preserves_original_resolved_locations

This test aims to verify that run_training retains the originally requested locations separately.

Method: `ExperimentRunTests.test_request_preserves_original_resolved_locations`.

- **Given:** The requested source is a missing sibling named prepared and the output is a directory named run.
- **When:** Read request.json after the completed experiment.
- **Expect:** It retains the absolute requested source and output paths.
- **Why:** Portable active settings must not erase where the user originally asked to read or save the experiment.

### EX03ae — test_completed_result_identifies_saved_loss_plot

This test aims to verify that run_training publishes the generated loss plot with its metrics source.

Method: `ExperimentRunTests.test_completed_result_identifies_saved_loss_plot`.

- **Given:** A completed one-epoch fit with CSV training and validation losses.
- **When:** Resolve the metrics_csv and loss_plot entries in result.json.
- **Expect:** They name metrics/metrics.csv and plots/loss.png, with an existing CSV and PNG image.
- **Why:** A completed bundle must expose the loss visualization and the numeric values from which it was rendered.

### EX03af — test_generation_without_data_path_builds_the_output_bundle

This test aims to verify that run_training defaults its generated preparation to output_dir.

Method: `ExperimentRunTests.test_generation_without_data_path_builds_the_output_bundle`.

- **Given:** A generation request with data.path omitted and a new output directory.
- **When:** Train one CPU epoch through the JSON runner.
- **Expect:** The output itself contains a loadable six-record preparation and a completed result.
- **Why:** A standalone generated experiment must not require an unrelated source-directory declaration.

### EX03k — test_missing_preparation_without_recipe_fails

This test aims to verify that run_training refuses absent data without an explicit generation recipe.

Method: `ExperimentRefusalTests.test_missing_preparation_without_recipe_fails`.

- **Given:** A missing data directory and no data.generate key.
- **When:** Run training with the generator patched to fail if invoked.
- **Expect:** FileNotFoundError naming data.path and no generated directory.
- **Why:** Training must not invent scientific data or select implicit generator defaults.

### EX03l — test_incomplete_preparation_is_not_replaced

This test aims to verify that run_training preserves an incomplete existing data directory.

Method: `ExperimentRefusalTests.test_incomplete_preparation_is_not_replaced`.

- **Given:** An existing prepared directory containing only an unrelated sentinel file.
- **When:** Request training with a generation recipe and a generator that raises if called.
- **Expect:** Missing preparation.json raises FileNotFoundError and the sentinel remains unchanged.
- **Why:** Existing paths must never be treated as permission to destroy or silently regenerate data.

### EX03m — test_source_mismatch_is_rejected_without_overwrite

This test aims to verify that run_training rejects a generation source differing from saved data.

Method: `ExperimentRefusalTests.test_source_mismatch_is_rejected_without_overwrite`.

- **Given:** A saved diffusion source with generation seed 29 and a request for seed 30.
- **When:** Run training against the existing preparation.
- **Expect:** A source mismatch error and byte-identical preparation artifacts.
- **Why:** A path match does not establish that existing data represents the requested scientific experiment.

### EX03n — test_split_mismatch_is_rejected_without_overwrite

This test aims to verify that run_training rejects split settings differing from saved memberships.

Method: `ExperimentRefusalTests.test_split_mismatch_is_rejected_without_overwrite`.

- **Given:** A saved grouped split with seed 17 and a request for seed 18.
- **When:** Run training against the existing preparation.
- **Expect:** A split mismatch error and byte-identical preparation artifacts.
- **Why:** Resampling or relabeling saved folds would compromise authoritative scientific membership.

### EX03o — test_existing_output_is_refused_before_generation

This test aims to verify that run_training refuses an existing output directory before generation.

Method: `ExperimentRefusalTests.test_existing_output_is_refused_before_generation`.

- **Given:** A run directory containing a sentinel and an absent preparation directory.
- **When:** Request training with a generator patched to fail if called.
- **Expect:** FileExistsError, no preparation, and unchanged output files.
- **Why:** A new run must not overwrite earlier results or generate unused data after output refusal.

### EX03p — test_source_json_scalar_types_must_match_saved_recipe

This test aims to verify that run_training compares saved generation values without Python coercion.

Method: `ExperimentRefusalTests.test_source_json_scalar_types_must_match_saved_recipe`.

- **Given:** A saved source with dt equal to JSON 1.0 and requests using true or integer 1.
- **When:** Reuse that preparation with generation patched to raise if called.
- **Expect:** A source mismatch for each JSON type and unchanged preparation files.
- **Why:** Python equality treats True, 1 and 1.0 alike although the requested JSON recipe is different.

### EX03q — test_saved_fold_index_must_exist

This test aims to verify that run_training rejects a fold absent from the saved preparation.

Method: `ExperimentRefusalTests.test_saved_fold_index_must_exist`.

- **Given:** Three saved folds numbered zero through two and a request for fold three.
- **When:** Run the configured experiment.
- **Expect:** ValueError naming data.fold before any completed result is written.
- **Why:** Training must not silently wrap an index or choose another scientific membership.

### EX03r — test_model_input_channels_must_match_history

This test aims to verify that run_training rejects input channels incompatible with the history window.

Method: `ExperimentRefusalTests.test_model_input_channels_must_match_history`.

- **Given:** A one-channel diffusion field, history one and an FNO requesting two input channels.
- **When:** Run the configured experiment.
- **Expect:** ValueError naming model in_channels before optimization.
- **Why:** The runner must not duplicate scientific channels or infer a different history length.

### EX03ab — test_model_output_channels_must_match_next_frame

This test aims to verify that run_training rejects output channels incompatible with the next-frame target.

Method: `ExperimentRefusalTests.test_model_output_channels_must_match_next_frame`.

- **Given:** A one-channel diffusion trajectory and an FNO with one input channel but two output channels.
- **When:** Run the configured experiment.
- **Expect:** ValueError naming model out_channels before optimization.
- **Why:** Each next-frame prediction must contain exactly the scientific channels in its target.

### EX03s — test_fixed_model_grid_must_match_selected_field

This test aims to verify that run_training rejects a fixed model grid differing from prepared data.

Method: `ExperimentRefusalTests.test_fixed_model_grid_must_match_selected_field`.

- **Given:** An 8-by-8 diffusion field and an SNO configured for an 8-by-10 grid.
- **When:** Run the configured experiment.
- **Expect:** ValueError naming the model size mismatch before optimization.
- **Why:** Silent resampling would change the physical grid and the requested spectral operator.

### EX03t — test_corrupt_preparation_array_is_never_regenerated

This test aims to verify that run_training rejects a corrupted saved array without repairing data.

Method: `ExperimentRefusalTests.test_corrupt_preparation_array_is_never_regenerated`.

- **Given:** A valid preparation whose first NumPy file has one changed byte and a failing generation mock.
- **When:** Run training against that existing preparation.
- **Expect:** An array checksum error and unchanged corrupted preparation bytes.
- **Why:** Treating integrity failure as a cache miss would conceal changes to the scientific experiment.

## test_experiment_storage.py

### ES01a — test_missing_source_is_generated_inside_experiment

This test aims to verify that TrajectoryData generates missing scientific data in the experiment folder.

Method: `ExperimentStorageTests.test_missing_source_is_generated_inside_experiment`.

- **Given:** An absent external source path and an explicit six-trajectory diffusion recipe.
- **When:** Prepare a new experiment.
- **Expect:** Six records and three folds load from the experiment root, with no external source folder created.
- **Why:** A completed experiment must own its scientific arrays instead of depending on another generated location.

### ES01b — test_omitted_source_path_generates_at_experiment_root

This test aims to verify that TrajectoryData supports generation without a separate data path.

Method: `ExperimentStorageTests.test_omitted_source_path_generates_at_experiment_root`.

- **Given:** A generation recipe with data.path omitted.
- **When:** Resolve settings and prepare the experiment.
- **Expect:** A complete Datum preparation at output_dir.
- **Why:** The ordinary generated-data workflow should require only one output location.

### ES01c — test_import_preserves_scientific_artifact_bytes

This test aims to verify that TrajectoryData imports existing scientific artifacts without rewriting them.

Method: `ExperimentStorageTests.test_import_preserves_scientific_artifact_bytes`.

- **Given:** A verified preparation containing arrays, scientific metadata and saved fold CSVs.
- **When:** Prepare a new experiment using that source.
- **Expect:** Every canonical destination file has exactly the source bytes.
- **Why:** Reuse must preserve the data identity and authoritative split rather than regenerating either.

### ES01d — test_import_excludes_previous_training_artifacts

This test aims to verify that TrajectoryData imports only scientific preparation artifacts.

Method: `ExperimentStorageTests.test_import_excludes_previous_training_artifacts`.

- **Given:** A source preparation also containing an old config, run result, checkpoint and metrics folder.
- **When:** Prepare a new experiment from that source.
- **Expect:** Scientific data is copied but old training artifacts are absent and config.json describes the new run.
- **Why:** A reused experiment's trained weights and completion markers must not be mistaken for this run's results.

### ES01e — test_copy_is_independent_of_later_source_edits

This test aims to verify that TrajectoryData creates independent files rather than links to source data.

Method: `ExperimentStorageTests.test_copy_is_independent_of_later_source_edits`.

- **Given:** An experiment imported from a valid preparation.
- **When:** Overwrite a source array after the import.
- **Expect:** Destination artifact bytes remain unchanged and its records still load successfully.
- **Why:** Modifying a shared source must not silently alter an experiment that has already recorded its data identity.

### ES01f — test_setup_reads_owned_data_after_source_removal

This test aims to verify that TrajectoryData.setup reads only the experiment's preparation.

Method: `ExperimentStorageTests.test_setup_reads_owned_data_after_source_removal`.

- **Given:** Imported data followed by deletion of the original source directory.
- **When:** Set up a data module using the unchanged original configuration.
- **Expect:** Four training and four validation pairs load from the owned experiment data.
- **Why:** Every distributed rank must derive its data location from output_dir rather than a source path or rank-zero mutation.

### ES01g — test_saved_configuration_uses_relative_experiment_paths

This test aims to verify that TrajectoryData saves portable operational paths.

Method: `ExperimentStorageTests.test_saved_configuration_uses_relative_experiment_paths`.

- **Given:** Absolute requested source and experiment paths.
- **When:** Prepare the experiment and read config.json.
- **Expect:** output_dir and data.path both equal '.', while model and scientific settings are retained.
- **Why:** Moving the experiment folder must not leave its operational settings pointing to an earlier location.

### ES01h — test_request_snapshot_preserves_original_source_location

This test aims to verify that TrajectoryData records the original resolved request separately.

Method: `ExperimentStorageTests.test_request_snapshot_preserves_original_source_location`.

- **Given:** A resolved request naming a source outside output_dir.
- **When:** Prepare the experiment and read request.json.
- **Expect:** The complete original resolved configuration, including its absolute source and output paths.
- **Why:** Portable settings must not erase the provenance of an imported or originally requested data location.

### ES01i — test_preparation_does_not_mutate_caller_configuration

This test aims to verify that TrajectoryData leaves its caller's resolved configuration unchanged.

Method: `ExperimentStorageTests.test_preparation_does_not_mutate_caller_configuration`.

- **Given:** A resolved request retained by the caller before preparation.
- **When:** Generate the experiment and save portable settings.
- **Expect:** The original dictionary remains exactly equal to its independent snapshot.
- **Why:** Mutating only rank zero's configuration would make distributed ranks derive different inputs or metadata.

### ES01j — test_existing_destination_is_refused_before_any_data_operation

This test aims to verify that TrajectoryData refuses an existing experiment before copying or generating.

Method: `ExperimentStorageTests.test_existing_destination_is_refused_before_any_data_operation`.

- **Given:** An output directory containing a sentinel and both data operations patched to fail if called.
- **When:** Prepare the experiment.
- **Expect:** FileExistsError naming the existing output and unchanged sentinel contents.
- **Why:** Starting a fresh run must not overwrite or extend an existing experiment.

### ES01k — test_corrupted_source_is_refused_without_modification

This test aims to verify that TrajectoryData preserves a corrupted existing source and refuses its import.

Method: `ExperimentStorageTests.test_corrupted_source_is_refused_without_modification`.

- **Given:** A source array's bytes no longer match its saved checksum.
- **When:** Prepare an experiment with generation patched to fail if attempted.
- **Expect:** A checksum error, unchanged corrupted source bytes and no destination preparation.
- **Why:** Existing scientific data must never be repaired or regenerated silently during import.

### ES01l — test_import_checks_requested_source_before_copying

This test aims to verify that TrajectoryData rejects scientific source mismatches before import.

Method: `ExperimentStorageTests.test_import_checks_requested_source_before_copying`.

- **Given:** A verified source but a requested generation seed different from its saved seed.
- **When:** Prepare the experiment with copying patched to fail if attempted.
- **Expect:** ValueError naming data.generate.source and no output folder.
- **Why:** An experiment must not claim that copied arrays were generated from a different scientific request.

### ES01m — test_copy_manifest_must_match_verified_source_identity

This test aims to verify that TrajectoryData detects a changed preparation manifest during import.

Method: `ExperimentStorageTests.test_copy_manifest_must_match_verified_source_identity`.

- **Given:** A copy operation appends harmless JSON whitespace only to the destination preparation manifest.
- **When:** Prepare the experiment from an otherwise valid source.
- **Expect:** ValueError stating that the copied preparation differs from the verified source.
- **Why:** A semantically loadable copy must still retain the exact manifest identity recorded for its source.

### ES01n — test_failed_copy_retains_partial_artifacts_without_completion

This test aims to verify that TrajectoryData preserves an interrupted import for diagnosis.

Method: `ExperimentStorageTests.test_failed_copy_retains_partial_artifacts_without_completion`.

- **Given:** Array copying succeeds but copying a root metadata file raises OSError.
- **When:** Prepare the experiment.
- **Expect:** The error propagates, copied arrays remain and no result.json is published.
- **Why:** A partial import must be distinguishable from a completed experiment without erasing failure evidence.

### ES01o — test_moved_experiment_restores_data_and_trained_predictions

This test aims to verify that a moved experiment restores its scientific data and trained model predictions.

Method: `ExperimentStorageTests.test_moved_experiment_restores_data_and_trained_predictions`.

- **Given:** A completed imported-data experiment with saved configuration and best checkpoint.
- **When:** Remove the import source, move the experiment, rebuild from its relocated config and restore its checkpoint.
- **Expect:** Records still load and CPU predictions equal those obtained before moving the folder exactly.
- **Why:** The experiment folder must contain the data, architecture and learned state needed for later evaluation.

### ES01p — test_plot_failure_keeps_training_artifacts_without_completed_result

This test aims to verify that run_training marks completion only after saving the loss plot.

Method: `ExperimentStorageTests.test_plot_failure_keeps_training_artifacts_without_completed_result`.

- **Given:** A real one-epoch experiment whose loss-plot operation is patched to raise OSError.
- **When:** Run training to the plotting stage.
- **Expect:** Scientific data, settings, checkpoints and metric CSV remain, but no completed result.json exists.
- **Why:** A run missing a required inspection artifact must not be published as a complete experiment.

## test_fno.py

### N01a — test_every_block_uses_the_native_fourier_layer

This test aims to verify that build_fno selects native SpectralConv layers.

Method: `FNOTests.test_every_block_uses_the_native_fourier_layer`.

- **Given:** Three requested blocks, six hidden channels and modes (5, 7).
- **When:** Construct the model and inspect each spectral layer.
- **Expect:** Every layer has exactly the native SpectralConv type.
- **Why:** The Fourier-specific builder must not select a replacement spectral method.

### N01b — test_omitting_the_layer_count_builds_four_blocks

This test aims to verify that build_fno uses four blocks when n_layers is omitted.

Method: `FNOTests.test_omitting_the_layer_count_builds_four_blocks`.

- **Given:** Three input channels, two output channels, width six and modes (5, 7).
- **When:** Construct the model without passing n_layers.
- **Expect:** The model contains exactly four spectral layers.
- **Why:** The convenience API must give its default depth the documented meaning.

### N01c — test_predictions_equal_the_explicit_native_architecture

This test aims to verify that build_fno preserves the requested native prediction.

Method: `FNOTests.test_predictions_equal_the_explicit_native_architecture`.

- **Given:** Public and native models seeded with 17, three input channels, two output channels, width six, modes (5, 7), three layers and a shared 8 by 9 input.
- **When:** Evaluate both models on the deterministic sine-valued input.
- **Expect:** Their output tensors are exactly equal without a numerical tolerance.
- **Why:** Missing constructor arguments or changed surrounding blocks would alter the result.

### N01d — test_input_gradients_equal_the_native_gradients

This test aims to verify that build_fno preserves the native derivative with respect to its input.

Method: `FNOTests.test_input_gradients_equal_the_native_gradients`.

- **Given:** Equally seeded public and native models and independent copies of one 8 by 9 input.
- **When:** Differentiate each model's mean squared output with respect to its input.
- **Expect:** Both input-gradient arrays are finite and exactly equal.
- **Why:** A reusable model must remain differentiable with the same numerical derivative.

### N01e — test_parameter_gradients_equal_the_native_gradients

This test aims to verify that build_fno preserves each native parameter's gradient.

Method: `FNOTests.test_parameter_gradients_equal_the_native_gradients`.

- **Given:** Equally seeded public and native models and the same sine-valued input.
- **When:** Backpropagate the mean squared output through each model.
- **Expect:** Corresponding named parameters receive finite, exactly equal gradients.
- **Why:** Matching forward values alone does not verify that training updates the same parameters.

### N01f — test_construction_advances_the_rng_like_native_construction

This test aims to verify that build_fno consumes the same RNG stream as native FNO.

Method: `FNOTests.test_construction_advances_the_rng_like_native_construction`.

- **Given:** Public and native construction each start from PyTorch seed 17.
- **When:** Read the CPU RNG state immediately after each construction.
- **Expect:** Both resulting RNG states are exactly equal.
- **Why:** The wrapper must not reseed the experiment or add hidden random draws.

### N01g — test_serialized_state_restores_the_same_prediction

This test aims to verify that build_fno predictions survive a serialized state round trip.

Method: `FNOTests.test_serialized_state_restores_the_same_prediction`.

- **Given:** A model initialized with seed 17 and its state saved in an in-memory byte stream.
- **When:** Deserialize the trusted stream and load a copy into a freshly initialized model.
- **Expect:** Predictions on the fixed input exactly match the original model's predictions.
- **Why:** The reusable entry point must preserve the backend's checkpoint behavior.

### N01h — test_native_state_loads_without_translating_parameter_names

This test aims to verify that build_fno directly accepts an equivalent native FNO state.

Method: `FNOTests.test_native_state_loads_without_translating_parameter_names`.

- **Given:** A native model initialized with seed 17 and a separately initialized public model.
- **When:** Load a copy of the native state into the public model with strict checking.
- **Expect:** No keys are missing or unexpected, and both models make exactly the same prediction.
- **Why:** Adding a container or renaming parameters would obstruct native checkpoint reuse.

### N01i — test_unexposed_architecture_options_are_rejected

This test aims to verify that build_fno rejects keywords outside its declared architecture API.

Method: `FNOTests.test_unexposed_architecture_options_are_rejected`.

- **Given:** An extra conv_module, norm or domain_padding keyword.
- **When:** Construct the model with each extra keyword separately.
- **Expect:** TypeError names the unsupported keyword.
- **Why:** A Fourier baseline must not silently become another model or accept ignored settings.

### N01j — test_width_one_is_rejected_by_the_shared_constructor_contract

This test aims to verify that build_fno preserves the minimum hidden width requirement.

Method: `FNOTests.test_width_one_is_rejected_by_the_shared_constructor_contract`.

- **Given:** hidden_channels=1 with otherwise valid channel, mode and layer counts.
- **When:** Construct the model.
- **Expect:** ValueError states that hidden_channels must be at least two.
- **Why:** Bypassing shared validation would permit an empty channel-MLP hidden layer.

### N01k — test_odd_height_is_rejected_by_the_guarded_forward_contract

This test aims to verify that build_fno preserves the forward guard for odd heights.

Method: `FNOTests.test_odd_height_is_rejected_by_the_guarded_forward_contract`.

- **Given:** A float32 tensor with shape (2, 3, 7, 9) and the matching input channel count.
- **When:** Evaluate the public model on that tensor.
- **Expect:** ValueError explains that height must be even.
- **Why:** Returning an unguarded native model would allow the pinned backend's odd-height shift error.

## test_fourier_backend.py

### F01a — test_full_band_unit_multiplier_preserves_known_modes

This test aims to verify that native SpectralConv preserves known Fourier modes when all coefficients equal one.

Method: `FourierBackendTests.test_full_band_unit_multiplier_preserves_known_modes`.

- **Given:** Constant, signed oblique and Nyquist waves on 8x10 and 8x11 grids, with a full-band unit multiplier and no bias.
- **When:** Apply the native Fourier layer to each wave.
- **Expect:** Every output equals its supplied analytical wave within float32 roundoff.
- **Why:** Native-model equality alone could reproduce a backend frequency-shift bug; these values have an independent physical answer.

### F01b — test_cropped_multiplier_removes_an_outside_mode

This test aims to verify that native SpectralConv removes a wave beyond the declared Fourier bandwidth.

Method: `FourierBackendTests.test_cropped_multiplier_removes_an_outside_mode`.

- **Given:** A retained (1,1) wave plus an outside (3,1) or (1,3) wave on an 8x11 grid, with n_modes=(3,5).
- **When:** Apply a unit multiplier restricted to that bandwidth for each outside wave separately.
- **Expect:** Only cos(2*pi*(x+y)) remains within float32 roundoff.
- **Why:** Each spatial axis must enforce its declared bandwidth; excluding a wave outside both axes would not detect a missing crop on one axis.

### F01c — test_identity_multiplier_has_the_analytical_input_gradient

This test aims to verify that native SpectralConv differentiates the full-band identity map correctly.

Method: `FourierBackendTests.test_identity_multiplier_has_the_analytical_input_gradient`.

- **Given:** An 8x11 plane wave and a unit multiplier with no bias.
- **When:** Differentiate the mean squared output with respect to the input.
- **Expect:** The input gradient equals 2*x divided by the number of input entries.
- **Why:** A finite gradient alone does not establish the derivative needed to learn spectral layers.

## test_lagrangian.py

### L01a — test_predictor_uses_fourier_layers_and_correction_uses_sno_layers

This test aims to verify that build_lsno assigns the intended spectral layers to its two networks.

Method: `AssemblyTests.test_predictor_uses_fourier_layers_and_correction_uses_sno_layers`.

- **Given:** A model with two predictor blocks and two correction blocks.
- **When:** Inspect the spectral convolutions constructed in each network.
- **Expect:** Both predictor blocks use native SpectralConv and both correction blocks use SNOConv2d.
- **Why:** The learned transport predictor and the SNO correction have different spectral responsibilities.

### L01b — test_correction_receives_warped_fields_and_fixed_periodic_coordinates

This test aims to verify that LSNO appends four coordinates on the output grid after transporting the input.

Method: `AssemblyTests.test_correction_receives_warped_fields_and_fixed_periodic_coordinates`.

- **Given:** Three input channels and a one-column horizontal lookup translation.
- **When:** Capture the correction network's input during a forward pass.
- **Expect:** Its first three channels equal the shifted fields; its remaining channels equal sin(x), cos(x), sin(y), cos(y) on the unchanged output grid, with automatic embedding disabled.
- **Why:** Warping coordinates or appending another coordinate convention changes the correction network's location information.

### L01c — test_initial_prediction_selects_residual_channels_in_declared_order

This test aims to verify that an initialized LSNO returns the explicitly selected input channels.

Method: `AssemblyTests.test_initial_prediction_selects_residual_channels_in_declared_order`.

- **Given:** Three distinct input channels and residual_channels=(2,0).
- **When:** Evaluate the model before changing its zero-initialized projections.
- **Expect:** The two output channels equal input channels two and zero in that order within interpolation roundoff.
- **Why:** Residual selection must not infer a time-history layout or assume the final channels are the targets.

### L01d — test_repeated_residual_indices_repeat_the_requested_channel

This test aims to verify that LSNO preserves repeated residual channel indices.

Method: `AssemblyTests.test_repeated_residual_indices_repeat_the_requested_channel`.

- **Given:** residual_channels=(1,1) and three distinct input channels.
- **When:** Evaluate the initialized model.
- **Expect:** Both output channels equal input channel one within interpolation roundoff.
- **Why:** Explicit output selection may intentionally reuse one observed field and must not silently deduplicate it.

### L01e — test_disabled_residual_initializes_the_prediction_to_zero

This test aims to verify that residual_channels=None disables the direct transported-field contribution.

Method: `AssemblyTests.test_disabled_residual_initializes_the_prediction_to_zero`.

- **Given:** Nonzero input fields and a model built with residual_channels=None.
- **When:** Evaluate its zero-initialized correction network.
- **Expect:** Every prediction value is exactly zero.
- **Why:** A correction-only model must not silently add an automatically chosen input field.

### L01f — test_learned_correction_is_added_to_the_selected_transported_channels

This test aims to verify that LSNO adds the correction to the residual without changing either channel ordering.

Method: `AssemblyTests.test_learned_correction_is_added_to_the_selected_transported_channels`.

- **Given:** A one-column transport, residual_channels=(2,0), zero correction weights and correction biases (0.5,-0.25).
- **When:** Evaluate the model.
- **Expect:** The prediction is the selected shifted input plus the corresponding constant bias in each output channel.
- **Why:** This independent additive answer catches a replaced residual, misplaced correction or incorrect output channel association.

### L01g — test_auxiliary_outputs_use_the_declared_field_and_map_layouts

This test aims to verify that LSNO exposes each transport stage with an unambiguous tensor layout.

Method: `AssemblyTests.test_auxiliary_outputs_use_the_declared_field_and_map_layouts`.

- **Given:** A batch of two three-channel 8 by 10 fields and a model with two streams and two outputs.
- **When:** Request return_aux=True.
- **Expect:** Velocities have shape (2,2,2,8,10), displacement (2,2,8,10), grid (2,8,10,2), warped (2,3,8,10), and correction (2,2,8,10).
- **Why:** Training diagnostics need to distinguish stream, vector-component, field-channel and spatial axes correctly.

### L01h — test_requesting_auxiliary_outputs_does_not_change_the_prediction

This test aims to verify that LSNO diagnostics leave the prediction unchanged.

Method: `AssemblyTests.test_requesting_auxiliary_outputs_does_not_change_the_prediction`.

- **Given:** A model with both final projections set to nonzero weights and a fixed input.
- **When:** Evaluate once normally and once with return_aux=True.
- **Expect:** Both predictions are exactly equal.
- **Why:** Enabling diagnostics must not change model computation or introduce another transport pass.

### L01i — test_auxiliary_tensors_retain_their_learning_paths

This test aims to verify that LSNO returns differentiable transport and correction diagnostics.

Method: `AssemblyTests.test_auxiliary_tensors_retain_their_learning_paths`.

- **Given:** A model with nonzero predictor and correction projections.
- **When:** Backpropagate a spatially varying loss from each auxiliary tensor separately.
- **Expect:** Velocities, displacement, grid and warped fields yield finite nonzero predictor-projection gradients; correction yields a finite nonzero correction-projection gradient.
- **Why:** Callers must be able to define transport and correction objectives without reimplementing the model or receiving detached diagnostics.

### L02a — test_positive_lookup_translation_reads_the_same_next_pixel_in_every_channel

This test aims to verify that LSNO transports all input channels with the same backward lookup map.

Method: `TransportAssemblyTests.test_positive_lookup_translation_reads_the_same_next_pixel_in_every_channel`.

- **Given:** Three distinct fields and a prescribed positive horizontal velocity of one pixel per artificial time unit.
- **When:** Inspect the warped fields after the time-one transport.
- **Expect:** Every channel equals its circular shift by minus one column within 3e-6 absolute tolerance.
- **Why:** A backward lookup reads the next pixel and moves visible features left; its direction and shared-channel application must be consistent.

### L02b — test_two_half_pixel_maps_resample_the_original_field_only_after_composition

This test aims to verify that LSNO samples the scientific field once after combining its maps.

Method: `TransportAssemblyTests.test_two_half_pixel_maps_resample_the_original_field_only_after_composition`.

- **Given:** Two maps each translating half a column and an alternating-column field.
- **When:** Apply the complete transport.
- **Expect:** The result is the original field shifted by exactly one column within 1e-5 absolute tolerance.
- **Why:** Resampling the field after each half-pixel step would smooth this alternating pattern instead of preserving its integer translation.

### L02c — test_noncommuting_maps_apply_the_rightmost_map_first

This test aims to verify that LSNO composes its stream maps in the declared order.

Method: `TransportAssemblyTests.test_noncommuting_maps_apply_the_rightmost_map_first`.

- **Given:** Map zero shifts x by a row-dependent integer-pixel shear and map one shifts y by one row.
- **When:** Inspect the combined displacement for exp(v0) composed after exp(v1).
- **Expect:** The x displacement uses the shear from the next row and the y displacement equals one row.
- **Why:** These maps do not commute; applying the shear before the vertical shift would use the wrong row's displacement.

### L02d — test_noncommuting_transport_reads_the_analytical_source_pixel

This test aims to verify that LSNO's composed grid reads the correct original pixel.

Method: `TransportAssemblyTests.test_noncommuting_transport_reads_the_analytical_source_pixel`.

- **Given:** A horizontal row-dependent integer shear followed in the composition by a one-row vertical lookup shift.
- **When:** Transport distinct multichannel fields.
- **Expect:** Output (i,j) reads input row i+1 and column j+shear(i+1), with both indices wrapped periodically.
- **Why:** Checking source pixels independently connects map composition, coordinate order and the final field sampler.

### L02e — test_displacements_retain_complete_wraps_while_field_lookups_are_periodic

This test aims to verify that LSNO keeps unwrapped displacement values in its diagnostics.

Method: `TransportAssemblyTests.test_displacements_retain_complete_wraps_while_field_lookups_are_periodic`.

- **Given:** A constant x velocity of 2.2 on a period-two grid with ten columns.
- **When:** Inspect the displacement and transported field.
- **Expect:** The displacement remains 2.2, while the field is shifted by one column because the complete period wraps.
- **Why:** Wrapping displacement values would erase the meaning of the composed map even though a periodic field lookup can hide that mistake.

### L02f — test_each_batch_item_uses_its_own_transport_map

This test aims to verify that LSNO does not share the first sample's map across a batch.

Method: `TransportAssemblyTests.test_each_batch_item_uses_its_own_transport_map`.

- **Given:** Two copies of one field, with zero velocity for the first sample and one-column positive velocity for the second.
- **When:** Transport the batch together.
- **Expect:** The first field remains unchanged and the second is circularly shifted by minus one column.
- **Why:** Batched transport must preserve per-sample learned motion rather than broadcasting one predicted map.

### L02g — test_one_stream_transports_without_an_additional_map

This test aims to verify that LSNO supports a single predicted transport map.

Method: `TransportAssemblyTests.test_one_stream_transports_without_an_additional_map`.

- **Given:** A model with n_streams=1 and a prescribed one-column positive lookup velocity.
- **When:** Evaluate the complete model before changing its zero correction.
- **Expect:** The prediction equals the selected input channels circularly shifted by minus one column.
- **Why:** A single stream has no inter-map composition loop and must not require an artificial second identity map.

### L02h — test_fractional_field_lookup_uses_bicubic_interpolation

This test aims to verify that LSNO samples its final scientific field bicubically.

Method: `TransportAssemblyTests.test_fractional_field_lookup_uses_bicubic_interpolation`.

- **Given:** An alternating-column field and a prescribed positive quarter-column lookup translation.
- **When:** Inspect the transported field after composing the maps.
- **Expect:** Each original value is multiplied by 0.6875 within 1e-5 absolute tolerance, the cubic coefficient -0.75 response at one quarter pixel.
- **Why:** Integer translations cannot distinguish interpolation modes; bilinear interpolation would give the incorrect multiplier 0.5 here.

### L03a — test_correction_projection_can_learn_from_its_zero_initialization

This test aims to verify that LSNO's initially zero correction has a trainable output projection.

Method: `LearningAndCheckpointTests.test_correction_projection_can_learn_from_its_zero_initialization`.

- **Given:** An initialized model and a spatially varying linear loss on its prediction.
- **When:** Backpropagate once.
- **Expect:** The final correction weight receives a finite nonzero gradient.
- **Why:** Starting as a transported residual must not prevent the correction branch from beginning to learn.

### L03b — test_transport_projection_can_learn_through_the_residual_at_initialization

This test aims to verify that the initially stationary LSNO transport can learn through its residual branch.

Method: `LearningAndCheckpointTests.test_transport_projection_can_learn_through_the_residual_at_initialization`.

- **Given:** Zero initial stream projections, nonzero scale, nonconstant fields and a spatially varying prediction loss.
- **When:** Backpropagate through the complete model.
- **Expect:** The predictor's final projection weight receives a finite nonzero gradient.
- **Why:** The derivative must cross the final field sampler and map composition even when the current map is identity.

### L03c — test_nonzero_projection_allows_learning_in_the_predictor_fourier_layers

This test aims to verify that LSNO backpropagates through the full learned transport predictor.

Method: `LearningAndCheckpointTests.test_nonzero_projection_allows_learning_in_the_predictor_fourier_layers`.

- **Given:** Both output projections changed to nonzero weights.
- **When:** Backpropagate a spatially varying loss through prediction.
- **Expect:** The first native Fourier convolution in the predictor receives a finite nonzero gradient.
- **Why:** Differentiable curl, integration, composition and field interpolation must connect the final task to the predictor's internal weights.

### L03d — test_nonzero_projection_allows_learning_in_the_sno_correction_layers

This test aims to verify that LSNO backpropagates into its SNO spectral weights.

Method: `LearningAndCheckpointTests.test_nonzero_projection_allows_learning_in_the_sno_correction_layers`.

- **Given:** Both output projections changed to nonzero weights.
- **When:** Backpropagate a spatially varying loss through prediction.
- **Expect:** The first correction SNO convolution receives a finite nonzero gradient.
- **Why:** The correction must use trainable shearlet multipliers rather than a detached or bypassed spectral path.

### L03e — test_full_nonzero_model_preserves_input_autograd

This test aims to verify that LSNO preserves differentiation with respect to its scientific input.

Method: `LearningAndCheckpointTests.test_full_nonzero_model_preserves_input_autograd`.

- **Given:** A requires_grad input and nonzero predictor and correction projections.
- **When:** Backpropagate a spatially varying prediction loss.
- **Expect:** The input receives a finite nonzero gradient.
- **Why:** End-to-end objectives and composed models require the transport and correction to retain the input's computation graph.

### L03f — test_saved_checkpoint_replays_nonzero_transport_and_correction_exactly

This test aims to verify that an ordinary LSNO state dictionary restores its complete nonzero prediction.

Method: `LearningAndCheckpointTests.test_saved_checkpoint_replays_nonzero_transport_and_correction_exactly`.

- **Given:** A model with nonzero final projections and a fixed input.
- **When:** Save its state, load with weights_only=True into an identically configured fresh model, and evaluate both.
- **Expect:** Predictions and diagnostic displacements are exactly equal in the same CPU environment.
- **Why:** Nested neuralop metadata, shearlet buffers and predictor state must all survive the parent module's checkpoint path.

### L03g — test_checkpoint_rejects_changed_residual_channel_meaning

This test aims to verify that LSNO checkpoints reject a different residual channel selection.

Method: `LearningAndCheckpointTests.test_checkpoint_rejects_changed_residual_channel_meaning`.

- **Given:** State saved with residual_channels=(2,0) and a fresh model using (0,2) or None.
- **When:** Load the saved state.
- **Expect:** ValueError identifies a configuration mismatch despite compatible learned tensor shapes.
- **Why:** The same weights can mean a different prediction when the direct input contribution changes.

### L03h — test_checkpoint_rejects_a_changed_integration_depth

This test aims to verify that LSNO checkpoints reject a different scaling-and-squaring depth.

Method: `LearningAndCheckpointTests.test_checkpoint_rejects_a_changed_integration_depth`.

- **Given:** State saved with steps=3 and a fresh model with steps=4.
- **When:** Load the saved state.
- **Expect:** ValueError identifies the configuration mismatch.
- **Why:** Integration depth changes the transported prediction without changing parameter shapes.

### L03i — test_checkpoint_rejects_changed_predictor_smoothing

This test aims to verify that the full LSNO loader preserves the predictor's smoothing contract.

Method: `LearningAndCheckpointTests.test_checkpoint_rejects_changed_predictor_smoothing`.

- **Given:** State saved with sigma=0.5 and a fresh model with sigma=0.75.
- **When:** Load the state through the full LSNO module.
- **Expect:** ValueError identifies a predictor configuration or sigma mismatch.
- **Why:** Parent checkpoint loading must not bypass child settings that alter the generated transport velocity.

### L03j — test_checkpoint_rejects_changed_correction_depth

This test aims to verify that LSNO checkpoints require the saved correction architecture.

Method: `LearningAndCheckpointTests.test_checkpoint_rejects_changed_correction_depth`.

- **Given:** State saved from two correction blocks and a fresh model containing one correction block.
- **When:** Load the state.
- **Expect:** ValueError identifies the configuration mismatch.
- **Why:** Saved parameters must not be silently reinterpreted as a different correction network.

### L03k — test_disabled_residual_initially_blocks_predictor_projection_learning

This test aims to verify that a correction-only LSNO initially blocks learning in its transport predictor.

Method: `LearningAndCheckpointTests.test_disabled_residual_initially_blocks_predictor_projection_learning`.

- **Given:** residual_channels=None and the default zero correction projection.
- **When:** Backpropagate a spatially varying prediction loss.
- **Expect:** The predictor's final projection weight receives an exactly zero gradient.
- **Why:** Without a residual, all prediction gradients reach transport through the zero correction weights, so this initialization needs the correction to start learning first.

### L04a — test_residual_indices_require_an_ordered_list_or_tuple

This test aims to verify that build_lsno rejects ambiguous residual index containers.

Method: `ContractTests.test_residual_indices_require_an_ordered_list_or_tuple`.

- **Given:** residual_channels supplied as a scalar, a string, a set or an iterator.
- **When:** Build the model.
- **Expect:** TypeError identifies residual_channels.
- **Why:** Output channel meaning requires an explicit, reproducible order rather than implicit conversion.

### L04b — test_residual_count_must_match_output_count

This test aims to verify that build_lsno requires one residual index per output channel.

Method: `ContractTests.test_residual_count_must_match_output_count`.

- **Given:** Two output channels and residual_channels equal to (), (0,) or (0,1,2).
- **When:** Build the model.
- **Expect:** ValueError identifies residual_channels.
- **Why:** A residual channel must never be broadcast or dropped to make an incompatible output declaration fit.

### L04c — test_residual_indices_require_python_integers

This test aims to verify that build_lsno refuses noninteger residual channel indices.

Method: `ContractTests.test_residual_indices_require_python_integers`.

- **Given:** An index replaced by True, 1.0, a string or None.
- **When:** Build the model.
- **Expect:** TypeError identifies residual_channels.
- **Why:** Boolean and coerced numeric indexing can silently select the wrong scientific input channel.

### L04d — test_residual_indices_must_name_existing_nonnegative_input_channels

This test aims to verify that build_lsno rejects residual indices outside the input channel range.

Method: `ContractTests.test_residual_indices_must_name_existing_nonnegative_input_channels`.

- **Given:** Three input channels and a residual index equal to -1 or 3.
- **When:** Build the model.
- **Expect:** ValueError identifies residual_channels.
- **Why:** Negative indexing would reintroduce an implicit last-channel convention and out-of-range indices have no input meaning.

### L04e — test_integration_depth_requires_a_python_integer

This test aims to verify that build_lsno refuses noninteger integration depths.

Method: `ContractTests.test_integration_depth_requires_a_python_integer`.

- **Given:** steps supplied as True, 3.0, a string or None.
- **When:** Build the model.
- **Expect:** TypeError identifies steps.
- **Why:** The number of scaling-and-squaring stages must be an explicit count.

### L04f — test_integration_depth_stays_in_the_float32_normal_scaling_range

This test aims to verify that build_lsno rejects integration depths outside zero through 126.

Method: `ContractTests.test_integration_depth_stays_in_the_float32_normal_scaling_range`.

- **Given:** steps equal to -1 or 127.
- **When:** Build the float32 model.
- **Expect:** ValueError identifies steps.
- **Why:** Negative counts are meaningless and larger counts make the initial float32 scaling factor subnormal.

### L04g — test_spatial_axes_require_at_least_two_samples

This test aims to verify that build_lsno rejects spatial axes with only one sample.

Method: `ContractTests.test_spatial_axes_require_at_least_two_samples`.

- **Given:** size=(1,10) or size=(8,1).
- **When:** Build the model.
- **Expect:** ValueError identifies the grid size or spatial axis.
- **Why:** The transport sampler requires two-dimensional periodic grids with at least two points per axis.

### L04h — test_model_height_must_be_even

This test aims to verify that build_lsno rejects odd model heights.

Method: `ContractTests.test_model_height_must_be_even`.

- **Given:** A requested 7 by 10 grid.
- **When:** Build the complete model.
- **Expect:** ValueError identifies the even-height requirement.
- **Why:** The verified native Fourier predictor contract excludes odd-height inverse transforms.

### L04i — test_forward_requires_the_declared_fixed_grid

This test aims to verify that LSNO rejects inputs whose grid differs from its fixed shearlet bank.

Method: `ContractTests.test_forward_requires_the_declared_fixed_grid`.

- **Given:** A model built for 8 by 10 and inputs sized 6 by 10 or 8 by 12.
- **When:** Evaluate the model.
- **Expect:** ValueError identifies size or spatial shape.
- **Why:** A fixed bank and its transport configuration must not be silently reused on a different grid.

### L04j — test_forward_requires_the_declared_input_channel_count

This test aims to verify that LSNO rejects a different number of scientific input channels.

Method: `ContractTests.test_forward_requires_the_declared_input_channel_count`.

- **Given:** A model built for three input channels and a two-channel field.
- **When:** Evaluate the model.
- **Expect:** ValueError identifies the required channel count.
- **Why:** Residual indices and both networks depend on the declared input channel meaning.

### L04k — test_forward_rejects_nonfinite_scientific_inputs

This test aims to verify that LSNO rejects nonfinite input values before transport.

Method: `ContractTests.test_forward_rejects_nonfinite_scientific_inputs`.

- **Given:** A field with one NaN, positive infinity or negative infinity.
- **When:** Evaluate the model.
- **Expect:** ValueError identifies finite values as required.
- **Why:** Invalid observations must not silently propagate through map prediction and resampling.

### L04l — test_forward_requires_float32_scientific_inputs

This test aims to verify that LSNO rejects input precision outside its verified float32 contract.

Method: `ContractTests.test_forward_requires_float32_scientific_inputs`.

- **Given:** Valid-shaped inputs converted to float64, float16 or integer values.
- **When:** Evaluate the model.
- **Expect:** TypeError identifies the required dtype.
- **Why:** Generic transport precision support must not imply that the native neuralop model supports the same precision modes.

### L04m — test_builder_owns_the_mutable_residual_declaration

This test aims to verify that build_lsno copies the caller's mutable residual declaration.

Method: `ContractTests.test_builder_owns_the_mutable_residual_declaration`.

- **Given:** residual_channels=[2,0] passed to model construction.
- **When:** Change the caller list to [0,2] after construction.
- **Expect:** The model still reports residual_channels=(2,0).
- **Why:** Editing a caller's configuration container must not silently change an already constructed model's channel meaning.

### L04n — test_forward_does_not_modify_the_caller_input

This test aims to verify that LSNO leaves its caller's scientific input unchanged.

Method: `ContractTests.test_forward_does_not_modify_the_caller_input`.

- **Given:** Nonconstant input fields and nonzero predictor and correction projections.
- **When:** Run the complete forward pass with diagnostics.
- **Expect:** The input retains exactly its original values.
- **Why:** Reusing one observation across models or objectives requires transport to own its intermediate tensors.

### L04o — test_forward_does_not_draw_from_the_global_random_stream

This test aims to verify that LSNO forward evaluation consumes no random numbers.

Method: `ContractTests.test_forward_does_not_draw_from_the_global_random_stream`.

- **Given:** A constructed model with nonzero projections and a saved PyTorch RNG state.
- **When:** Run its forward pass.
- **Expect:** The global RNG state remains exactly unchanged.
- **Why:** Repeated evaluation must not alter later experiment sampling or depend on hidden stochastic transport.

### L04p — test_builder_owns_the_mutable_grid_declaration

This test aims to verify that build_lsno copies the caller's mutable grid declaration.

Method: `ContractTests.test_builder_owns_the_mutable_grid_declaration`.

- **Given:** size=[8,10] passed to model construction.
- **When:** Change the caller list to [6,12] after construction.
- **Expect:** The model still reports size=(8,10).
- **Why:** Editing a caller's grid settings must not silently change the spatial contract of an already constructed model.

### L04q — test_auxiliary_output_selection_requires_an_explicit_boolean

This test aims to verify that LSNO refuses nonboolean return_aux settings.

Method: `ContractTests.test_auxiliary_output_selection_requires_an_explicit_boolean`.

- **Given:** return_aux supplied as zero, one, a string or None.
- **When:** Evaluate the model.
- **Expect:** TypeError identifies return_aux.
- **Why:** The forward return type must not depend on Python's implicit truth-value conversion of an unrelated object.

### L04r — test_forward_rejects_nonfinite_predictions

This test aims to verify that LSNO rejects a nonfinite learned prediction even when its input is finite.

Method: `ContractTests.test_forward_rejects_nonfinite_predictions`.

- **Given:** Finite scientific inputs and a correction output bias deliberately changed to positive infinity.
- **When:** Evaluate the complete model.
- **Expect:** ValueError identifies prediction values as requiring finiteness.
- **Why:** Valid observations do not guarantee valid learned parameters, so numerical failure must not be returned as a usable prediction.

## test_lfno.py

### A01a — test_both_networks_use_native_fourier_layers_without_sno_layers

This test aims to verify that build_lfno replaces every correction spectral layer with native Fourier convolution.

Method: `FourierAblationTests.test_both_networks_use_native_fourier_layers_without_sno_layers`.

- **Given:** Two predictor blocks and two correction blocks.
- **When:** Inspect the constructed model's spectral layers.
- **Expect:** All four convolutions have exactly the native SpectralConv type and no SNOConv2d exists anywhere in the model.
- **Why:** The LFNO ablation must remove the shearlet correction while preserving the Fourier transport predictor.

### A01b — test_predictor_and_correction_use_independent_native_mode_counts

This test aims to verify that build_lfno keeps its correction modes separate from predictor_n_modes.

Method: `FourierAblationTests.test_predictor_and_correction_use_independent_native_mode_counts`.

- **Given:** Correction full-spectrum counts (6,7) and predictor full-spectrum counts (4,4).
- **When:** Inspect the native convolutions' retained frequency counts.
- **Expect:** Correction layers retain (6,4) bins and predictor layers retain (4,3) bins.
- **Why:** Neuralop converts the final axis to m//2+1 rFFT bins; swapping these two declarations changes the intended ablation.

### A01c — test_fourier_correction_receives_only_warped_fields_and_periodic_coordinates

This test aims to verify that LFNO supplies the same explicit periodic features to its Fourier correction.

Method: `FourierAblationTests.test_fourier_correction_receives_only_warped_fields_and_periodic_coordinates`.

- **Given:** Three scientific channels and an activated nonzero transport predictor.
- **When:** Capture the correction input during a complete forward pass.
- **Expect:** It contains exactly the three warped channels followed by four fixed output-grid sine/cosine channels, with native automatic embedding disabled.
- **Why:** Changing the correction basis must not introduce raw coordinates, duplicate coordinates or warp the output location features.

### A01d — test_nonzero_correction_matches_an_independently_declared_native_fno

This test aims to verify that LFNO computes the declared native Fourier correction beyond zero initialization.

Method: `FourierAblationTests.test_nonzero_correction_matches_an_independently_declared_native_fno`.

- **Given:** Nonzero transport and correction projections and an independently constructed native FNO with the declared lifting, blocks, skips and projection.
- **When:** Copy the correction parameters into that native model and evaluate both on the warped fields plus explicit periodic coordinates.
- **Expect:** The correction tensors are nonzero and exactly equal.
- **Why:** Zero outputs cannot expose missing architecture options; this comparison verifies the complete active correction computation.

### A01e — test_nonzero_transport_matches_lsno_when_predictor_state_matches

This test aims to verify that replacing the SNO correction with Fourier layers leaves learned transport unchanged.

Method: `FourierAblationTests.test_nonzero_transport_matches_lsno_when_predictor_state_matches`.

- **Given:** LSNO and LFNO with identical transport settings and explicitly copied nonzero predictor state.
- **When:** Evaluate both models with diagnostics on the same fields.
- **Expect:** Velocities are nonzero, and velocities, displacement, grid and warped fields are exactly equal between models.
- **Why:** A controlled spectral correction ablation must not alter map prediction, map integration, composition or final field resampling.

### A01f — test_initial_prediction_respects_explicit_residual_channel_order

This test aims to verify that initialized LFNO predictions use the requested input channels.

Method: `FourierAblationTests.test_initial_prediction_respects_explicit_residual_channel_order`.

- **Given:** Distinct input channels and residual_channels=(2,0) or (1,1).
- **When:** Evaluate the model before changing its zero final projections.
- **Expect:** Predictions equal the selected input channels in the requested order within 3e-6 interpolation roundoff.
- **Why:** The Fourier ablation must preserve explicit residual selection, including intentional repeated indices.

### A01g — test_disabling_the_residual_gives_a_zero_initial_prediction

This test aims to verify that residual_channels=None disables LFNO's direct transported-input contribution.

Method: `FourierAblationTests.test_disabling_the_residual_gives_a_zero_initial_prediction`.

- **Given:** Nonzero scientific input and an LFNO constructed with no residual.
- **When:** Evaluate the initialized model.
- **Expect:** The two-channel prediction is exactly zero.
- **Why:** A correction-only ablation must not silently select a default input channel for its output.

### A01h — test_fourier_correction_final_projection_starts_at_zero

This test aims to verify that build_lfno initializes its final correction projection weight and bias to zero.

Method: `FourierAblationTests.test_fourier_correction_final_projection_starts_at_zero`.

- **Given:** A newly constructed LFNO.
- **When:** Inspect the final Fourier correction projection.
- **Expect:** Every weight and bias value is exactly zero.
- **Why:** Initial predictions must begin as the selected transported residual rather than an arbitrary randomly initialized correction.

### A01i — test_equal_construction_seeds_initialize_equal_transport_predictors

This test aims to verify that LSNO and LFNO consume initialization randomness identically for their shared predictor.

Method: `FourierAblationTests.test_equal_construction_seeds_initialize_equal_transport_predictors`.

- **Given:** Both model constructions start from PyTorch seed 17 and use identical predictor settings.
- **When:** Compare their predictor state dictionaries without copying weights between models.
- **Expect:** Every predictor parameter and fixed setting is exactly equal.
- **Why:** Constructing the predictor before the differing correction cores permits controlled ablations to start from the same transport state.

### A02a — test_nonzero_model_survives_an_ordinary_weights_only_checkpoint_round_trip

This test aims to verify that LFNO restores nonzero predictions through an ordinary parent state dictionary.

Method: `LearningAndCheckpointTests.test_nonzero_model_survives_an_ordinary_weights_only_checkpoint_round_trip`.

- **Given:** Nonzero predictor and correction projections and a fixed scientific input.
- **When:** Save the model state, load with weights_only=True into a fresh equivalent model and evaluate both.
- **Expect:** Predictions and transport displacements are exactly equal in the same CPU environment.
- **Why:** Both nested neuralop networks and the fixed transport configuration must survive serialization together.

### A02b — test_checkpoint_rejects_different_full_counts_with_the_same_rfft_shape

This test aims to verify that LFNO checkpoints retain the original full-spectrum mode declaration.

Method: `LearningAndCheckpointTests.test_checkpoint_rejects_different_full_counts_with_the_same_rfft_shape`.

- **Given:** State saved with correction n_modes=(6,7) and a target constructed with (6,6); both retain four final-axis rFFT bins.
- **When:** Load the saved state into the target.
- **Expect:** ValueError identifies a configuration mismatch despite identical parameter shapes.
- **Why:** Rounded retained-bin counts must not erase the declared experiment settings from checkpoint validation.

### A02c — test_checkpoint_rejects_interchanging_fourier_and_shearlet_model_kinds

This test aims to verify that LFNO and LSNO checkpoints cannot be silently exchanged.

Method: `LearningAndCheckpointTests.test_checkpoint_rejects_interchanging_fourier_and_shearlet_model_kinds`.

- **Given:** One Fourier-correction model and one shearlet-correction model with equal external channels and transport settings.
- **When:** Attempt to load either model's state into the other.
- **Expect:** ValueError identifies the fixed model configuration mismatch in both directions.
- **Why:** Shared transport and module names do not give different spectral correction weights the same mathematical meaning.

### A02d — test_checkpoint_rejects_a_changed_fixed_grid

This test aims to verify that LFNO checkpoints require their original fixed spatial grid.

Method: `LearningAndCheckpointTests.test_checkpoint_rejects_a_changed_fixed_grid`.

- **Given:** State saved for size=(8,10) and a target with size=(8,12) but the same Fourier mode counts.
- **When:** Load the saved state.
- **Expect:** ValueError identifies the configuration mismatch.
- **Why:** Native Fourier parameter shapes can fit both grids, but the fixed-grid transport ablation declares one spatial contract.

### A02e — test_checkpoint_rejects_a_changed_correction_depth

This test aims to verify that LFNO checkpoints require the declared number of correction blocks.

Method: `LearningAndCheckpointTests.test_checkpoint_rejects_a_changed_correction_depth`.

- **Given:** State saved with two Fourier correction blocks and a target with one block.
- **When:** Load the saved state.
- **Expect:** ValueError identifies the fixed configuration mismatch.
- **Why:** Checkpoint loading must reject a changed correction architecture explicitly.

### A02f — test_checkpoint_rejects_a_changed_residual_selection

This test aims to verify that LFNO records the residual channel selection in checkpoint configuration.

Method: `LearningAndCheckpointTests.test_checkpoint_rejects_a_changed_residual_selection`.

- **Given:** State saved with residual_channels=(2,0) and a target with (0,2).
- **When:** Load the saved state.
- **Expect:** ValueError identifies the configuration mismatch despite compatible learned tensor shapes.
- **Why:** Swapping the directly added input fields changes the prediction even if every learned weight can be loaded.

### A02g — test_zero_correction_projection_can_start_learning

This test aims to verify that LFNO's zero-initialized correction projection can receive a learning signal.

Method: `LearningAndCheckpointTests.test_zero_correction_projection_can_start_learning`.

- **Given:** A freshly initialized LFNO and a spatially varying linear prediction loss.
- **When:** Backpropagate once.
- **Expect:** The final correction projection weight has a finite nonzero gradient.
- **Why:** Zero correction initialization must preserve the first optimization step's ability to change the prediction.

### A02h — test_activated_correction_backpropagates_into_fourier_spectral_weights

This test aims to verify that LFNO trains the native Fourier correction layers through its complete forward path.

Method: `LearningAndCheckpointTests.test_activated_correction_backpropagates_into_fourier_spectral_weights`.

- **Given:** Nonzero predictor and correction output projections.
- **When:** Backpropagate a spatially varying prediction loss.
- **Expect:** The first correction SpectralConv weight receives a finite nonzero gradient.
- **Why:** The active correction must be a differentiable Fourier operator rather than a detached diagnostic or bypassed branch.

### A02i — test_activated_model_backpropagates_into_the_transport_predictor

This test aims to verify that LFNO preserves the transport predictor's end-to-end learning path.

Method: `LearningAndCheckpointTests.test_activated_model_backpropagates_into_the_transport_predictor`.

- **Given:** Nonzero predictor and correction output projections.
- **When:** Backpropagate a spatially varying prediction loss.
- **Expect:** The predictor's first Fourier spectral weight receives a finite nonzero gradient.
- **Why:** Replacing the correction basis must leave learned map prediction connected to the final task objective.

### A02j — test_activated_model_preserves_input_gradients

This test aims to verify that LFNO preserves differentiation with respect to the scientific input.

Method: `LearningAndCheckpointTests.test_activated_model_preserves_input_gradients`.

- **Given:** A requires_grad input and nonzero predictor and correction projections.
- **When:** Backpropagate a spatially varying prediction loss.
- **Expect:** The input receives a finite nonzero gradient.
- **Why:** The full Fourier transport model must remain usable inside larger differentiable computations.

### A03a — test_correction_mode_declaration_requires_a_tuple_or_list

This test aims to verify that build_lfno rejects unordered or scalar correction mode declarations.

Method: `FourierFactoryContractTests.test_correction_mode_declaration_requires_a_tuple_or_list`.

- **Given:** n_modes supplied as 6, a string, a set, an iterator or None.
- **When:** Build the model.
- **Expect:** TypeError identifies n_modes.
- **Why:** Fourier axis bandwidths require the explicit ordered declaration accepted by the shared native backbone.

### A03b — test_correction_modes_require_exactly_two_axes

This test aims to verify that build_lfno rejects correction mode declarations with the wrong spatial rank.

Method: `FourierFactoryContractTests.test_correction_modes_require_exactly_two_axes`.

- **Given:** n_modes equal to (), (6,) or (6,7,8).
- **When:** Build the two-dimensional model.
- **Expect:** ValueError identifies n_modes.
- **Why:** A one-axis or three-axis bandwidth must not be reinterpreted as a valid two-dimensional correction.

### A03c — test_correction_mode_counts_require_python_integers

This test aims to verify that build_lfno rejects noninteger correction frequency counts.

Method: `FourierFactoryContractTests.test_correction_mode_counts_require_python_integers`.

- **Given:** One n_modes entry replaced by True, 6.0, a string or None.
- **When:** Build the model.
- **Expect:** TypeError identifies n_modes.
- **Why:** Silent numeric conversion would hide an ambiguous bandwidth specification.

### A03d — test_correction_mode_counts_must_be_positive

This test aims to verify that build_lfno rejects nonpositive correction bandwidths.

Method: `FourierFactoryContractTests.test_correction_mode_counts_must_be_positive`.

- **Given:** Either correction mode count replaced by zero or minus one.
- **When:** Build the model.
- **Expect:** ValueError identifies n_modes.
- **Why:** An empty or negative frequency axis is not a meaningful native Fourier correction.

### A03e — test_builder_copies_the_original_full_spectrum_mode_list

This test aims to verify that build_lfno owns its correction mode declaration independently of the caller's list.

Method: `FourierFactoryContractTests.test_builder_copies_the_original_full_spectrum_mode_list`.

- **Given:** n_modes=[6,7] passed to construction.
- **When:** Change that caller list to [2,2].
- **Expect:** Saved model configuration still records (6,7) and every correction convolution still retains (6,4) rFFT bins.
- **Why:** Later configuration edits must not mutate either the experiment metadata or the already constructed Fourier bandwidth.

### A03f — test_fourier_transport_model_retains_the_declared_fixed_grid

This test aims to verify that LFNO rejects a changed input resolution despite using native Fourier layers.

Method: `FourierFactoryContractTests.test_fourier_transport_model_retains_the_declared_fixed_grid`.

- **Given:** A model built for 8 by 10 and inputs with shape (2,3,8,12).
- **When:** Evaluate the complete model.
- **Expect:** ValueError identifies the spatial shape or size mismatch.
- **Why:** Native FNO resolution flexibility must not silently change the fixed-grid LSNO/LFNO comparison contract.

### A03g — test_fourier_builder_rejects_a_shearlet_schedule

This test aims to verify that build_lfno rejects a shearlet-specific configuration argument.

Method: `FourierFactoryContractTests.test_fourier_builder_rejects_a_shearlet_schedule`.

- **Given:** shears=(1,) supplied with otherwise valid LFNO arguments.
- **When:** Build the model.
- **Expect:** TypeError identifies the unsupported shears keyword.
- **Why:** The Fourier ablation has no directional bank and must not silently ignore a setting that implies one.

### A03h — test_fourier_correction_requires_an_explicit_mode_declaration

This test aims to verify that build_lfno requires the caller to choose correction Fourier modes.

Method: `FourierFactoryContractTests.test_fourier_correction_requires_an_explicit_mode_declaration`.

- **Given:** All required scientific and residual settings but no n_modes argument.
- **When:** Build the model.
- **Expect:** TypeError identifies the missing n_modes argument.
- **Why:** A Fourier bandwidth must be explicit rather than inferred from the grid or copied from the transport predictor.

## test_loss_curves.py

### LC01a — test_plot_preserves_losses_and_sorts_epochs

This test aims to verify that plot_training_losses plots the exact observed values in increasing epoch order.

Method: `LossCurveTests.test_plot_preserves_losses_and_sorts_epochs`.

- **Given:** CSV rows for epochs two, zero and one with train losses 0.25, 4 and 1 and validation losses 0.5, 5 and 2.
- **When:** Read the plotted line coordinates.
- **Expect:** Epochs are [0,1,2], train values are [4,1,0.25] and validation values are [5,2,0.5] exactly.
- **Why:** Sorting must preserve logged values without smoothing or recomputing the training objective.

### LC01b — test_sparse_metric_rows_form_separate_series

This test aims to verify that plot_training_losses combines separate train and validation rows by their own epochs.

Method: `LossCurveTests.test_sparse_metric_rows_form_separate_series`.

- **Given:** Epoch zero and one losses are saved in separate train-only and validation-only CSV rows.
- **When:** Plot the CSV.
- **Expect:** Train values [3,1] and validation values [4,2] each appear at epochs [0,1].
- **Why:** Lightning may flush validation and training epoch metrics in distinct sparse rows.

### LC01c — test_missing_metric_epochs_remain_missing

This test aims to verify that plot_training_losses does not invent loss observations for missing epochs.

Method: `LossCurveTests.test_missing_metric_epochs_remain_missing`.

- **Given:** Train observations at epochs zero and two and one validation observation at epoch one.
- **When:** Inspect both plotted series.
- **Expect:** Train x coordinates remain [0,2] and validation x coordinates remain [1].
- **Why:** Filling gaps would misrepresent unobserved validation or training losses as measured data.

### LC01d — test_single_epoch_and_zero_losses_are_visible

This test aims to verify that plot_training_losses retains zero-valued losses from a single completed epoch.

Method: `LossCurveTests.test_single_epoch_and_zero_losses_are_visible`.

- **Given:** Both losses are zero at epoch zero.
- **When:** Plot the one-row CSV.
- **Expect:** Each series has one point at (0,0) and a visible point marker.
- **Why:** A one-epoch experiment or exact zero error must not disappear from the inspection artifact.

### LC01e — test_loss_setting_labels_the_observed_objective

This test aims to verify that plot_training_losses labels MSE and MAE correctly without changing values.

Method: `LossCurveTests.test_loss_setting_labels_the_observed_objective`.

- **Given:** Train loss three and validation loss four at epoch zero.
- **When:** Plot separately with loss mse and mae.
- **Expect:** The y label names mean squared or mean absolute error, the x label is Epoch, and line names distinguish Train and Validation.
- **Why:** Readers must know the objective and role represented by each saved curve.

### LC01f — test_png_can_be_rendered_without_pyplot

This test aims to verify that plot_training_losses returns a figure that can render a valid PNG headlessly.

Method: `LossCurveTests.test_png_can_be_rendered_without_pyplot`.

- **Given:** Two epochs with finite train and validation losses and pyplot.show patched to fail if called.
- **When:** Plot, save the returned figure to an in-memory PNG and decode the image.
- **Expect:** A PNG with positive dimensions is decoded without opening a display.
- **Why:** Experiment artifacts must render on headless training workers.

### LC01g — test_plot_does_not_change_backend_or_register_figures

This test aims to verify that plot_training_losses leaves global Matplotlib display state unchanged.

Method: `LossCurveTests.test_plot_does_not_change_backend_or_register_figures`.

- **Given:** An existing backend and pyplot figure registry before plotting a valid one-epoch CSV.
- **When:** Create the loss figure.
- **Expect:** Both backend name and registered pyplot figure numbers remain unchanged.
- **Why:** A training artifact helper must not interfere with a notebook's display configuration.

### LC01h — test_plot_does_not_write_artifacts_implicitly

This test aims to verify that plot_training_losses neither edits its CSV nor creates files automatically.

Method: `LossCurveTests.test_plot_does_not_write_artifacts_implicitly`.

- **Given:** A directory containing only one valid metrics.csv file.
- **When:** Create a loss plot without calling savefig.
- **Expect:** The directory still contains only the unchanged CSV bytes.
- **Why:** The caller must own artifact publication and destination selection.

### LC01i — test_unrelated_columns_and_empty_metric_rows_are_ignored

This test aims to verify that plot_training_losses ignores logger rows that contain no loss observation.

Method: `LossCurveTests.test_unrelated_columns_and_empty_metric_rows_are_ignored`.

- **Given:** Extra step and learning-rate columns, one row with no epoch or losses, and one valid loss row.
- **When:** Plot the CSV.
- **Expect:** Only the losses three and four at epoch zero appear.
- **Why:** Auxiliary logger metrics must not be mistaken for missing loss observations.

### LC01j — test_missing_required_columns_are_rejected

This test aims to verify that plot_training_losses rejects CSV headers lacking epoch, train_loss or val_loss.

Method: `LossCurveTests.test_missing_required_columns_are_rejected`.

- **Given:** An empty CSV or a header missing one required column.
- **When:** Attempt to plot each file.
- **Expect:** ValueError names all three required columns.
- **Why:** Guessing column meanings could present unrelated metrics as training losses.

### LC01k — test_duplicate_column_names_are_rejected

This test aims to verify that plot_training_losses rejects repeated CSV column names.

Method: `LossCurveTests.test_duplicate_column_names_are_rejected`.

- **Given:** A header containing train_loss twice with different values in the same row.
- **When:** Attempt to plot the file.
- **Expect:** ValueError identifies nonunique column names.
- **Why:** Dictionary parsing would otherwise silently discard one conflicting value.

### LC01l — test_nonfinite_losses_are_rejected

This test aims to verify that plot_training_losses rejects nonfinite observed losses.

Method: `LossCurveTests.test_nonfinite_losses_are_rejected`.

- **Given:** A train or validation loss encoded as nan, inf, -inf or an overflowing exponent.
- **When:** Attempt to plot each file.
- **Expect:** ValueError identifies the affected metric and its finite-value requirement.
- **Why:** Invalid numerical observations must remain explicit errors instead of disappearing from a plot.

### LC01m — test_negative_losses_are_rejected

This test aims to verify that plot_training_losses rejects negative losses.

Method: `LossCurveTests.test_negative_losses_are_rejected`.

- **Given:** Either MSE or MAE log series contains loss -0.01.
- **When:** Attempt to plot it.
- **Expect:** ValueError requires a nonnegative loss.
- **Why:** Both supported objectives are nonnegative, so a negative observation indicates invalid data.

### LC01n — test_nonnumeric_losses_are_rejected

This test aims to verify that plot_training_losses rejects text in an observed loss cell.

Method: `LossCurveTests.test_nonnumeric_losses_are_rejected`.

- **Given:** A train or validation loss cell contains the text failed.
- **When:** Attempt to plot the file.
- **Expect:** ValueError identifies the affected metric as nonnumeric.
- **Why:** A failed measurement must not be silently treated as an absent observation.

### LC01o — test_noninteger_epochs_are_rejected

This test aims to verify that plot_training_losses requires an integer epoch for every observed loss row.

Method: `LossCurveTests.test_noninteger_epochs_are_rejected`.

- **Given:** A loss row has an empty, fractional, infinite or text epoch cell.
- **When:** Attempt to plot each file.
- **Expect:** ValueError states that epoch must be an integer.
- **Why:** Loss observations need an unambiguous completed-epoch coordinate.

### LC01p — test_negative_epochs_are_rejected

This test aims to verify that plot_training_losses rejects negative epoch indices.

Method: `LossCurveTests.test_negative_epochs_are_rejected`.

- **Given:** Finite losses are recorded at epoch minus one.
- **When:** Attempt to plot the CSV.
- **Expect:** ValueError states that epoch must be nonnegative.
- **Why:** Training epochs use zero-based nonnegative indices.

### LC01q — test_duplicate_metric_epoch_observations_are_rejected

This test aims to verify that plot_training_losses rejects two observations of the same metric at one epoch.

Method: `LossCurveTests.test_duplicate_metric_epoch_observations_are_rejected`.

- **Given:** Train or validation loss is recorded twice at epoch zero, with identical or different values.
- **When:** Attempt to plot each CSV.
- **Expect:** ValueError names the duplicate metric and epoch zero.
- **Why:** Choosing or averaging duplicate rows would invent an undocumented aggregation policy.

### LC01r — test_both_metrics_need_at_least_one_observation

This test aims to verify that plot_training_losses rejects a completely absent train or validation series.

Method: `LossCurveTests.test_both_metrics_need_at_least_one_observation`.

- **Given:** A header-only CSV or a CSV containing observations of only one metric.
- **When:** Attempt to plot the file.
- **Expect:** ValueError names a metric needing at least one observation.
- **Why:** A train-versus-validation plot must not imply that an entirely missing series was recorded.

### LC01s — test_row_width_must_match_header

This test aims to verify that plot_training_losses rejects rows with missing or extra CSV cells.

Method: `LossCurveTests.test_row_width_must_match_header`.

- **Given:** A three-column header followed by a two-cell or four-cell loss row.
- **When:** Attempt to plot the file.
- **Expect:** ValueError states that the row does not match its header.
- **Why:** A truncated or shifted CSV row must not be interpreted as a valid loss observation.

### LC01t — test_unsupported_objective_label_is_rejected

This test aims to verify that plot_training_losses rejects unsupported objective names.

Method: `LossCurveTests.test_unsupported_objective_label_is_rejected`.

- **Given:** A valid CSV and loss set to rmse, null or an integer.
- **When:** Request the plot.
- **Expect:** ValueError identifies mse and mae as the supported labels.
- **Why:** An incorrect objective label would misstate the saved values' meaning.

### LC01u — test_module_import_does_not_import_matplotlib

This test aims to verify that importing loss_curves does not import Matplotlib before plotting.

Method: `LossCurveTests.test_module_import_does_not_import_matplotlib`.

- **Given:** A fresh Python process importing the visualization implementation from the package source.
- **When:** Inspect its imported module names without constructing a plot.
- **Expect:** No matplotlib module is loaded.
- **Why:** Optional plotting must not initialize a rendering backend during ordinary package imports.

## test_modules.py

### M01b — test_model_imports_work_without_optional_dependencies

This test aims to verify that importing and constructing models does not require Lightning, Datum or Matplotlib.

Method: `ModuleOrganizationTests.test_model_imports_work_without_optional_dependencies`.

- **Given:** A fresh interpreter whose import finder raises ImportError for lightning, pytorch_lightning, datum and matplotlib.
- **When:** Import the public model builders and construct a small FNO.
- **Expect:** Construction succeeds and spectralop.training has not been imported.
- **Why:** Optional training, data generation and plotting must not become dependencies of reusable model construction.

### M01c — test_layer_imports_do_not_load_models

This test aims to verify that reusable layers do not import complete Spectralop models.

Method: `ModuleOrganizationTests.test_layer_imports_do_not_load_models`.

- **Given:** A fresh interpreter with no Spectralop modules loaded.
- **When:** Import the shearlet bank, SNO convolution, periodic transport and local U-Net modules.
- **Expect:** No spectralop.models or spectralop.training module appears in sys.modules.
- **Why:** Reusing a layer must not depend on an unrelated complete model or training adapter.

## test_optimizer_settings.py

### OP01a — test_default_optimizer_settings

This test aims to verify that optimizer_config selects AdamW with explicit numerical defaults.

Method: `OptimizerConfigurationTests.test_default_optimizer_settings`.

- **Given:** No optimizer settings.
- **When:** Resolve the configuration.
- **Expect:** Exactly name='adamw', lr=0.001 and weight_decay=0.0, without a scheduler.
- **Why:** Omitted settings must have a documented and reproducible meaning.

### OP01b — test_adam_defaults_have_no_decay_option

This test aims to verify that optimizer_config resolves Adam without introducing weight decay.

Method: `OptimizerConfigurationTests.test_adam_defaults_have_no_decay_option`.

- **Given:** name='adam' and no other settings.
- **When:** Resolve the configuration.
- **Expect:** Exactly name='adam' and lr=0.001.
- **Why:** Adam and decoupled AdamW decay are distinct requested optimizers.

### OP01c — test_optimizer_options_require_dictionary

This test aims to verify that optimizer_config rejects non-dictionary options.

Method: `OptimizerConfigurationTests.test_optimizer_options_require_dictionary`.

- **Given:** A list, a string or a boolean instead of an options dictionary.
- **When:** Resolve each optimizer configuration.
- **Expect:** TypeError naming optimizer.
- **Why:** Unstructured values cannot explicitly name optimizer settings.

### OP01d — test_unknown_optimizer_options_are_rejected

This test aims to verify that optimizer_config rejects unrecognized setting names.

Method: `OptimizerConfigurationTests.test_unknown_optimizer_options_are_rejected`.

- **Given:** An optimizer dictionary containing 'learning_rate' instead of 'lr'.
- **When:** Resolve the configuration.
- **Expect:** ValueError naming the unknown key.
- **Why:** A misspelled setting must not silently leave the learning rate at its default.

### OP01e — test_unknown_optimizer_name_is_rejected

This test aims to verify that optimizer_config accepts only Adam and AdamW names.

Method: `OptimizerConfigurationTests.test_unknown_optimizer_name_is_rejected`.

- **Given:** Names 'sgd', 'Adam', None or a list.
- **When:** Resolve each optimizer configuration.
- **Expect:** ValueError naming optimizer.name.
- **Why:** A different optimization rule must never be selected implicitly.

### OP01f — test_adam_rejects_weight_decay

This test aims to verify that optimizer_config rejects weight_decay under Adam.

Method: `OptimizerConfigurationTests.test_adam_rejects_weight_decay`.

- **Given:** name='adam' with weight_decay=0 or 0.2.
- **When:** Resolve the configuration.
- **Expect:** ValueError requiring AdamW for the decay option.
- **Why:** The same key must not switch between coupled and decoupled regularization.

### OP01g — test_plateau_defaults_are_explicit

This test aims to verify that optimizer_config fills the declared plateau scheduler defaults.

Method: `OptimizerConfigurationTests.test_plateau_defaults_are_explicit`.

- **Given:** scheduler={'name': 'plateau'}.
- **When:** Resolve the optimizer configuration.
- **Expect:** Scheduler factor=0.5, patience=20 and min_lr=1e-6.
- **Why:** Scheduling behavior must be saved even when the caller omits numerical options.

### OP01h — test_scheduler_requires_dictionary

This test aims to verify that optimizer_config rejects non-dictionary scheduler settings.

Method: `OptimizerConfigurationTests.test_scheduler_requires_dictionary`.

- **Given:** scheduler is None, a list or the string 'plateau'.
- **When:** Resolve the optimizer configuration.
- **Expect:** TypeError naming scheduler.
- **Why:** Omit the scheduler key to disable scheduling; malformed values must not be treated as absence.

### OP01i — test_scheduler_rejects_unknown_options

This test aims to verify that optimizer_config rejects unknown scheduler keys.

Method: `OptimizerConfigurationTests.test_scheduler_rejects_unknown_options`.

- **Given:** A plateau scheduler with an unsupported 'period' setting.
- **When:** Resolve the optimizer configuration.
- **Expect:** ValueError naming period.
- **Why:** Ignoring a scheduling option would change the requested learning-rate sequence.

### OP01j — test_scheduler_requires_plateau_name

This test aims to verify that optimizer_config requires an explicit plateau scheduler name.

Method: `OptimizerConfigurationTests.test_scheduler_requires_plateau_name`.

- **Given:** An empty scheduler dictionary or name='cosine'.
- **When:** Resolve the optimizer configuration.
- **Expect:** ValueError naming scheduler.name.
- **Why:** Scheduler selection must not be inferred from an incomplete dictionary.

### OP01k — test_scheduler_factor_requires_real_number

This test aims to verify that optimizer_config rejects ambiguous scheduler-factor types.

Method: `OptimizerConfigurationTests.test_scheduler_factor_requires_real_number`.

- **Given:** factor=True, a string, None or a complex number.
- **When:** Resolve a plateau scheduler.
- **Expect:** TypeError naming factor.
- **Why:** A reduction factor must not be obtained by implicit conversion.

### OP01l — test_scheduler_factor_is_between_zero_and_one

This test aims to verify that optimizer_config requires a finite reduction factor strictly between zero and one.

Method: `OptimizerConfigurationTests.test_scheduler_factor_is_between_zero_and_one`.

- **Given:** factor=0, -0.1, 1, 2, NaN or infinity.
- **When:** Resolve a plateau scheduler.
- **Expect:** ValueError naming factor.
- **Why:** Plateau updates must reduce the learning rate without zeroing it in one step.

### OP01m — test_scheduler_patience_requires_integer

This test aims to verify that optimizer_config requires an integer scheduler patience.

Method: `OptimizerConfigurationTests.test_scheduler_patience_requires_integer`.

- **Given:** patience=True, 1.5 or '2'.
- **When:** Resolve a plateau scheduler.
- **Expect:** TypeError naming patience.
- **Why:** Counting validation observations requires an explicit integer count.

### OP01n — test_scheduler_patience_cannot_be_negative

This test aims to verify that optimizer_config rejects negative scheduler patience.

Method: `OptimizerConfigurationTests.test_scheduler_patience_cannot_be_negative`.

- **Given:** patience=-1.
- **When:** Resolve a plateau scheduler.
- **Expect:** ValueError naming patience.
- **Why:** A negative number of tolerated observations has no supported scheduling meaning.

### OP01o — test_scheduler_minimum_requires_real_number

This test aims to verify that optimizer_config rejects ambiguous minimum-learning-rate types.

Method: `OptimizerConfigurationTests.test_scheduler_minimum_requires_real_number`.

- **Given:** min_lr=True, a string, None or a complex number.
- **When:** Resolve a plateau scheduler.
- **Expect:** TypeError naming min_lr.
- **Why:** A numerical floor must not depend on implicit conversion.

### OP01p — test_scheduler_minimum_is_finite_and_nonnegative

This test aims to verify that optimizer_config rejects a negative or nonfinite minimum learning rate.

Method: `OptimizerConfigurationTests.test_scheduler_minimum_is_finite_and_nonnegative`.

- **Given:** min_lr=-0.1, NaN or either infinity.
- **When:** Resolve a plateau scheduler.
- **Expect:** ValueError naming min_lr.
- **Why:** The optimizer must retain a usable finite nonnegative lower bound.

### OP01q — test_scheduler_minimum_cannot_exceed_initial_rate

This test aims to verify that optimizer_config rejects a scheduler floor above the initial learning rate.

Method: `OptimizerConfigurationTests.test_scheduler_minimum_cannot_exceed_initial_rate`.

- **Given:** lr=0.001 and min_lr=0.01.
- **When:** Resolve a plateau scheduler.
- **Expect:** ValueError identifying the inconsistent minimum.
- **Why:** A learning-rate reduction cannot meaningfully honor a higher floor.

### OP01r — test_optimizer_config_owns_nested_scheduler_settings

This test aims to verify that optimizer_config returns an independent nested configuration.

Method: `OptimizerConfigurationTests.test_optimizer_config_owns_nested_scheduler_settings`.

- **Given:** A caller dictionary with plateau patience=3 and a saved copy.
- **When:** Resolve settings, then change the caller's nested patience to 9.
- **Expect:** Resolving adds no keys to the caller, and resolved patience stays 3.
- **Why:** Mutating reusable input dictionaries must not change an already configured run.

### OP02a — test_adam_uses_requested_learning_rate

This test aims to verify that configure_optimizer constructs the requested Adam optimizer.

Method: `OptimizerConstructionTests.test_adam_uses_requested_learning_rate`.

- **Given:** A trainable matrix and name='adam', lr=0.03.
- **When:** Construct the optimizer.
- **Expect:** The exact Adam class with lr=0.03 and weight_decay=0.
- **Why:** Accepting a name is insufficient if construction still always selects AdamW.

### OP02b — test_adamw_decays_matrix_weights

This test aims to verify that configure_optimizer applies decoupled AdamW decay to a matrix weight.

Method: `OptimizerConstructionTests.test_adamw_decays_matrix_weights`.

- **Given:** A matrix of ones with zero gradient, lr=0.1 and weight_decay=0.2.
- **When:** Perform one AdamW step.
- **Expect:** Every value becomes 1*(1-0.1*0.2)=0.98 within float32 rounding.
- **Why:** Inspecting group dictionaries alone does not prove that the declared decay changes weights.

### OP02c — test_adamw_exempts_scalar_and_vector_parameters

This test aims to verify that configure_optimizer exempts scalar and vector parameters from decay.

Method: `OptimizerConstructionTests.test_adamw_exempts_scalar_and_vector_parameters`.

- **Given:** Trainable scalar and vector gates of ones with zero gradients and requested decay 0.2.
- **When:** Perform one AdamW step.
- **Expect:** Both gates remain exactly one.
- **Why:** Small modulation gates use the explicitly documented no-decay policy.

### OP02d — test_adamw_exempts_broadcast_bias_parameters

This test aims to verify that configure_optimizer exempts bias-named parameters regardless of rank.

Method: `OptimizerConstructionTests.test_adamw_exempts_broadcast_bias_parameters`.

- **Given:** A trainable spectral_bias of shape (1,2,1,1) and relative_bias of shape (2,2).
- **When:** Construct AdamW with weight_decay=0.2.
- **Expect:** Both parameters belong to a zero-decay group.
- **Why:** Spectral and relative biases need not be one-dimensional.

### OP02e — test_adamw_exempts_normalization_matrices

This test aims to verify that configure_optimizer exempts normalization parameters even when they are matrices.

Method: `OptimizerConstructionTests.test_adamw_exempts_normalization_matrices`.

- **Given:** LayerNorm over shape (2,3), whose affine weight has rank two.
- **When:** Construct AdamW with weight_decay=0.2.
- **Expect:** Every normalization parameter belongs to a zero-decay group.
- **Why:** Tensor rank alone cannot distinguish normalized affine scales from regular matrix weights.

### OP02f — test_adamw_decays_complex_fourier_weights

This test aims to verify that configure_optimizer retains AdamW decay for complex matrix weights.

Method: `OptimizerConstructionTests.test_adamw_decays_complex_fourier_weights`.

- **Given:** A complex64 matrix equal to 1+2j, zero gradients, lr=0.1 and decay=0.2.
- **When:** Perform one AdamW step.
- **Expect:** Both real and imaginary parts are multiplied by 0.98 within float32 rounding.
- **Why:** Native Fourier parameters must participate in regularization without casting to real tensors.

### OP02g — test_configure_optimizer_requires_model

This test aims to verify that configure_optimizer rejects objects without a PyTorch model contract.

Method: `OptimizerConstructionTests.test_configure_optimizer_requires_model`.

- **Given:** None, a dictionary or a list in place of model.
- **When:** Construct an optimizer directly.
- **Expect:** TypeError naming model.
- **Why:** The reusable builder must report its own contract before accessing model parameters.

### OP02h — test_optimizer_requires_trainable_parameters

This test aims to verify that configure_optimizer rejects models with no trainable parameters.

Method: `OptimizerConstructionTests.test_optimizer_requires_trainable_parameters`.

- **Given:** A frozen linear layer requested with Adam or AdamW.
- **When:** Construct either optimizer directly.
- **Expect:** ValueError naming the trainable-parameter requirement.
- **Why:** A standalone optimizer builder must not create an unusable empty optimizer.

### OP02i — test_plateau_scheduler_follows_validation_observations

This test aims to verify that configure_optimizer reduces the learning rate after the specified plateau patience.

Method: `OptimizerConstructionTests.test_plateau_scheduler_follows_validation_observations`.

- **Given:** lr=0.1, factor=0.5, patience=1, min_lr=0.04 and validation losses [1,1,1,1,1].
- **When:** Step the returned scheduler once per loss observation.
- **Expect:** Learning rates [0.1,0.1,0.05,0.05,0.04].
- **Why:** The numerical scheduling policy must honor both its tolerated observations and its lower bound.

### OP02j — test_plateau_scheduler_monitors_validation_loss

This test aims to verify that configure_optimizer tells Lightning to monitor val_loss.

Method: `OptimizerConstructionTests.test_plateau_scheduler_monitors_validation_loss`.

- **Given:** An optimizer with the plateau scheduler enabled.
- **When:** Inspect its Lightning scheduler declaration.
- **Expect:** monitor='val_loss'.
- **Why:** Scheduling on training loss would use a different decision signal than validation.

## test_package.py

### P01a — test_wheel_preserves_native_fno_output

This test aims to verify that the installed wheel produces the same values as the declared native FNO architecture.

Method: `PackageTests.test_wheel_preserves_native_fno_output`.

- **Given:** A wheel built from the package, installed outside the checkout, and an index-coded 8x9 input.
- **When:** Construct spectralop.models.backbone.build_operator and native instance-normalized FNO with seed 17 and identical dimensions.
- **Expect:** Their outputs are exactly equal when importing only the installed package.
- **Why:** Source-tree tests cannot detect a wheel missing the public implementation or packaging stale code.

### P01b — test_source_archive_rebuild_preserves_native_fno_output

This test aims to verify that a wheel rebuilt from the source archive preserves the public operator's numerical result.

Method: `PackageTests.test_source_archive_rebuild_preserves_native_fno_output`.

- **Given:** The source archive unpacked outside the checkout and rebuilt into an installed wheel.
- **When:** Compare spectralop.models.backbone.build_operator and native instance-normalized FNO with identical seed, dimensions and an 8x9 input.
- **Expect:** Their outputs are exactly equal using the rebuilt installation.
- **Why:** A working direct wheel does not prove the source archive contains everything needed to rebuild it.

### P01c — test_source_archive_contains_policy_and_test_rationales

This test aims to verify that the source archive includes the project's correctness documentation and executable checks.

Method: `PackageTests.test_source_archive_contains_policy_and_test_rationales`.

- **Given:** The newly built source archive.
- **When:** Inspect its member paths relative to the archive root.
- **Expect:** README, project plan, code policy, test guide, case catalog and every test module are present.
- **Why:** A distributed source release must retain the evidence and rationale needed to review or rerun its checks.

### P02a — test_wheel_preserves_build_fno_output

This test aims to verify that build_fno works from the installed wheel.

Method: `PackageTests.test_wheel_preserves_build_fno_output`.

- **Given:** A wheel installed outside the checkout and an index-coded 8x9 input.
- **When:** Construct build_fno and native instance-normalized FNO with seed 17 and identical dimensions.
- **Expect:** Their outputs are exactly equal using spectralop.models.fno from the installation.
- **Why:** The model module must be included in the wheel and retain its numerical behavior.

### P02b — test_source_archive_rebuild_preserves_build_fno_output

This test aims to verify that build_fno works after rebuilding the source archive.

Method: `PackageTests.test_source_archive_rebuild_preserves_build_fno_output`.

- **Given:** The source archive rebuilt into a wheel and installed outside the checkout.
- **When:** Compare build_fno and native instance-normalized FNO with seed 17 and an index-coded 8x9 input.
- **Expect:** Their outputs are exactly equal using spectralop.models.fno from the rebuilt installation.
- **Why:** A source release must contain the model module and its dependencies so rebuilding preserves behavior.

### P03a — test_wheel_preserves_shearlet_bank_landmarks

This test aims to verify that installed build_shearlet_bank retains its log-radius lowpass.

Method: `PackageTests.test_wheel_preserves_shearlet_bank_landmarks`.

- **Given:** A locally built wheel installed outside the checkout.
- **When:** Build a bank with shears=(1,) on an 8x8 grid.
- **Expect:** The lowpass window and its constant basis term equal one at radius 1 and zero at radius 2.
- **Why:** Packaging must preserve the analytical lowpass and the basis used by the spectral layer.

### P03b — test_source_archive_rebuild_preserves_shearlet_bank_landmarks

This test aims to verify that build_shearlet_bank retains its log-radius lowpass after a source rebuild.

Method: `PackageTests.test_source_archive_rebuild_preserves_shearlet_bank_landmarks`.

- **Given:** A wheel rebuilt from the source archive and installed outside the checkout.
- **When:** Build a bank with shears=(1,) on an 8x8 grid.
- **Expect:** The lowpass window and its constant basis term equal one at radius 1 and zero at radius 2.
- **Why:** The source artifact must rebuild the analytical lowpass and its corresponding spectral basis.

### P04a — test_wheel_preserves_sno_identity

This test aims to verify that installed SNOConv2d reproduces an input with identity weights.

Method: `PackageTests.test_wheel_preserves_sno_identity`.

- **Given:** A directly built wheel installed outside the checkout and a two-channel 7x9 input.
- **When:** Set every constant-basis matrix to identity and all other matrices to zero.
- **Expect:** The installed layer returns the input within float32 FFT roundoff.
- **Why:** A wheel must contain the SNO bank, basis and layer needed for the known identity multiplier.

### P04b — test_source_archive_rebuild_preserves_sno_identity

This test aims to verify that SNOConv2d retains identity behavior after a source rebuild.

Method: `PackageTests.test_source_archive_rebuild_preserves_sno_identity`.

- **Given:** A source archive rebuilt and installed outside the checkout and a two-channel 7x9 input.
- **When:** Set each constant-basis matrix to identity and the remaining matrices to zero.
- **Expect:** The installed layer returns the input within float32 FFT roundoff.
- **Why:** A source release must rebuild all SNO numerical components, including odd-width handling.

### P04c — test_wheel_preserves_sno_model_output

This test aims to verify that installed build_sno matches an explicitly constructed neuralop model.

Method: `PackageTests.test_wheel_preserves_sno_model_output`.

- **Given:** A directly built wheel, two equally seeded models with SNO layers and an 8x9 input.
- **When:** Compare build_sno with native FNO configured with the same SNO factory and instance normalization.
- **Expect:** Predictions are exactly equal using the installed package.
- **Why:** Packaging must preserve the complete public SNO model construction, not just the standalone layer.

### P04d — test_source_archive_rebuild_preserves_sno_model_output

This test aims to verify that build_sno matches neuralop after rebuilding its source archive.

Method: `PackageTests.test_source_archive_rebuild_preserves_sno_model_output`.

- **Given:** A source-rebuilt installation, two equally seeded SNO models and an 8x9 input.
- **When:** Compare build_sno with native FNO configured with the same SNO factory and instance normalization.
- **Expect:** Predictions are exactly equal using the rebuilt package.
- **Why:** Rebuilding a source release must retain the public model factory and its integration settings.

### P05a — test_wheel_preserves_periodic_transport

This test aims to verify that installed transport functions produce a one-pixel periodic translation.

Method: `PackageTests.test_wheel_preserves_periodic_transport`.

- **Given:** A wheel installed outside the checkout, an index-coded 8x10 float64 field and constant x velocity 2/10.
- **When:** Exponentiate the velocity, compose with identity displacement and sample bicubically at the resulting map.
- **Expect:** The installed functions shift every row left by one pixel, wrapping the first column to the last.
- **Why:** A wheel must include the numerical transport module and preserve its coordinate convention; tolerance 2e-12 allows interpolation roundoff.

### P05b — test_source_archive_rebuild_preserves_periodic_transport

This test aims to verify that a source-rebuilt installation preserves a one-pixel periodic translation.

Method: `PackageTests.test_source_archive_rebuild_preserves_periodic_transport`.

- **Given:** A wheel rebuilt from the source archive, an index-coded 8x10 float64 field and constant x velocity 2/10.
- **When:** Use the installed exponentiation, composition and bicubic sampling functions to transport the field.
- **Expect:** Every row shifts left by one pixel with periodic wrapping, within absolute tolerance 2e-12.
- **Why:** A direct wheel passing does not prove the source archive can rebuild the same transport implementation.

### P06a — test_wheel_preserves_predictor_zero_velocities

This test aims to verify that the installed predictor starts with three zero velocities.

Method: `PackageTests.test_wheel_preserves_predictor_zero_velocities`.

- **Given:** A directly built wheel installed outside the checkout and an index-coded two-channel 8x9 field.
- **When:** Construct StreamFunctionPredictor with three streams and evaluate the field.
- **Expect:** Its output equals a zero tensor of shape (1,3,2,8,9) exactly.
- **Why:** The wheel must include the predictor and its dependency changes needed to start subsequent transport at identity.

### P06b — test_source_archive_rebuild_preserves_predictor_zero_velocities

This test aims to verify that a source-rebuilt predictor starts with three zero velocities.

Method: `PackageTests.test_source_archive_rebuild_preserves_predictor_zero_velocities`.

- **Given:** A wheel rebuilt from the source archive and an index-coded two-channel 8x9 field.
- **When:** Evaluate a newly constructed three-stream predictor from the installed artifact.
- **Expect:** Its output equals a zero tensor of shape (1,3,2,8,9) exactly.
- **Why:** A working direct wheel does not prove the source archive contains the predictor and can rebuild its initialization behavior.

### P07a — test_wheel_preserves_lsno_residual_channels

This test aims to verify that installed build_lsno starts with the requested residual channels.

Method: `PackageTests.test_wheel_preserves_lsno_residual_channels`.

- **Given:** A directly built wheel installed outside the checkout and a three-channel 8x9 input.
- **When:** Build an LSNO with two outputs and residual_channels=(2,0), then predict.
- **Expect:** Output channels equal input channels 2 and 0 within float32 interpolation tolerance 2e-6.
- **Why:** The wheel must include the complete transport and SNO assembly and preserve the explicit channel convention.

### P07b — test_source_archive_rebuild_preserves_lsno_residual_channels

This test aims to verify that a source-rebuilt LSNO retains its explicit residual channels.

Method: `PackageTests.test_source_archive_rebuild_preserves_lsno_residual_channels`.

- **Given:** A wheel rebuilt from the source archive and a three-channel 8x9 input.
- **When:** Use installed build_lsno with residual_channels=(2,0) and predict before training.
- **Expect:** Output channels equal input channels 2 and 0 within float32 interpolation tolerance 2e-6.
- **Why:** A source release must rebuild the complete LSNO and its dependencies with the same observable initialization.

### P08a — test_wheel_preserves_lfno_fourier_correction

This test aims to verify that installed build_lfno adds a native Fourier correction to its explicit residual.

Method: `PackageTests.test_wheel_preserves_lfno_fourier_correction`.

- **Given:** A directly built wheel installed outside the checkout and a three-channel 8x9 field.
- **When:** Build LFNO with residual_channels=(2,0) and set its final correction biases to (0.25,-0.5).
- **Expect:** The core contains native SpectralConv layers and the prediction equals selected input channels plus those biases within tolerance 2e-6.
- **Why:** Packaging must expose the Fourier-core builder and preserve its complete residual-correction computation.

### P08b — test_source_archive_rebuild_preserves_lfno_fourier_correction

This test aims to verify that a source-rebuilt LFNO retains its native Fourier correction and residual computation.

Method: `PackageTests.test_source_archive_rebuild_preserves_lfno_fourier_correction`.

- **Given:** A wheel rebuilt from the source archive and a three-channel 8x9 field.
- **When:** Use installed build_lfno with residual_channels=(2,0) and correction biases (0.25,-0.5).
- **Expect:** Its correction layers are native SpectralConv and its prediction equals input channels 2 and 0 plus those biases within tolerance 2e-6.
- **Why:** A source release must rebuild the Fourier-core Lagrangian model with the same observable behavior as the direct wheel.

### P09a — test_wheel_preserves_unet_updates

This test aims to verify that installed with_unet computes the U and IU updates.

Method: `PackageTests.test_wheel_preserves_unet_updates`.

- **Given:** A directly built wheel installed outside the checkout, zero K/W weights and a U-Net returning constant two.
- **When:** Evaluate one U update or three IU updates with delta=0.25 on a known hidden field x.
- **Expect:** U equals GELU(2), and IU equals x+0.75*GELU(2), within tolerance 2e-6 relative and 5e-7 absolute.
- **Why:** The released module must include the local branch and preserve the documented equations independently of the checkout.

### P09b — test_source_archive_rebuild_preserves_unet_updates

This test aims to verify that source-rebuilt with_unet computes the U and IU updates.

Method: `PackageTests.test_source_archive_rebuild_preserves_unet_updates`.

- **Given:** A source-rebuilt wheel installed outside the checkout, zero K/W weights and a U-Net returning constant two.
- **When:** Evaluate one U update or three IU updates with delta=0.25 on a known hidden field x.
- **Expect:** U equals GELU(2), and IU equals x+0.75*GELU(2), within tolerance 2e-6 relative and 5e-7 absolute.
- **Why:** The source archive must rebuild the complete enhancement with the same numerical contract as the wheel.

### P10a — test_wheel_plots_unit_shearlet_coverage

This test aims to verify that installed plot_shearlet_bank displays a full-band window's unit coverage.

Method: `PackageTests.test_wheel_plots_unit_shearlet_coverage`.

- **Given:** A directly built wheel installed outside the checkout and one full-band window on a 3 by 5 grid.
- **When:** Plot its coverage and render the canvas with the noninteractive Agg backend.
- **Expect:** Every pixel in the centered coverage image equals one exactly.
- **Why:** The plotting module must be included in the wheel and preserve the numerical image produced from the bank.

### P10b — test_source_archive_rebuild_plots_unit_shearlet_coverage

This test aims to verify that source-rebuilt plot_shearlet_bank displays a full-band window's unit coverage.

Method: `PackageTests.test_source_archive_rebuild_plots_unit_shearlet_coverage`.

- **Given:** A source-rebuilt wheel installed outside the checkout and one full-band window on a 3 by 5 grid.
- **When:** Plot its coverage and render the canvas with the noninteractive Agg backend.
- **Expect:** Every pixel in the centered coverage image equals one exactly.
- **Why:** A source release must rebuild the visualizer with the same observable frequency coverage as the direct wheel.

### P10c — test_release_metadata_declares_matplotlib_for_visualization_and_training

This test aims to verify that the package requests Matplotlib through its visualization and training extras.

Method: `PackageTests.test_release_metadata_declares_matplotlib_for_visualization_and_training`.

- **Given:** The directly built wheel and the wheel rebuilt from the source archive.
- **When:** Read each artifact's distribution dependency metadata.
- **Expect:** Matplotlib >=3.8 is conditional on visualization or training, with no unconditional plotting dependency.
- **Why:** Training runs must be able to save loss plots while model-only installations remain independent of plotting.

### P11a — test_wheel_supports_lightning_optimization

This test aims to verify that the installed training adapter can optimize a model imported from the models subpackage.

Method: `PackageTests.test_wheel_supports_lightning_optimization`.

- **Given:** A directly built wheel installed outside the checkout and four fixed 8x8 input/target pairs.
- **When:** Train a one-layer FNO with OperatorModule and a CPU Lightning Trainer for three epochs.
- **Expect:** Mean squared prediction error decreases.
- **Why:** Packaging must include the organized model and optional training modules needed for actual optimization.

### P11b — test_source_rebuild_supports_lightning_optimization

This test aims to verify that the source archive rebuild retains the working training adapter.

Method: `PackageTests.test_source_rebuild_supports_lightning_optimization`.

- **Given:** A wheel rebuilt from the source archive, installed outside the checkout, and four fixed 8x8 pairs.
- **When:** Train the public FNO through OperatorModule on CPU for three epochs.
- **Expect:** Mean squared prediction error decreases.
- **Why:** A source release must rebuild the training and model subpackages needed to repeat training.

### P11c — test_training_extra_declares_distributed_dependencies

This test aims to verify that Lightning and the complex-DDP PyTorch minimum are declared in the optional training extra.

Method: `PackageTests.test_training_extra_declares_distributed_dependencies`.

- **Given:** The directly built wheel and source-rebuilt wheel.
- **When:** Read each artifact's dependency metadata.
- **Expect:** Lightning >=2.6,<3 and torch>=2.10 are conditional on the training extra, while the base torch>=2.6 contract remains.
- **Why:** Model-only users do not need Lightning, and distributed training must not silently install a backend predating the native complex-parameter fix.

### P12a — test_wheel_runs_configured_generation_and_training

This test aims to verify that an installed wheel generates missing data and completes configured training.

Method: `PackageTests.test_wheel_runs_configured_generation_and_training`.

- **Given:** A directly built wheel installed outside the checkout and a JSON request for three 8x8 diffusion trajectories.
- **When:** Run the installed experiment runner for one FNO epoch with a saved fold and two-frame histories over all four frames.
- **Expect:** One self-contained bundle contains a loadable preparation, portable settings, one optimizer step, a best checkpoint, metrics and a PNG loss plot.
- **Why:** Source-tree tests cannot detect a release missing the experiment runner or its model/data imports.

### P12b — test_source_rebuild_runs_configured_generation_and_training

This test aims to verify that rebuilding a source archive retains the working experiment runner.

Method: `PackageTests.test_source_rebuild_runs_configured_generation_and_training`.

- **Given:** A wheel rebuilt from the source archive and a JSON request for three diffusion trajectories.
- **When:** Run the rebuilt installation for one FNO epoch with two-frame histories over all four trajectory frames.
- **Expect:** The rebuilt runner writes a self-contained preparation, portable settings, one-step result, best checkpoint, metrics and PNG loss plot.
- **Why:** A source release must contain the implementation needed to reproduce a configured experiment.

### P12c — test_training_extra_declares_datum_dependency

This test aims to verify that Datum is required only by the optional training extra.

Method: `PackageTests.test_training_extra_declares_datum_dependency`.

- **Given:** Directly built and source-rebuilt wheel dependency metadata.
- **When:** Read each Requires-Dist entry for datum.
- **Expect:** Exactly one datum==0.1.0.dev0 requirement conditional on the training extra.
- **Why:** The configured runner needs the tested preparation API while model-only installations must remain independent of data generation.

### P12d — test_source_archive_contains_experiment_example

This test aims to verify that the source archive ships the documented JSON experiment examples.

Method: `PackageTests.test_source_archive_contains_experiment_example`.

- **Given:** The source archive built from this package.
- **When:** Read its examples/diffusion_fno.json and examples/all_problems.json members.
- **Expect:** Their bytes match the documented source examples exactly.
- **Why:** The published single-fit and benchmark commands need their configurations after unpacking a source release.

### P13a — test_installed_benchmark_expands_the_complete_matrix

This test aims to verify that installed benchmark modules can resolve the complete example matrix.

Method: `PackageTests.test_installed_benchmark_expands_the_complete_matrix`.

- **Given:** A direct wheel and a source-rebuilt wheel installed outside the checkout.
- **When:** Import each installed benchmark module and expand all_problems.json.
- **Expect:** Each installation resolves 600 runs sharing fifteen problem preparations.
- **Why:** The training entry point and its internal composition imports must survive packaging.

## test_rollout.py

### RO01a — test_history_and_predictions_feed_the_multichannel_recurrence

This test aims to verify that autoregressive_rollout packs chronological channels at every step.

Method: `RolloutTests.test_history_and_predictions_feed_the_multichannel_recurrence`.

- **Given:** Two frames containing channel values (1,10) and (2,3), with update newest + 2*oldest.
- **When:** Forecast three states, modifying each returned array after reading it.
- **Expect:** The successive channel pairs are (4,23), (8,29) and (16,75).
- **Why:** Reordered channels, teacher forcing or shared output buffers change the physical recurrence.

### RO01b — test_inference_is_limited_to_forward_execution

This test aims to verify that autoregressive_rollout runs the model in evaluation and inference modes.

Method: `RolloutTests.test_inference_is_limited_to_forward_execution`.

- **Given:** A training-mode model recording its mode and the gradient context on every call.
- **When:** Consume one predicted frame on CPU.
- **Expect:** The model observes evaluation and inference modes and the caller resumes outside inference mode.
- **Why:** Rollout scores must exclude training-time behavior without changing subsequent tensor operations.

### RO01c — test_nonfinite_prediction_identifies_failing_forecast_step

This test aims to verify that autoregressive_rollout rejects a diverged forecast.

Method: `RolloutTests.test_nonfinite_prediction_identifies_failing_forecast_step`.

- **Given:** A model returning a finite first forecast and an infinite second forecast.
- **When:** Consume both steps from a one-frame initial history.
- **Expect:** The second step raises a ValueError identifying its forecast index.
- **Why:** Nonfinite predictions would invalidate all subsequent errors and plots.

### RO02a — test_l2_relative_l2_and_mae_use_all_grid_entries

This test aims to verify that frame_metrics measures the joint discrete field error.

Method: `FrameMetricTests.test_l2_relative_l2_and_mae_use_all_grid_entries`.

- **Given:** A two-channel reference of norm 5 and four forecast errors equal to 0, 3, -4 and 0.
- **When:** Score the forecast against that reference.
- **Expect:** L2 is 5, relative L2 is 1, and MAE is 7/4.
- **Why:** RMS, per-channel normalization and squared error describe different quantities.

### RO02b — test_zero_reference_relative_l2_is_defined_only_for_exact_agreement

This test aims to verify that frame_metrics handles an identically zero reference norm.

Method: `FrameMetricTests.test_zero_reference_relative_l2_is_defined_only_for_exact_agreement`.

- **Given:** A zero reference with either zero prediction or unit error.
- **When:** Evaluate relative L2.
- **Expect:** Exact agreement returns zero and nonzero error returns None.
- **Why:** A fabricated denominator would make the score depend on an arbitrary epsilon.

### RO02c — test_ssim_averages_local_valid_windows_and_channel_scores

This test aims to verify that frame_metrics computes local SSIM with per-channel dynamic ranges.

Method: `FrameMetricTests.test_ssim_averages_local_valid_windows_and_channel_scores`.

- **Given:** Two 9x8 ramp fields and forecasts related by p=2*r+3.
- **When:** Compute SSIM and independently enumerate the six 7x7 windows of each channel.
- **Expect:** The score matches their average using cov(p,r)=2*var(r) and var(p)=4*var(r).
- **Why:** A single global-moment score or a shared scale would hide local or channel-specific error.

### RO02d — test_ssim_constant_channels_and_small_grids

This test aims to verify that frame_metrics uses the zero-range SSIM limit on constant channels.

Method: `FrameMetricTests.test_ssim_constant_channels_and_small_grids`.

- **Given:** Three constant 2x4 channels with (forecast,reference) equal to (0,0), (2,0) and (6,3).
- **When:** Request per-channel SSIM with all three numerical ranges zero.
- **Expect:** The mean of 1, 0 and 0.8 equals 0.6.
- **Why:** Perfectly uniform physical solutions need a reproducible score at small spatial resolutions.

## test_rollout_plots.py

### RP01a — test_snapshot_fields_and_signed_errors_share_scales

This test aims to verify that the snapshot displays aligned fields and signed errors.

Method: `RolloutPlotTests.test_snapshot_fields_and_signed_errors_share_scales`.

- **Given:** A rectangular field, two models with opposite errors, and two displayed frame numbers.
- **When:** Inspect the numerical and model image arrays, labels and color limits.
- **Expect:** Horizontal x, vertical y, zero reference error, signed differences and one scale per quantity.
- **Why:** Misaligned axes or independently rescaled errors could reverse the visual comparison.

### RP01b — test_exports_snapshots_and_all_gif_frames

This test aims to verify that plot_rollouts exports the full synchronized animation.

Method: `RolloutPlotTests.test_exports_snapshots_and_all_gif_frames`.

- **Given:** Three evolving frames of a non-square numerical solution and a model prediction.
- **When:** Write a PNG for the first and last frames and a GIF at five frames per second.
- **Expect:** A wider two-step PNG and three distinct GIF frames, each displayed for 200 ms.
- **Why:** An animation of only the selected snapshots would hide the rollout between them.

### RP01c — test_mismatched_shape_is_rejected_before_export

This test aims to verify that plot_rollouts rejects misaligned prediction grids.

Method: `RolloutPlotTests.test_mismatched_shape_is_rejected_before_export`.

- **Given:** Three-by-four numerical fields and transposed predictions.
- **When:** Request a comparison on the same trajectory.
- **Expect:** A model-specific shape error and an empty output directory.
- **Why:** A transposed model grid would display its error at different spatial positions.

## test_shearlet_bank.py

### Q01a — test_size_requires_a_tuple_or_list

This test aims to verify that build_shearlet_bank rejects implicit grid containers.

Method: `ShearletBankTests.test_size_requires_a_tuple_or_list`.

- **Given:** A scalar, None, string, tensor or iterator instead of size.
- **When:** Build a bank for each value separately.
- **Expect:** TypeError names size.
- **Why:** The two spatial axes must be explicit and reusable.

### Q01b — test_size_requires_exactly_two_dimensions

This test aims to verify that build_shearlet_bank accepts exactly two spatial axes.

Method: `ShearletBankTests.test_size_requires_exactly_two_dimensions`.

- **Given:** Empty, one-item and three-item size tuples.
- **When:** Build each bank.
- **Expect:** ValueError names size.
- **Why:** A two-dimensional spectral bank cannot invent or discard dimensions.

### Q01c — test_dimensions_require_python_integers

This test aims to verify that build_shearlet_bank rejects noninteger dimensions.

Method: `ShearletBankTests.test_dimensions_require_python_integers`.

- **Given:** A boolean, float, string or scalar tensor in either size position.
- **When:** Build each malformed grid.
- **Expect:** TypeError names the size entry.
- **Why:** Implicit coercion could change the intended Fourier grid.

### Q01d — test_dimensions_must_be_positive

This test aims to verify that build_shearlet_bank rejects empty or negative axes.

Method: `ShearletBankTests.test_dimensions_must_be_positive`.

- **Given:** Zero or minus one in either size position.
- **When:** Build each bank.
- **Expect:** ValueError names the size entry.
- **Why:** Every axis needs at least its zero-frequency sample.

### Q01e — test_shears_requires_a_tuple_list_or_none

This test aims to verify that build_shearlet_bank rejects ambiguous shear schedules.

Method: `ShearletBankTests.test_shears_requires_a_tuple_list_or_none`.

- **Given:** A scalar, string, tensor or iterator for shears.
- **When:** Build an 8 by 8 bank with each value.
- **Expect:** TypeError names shears.
- **Why:** A schedule must explicitly list the directional count at every level.

### Q01f — test_shear_counts_require_python_integers

This test aims to verify that build_shearlet_bank rejects noninteger shear counts.

Method: `ShearletBankTests.test_shear_counts_require_python_integers`.

- **Given:** A boolean, float, string, None or scalar tensor inside shears.
- **When:** Build each bank.
- **Expect:** TypeError names the shear entry.
- **Why:** Each directional count determines a discrete set of bands.

### Q01g — test_shear_counts_must_be_positive

This test aims to verify that build_shearlet_bank rejects nonpositive shear counts.

Method: `ShearletBankTests.test_shear_counts_must_be_positive`.

- **Given:** Zero or minus one inside a directional schedule.
- **When:** Build an 8 by 8 bank.
- **Expect:** ValueError names the shear entry.
- **Why:** A populated level requires a positive directional subdivision.

### Q01h — test_allocation_budget_is_checked_before_grid_creation

This test aims to verify that build_shearlet_bank rejects excessive allocations early.

Method: `ShearletBankTests.test_allocation_budget_is_checked_before_grid_creation`.

- **Given:** Huge dimensions or shear counts and fftfreq mocked to fail if called.
- **When:** Request banks whose windows and basis exceed 128 million float32 elements.
- **Expect:** ValueError names the budget before fftfreq is called.
- **Why:** Invalid requests must not allocate large frequency grids or enter long loops.

### Q01i — test_zero_frequency_coverage_is_rejected

This test aims to verify that build_shearlet_bank reports an uncovered frequency.

Method: `ShearletBankTests.test_zero_frequency_coverage_is_rejected`.

- **Given:** A deliberately broken raw-window helper returning only zeros.
- **When:** Build a 2 by 2 bank.
- **Expect:** RuntimeError names frequency coverage.
- **Why:** Normalizing an uncovered frequency must not silently produce a zero filter.

### Q01j — test_nonfinite_frequency_coverage_is_rejected

This test aims to verify that build_shearlet_bank reports nonfinite window coverage.

Method: `ShearletBankTests.test_nonfinite_frequency_coverage_is_rejected`.

- **Given:** Raw-window helpers containing NaN or infinity at one frequency.
- **When:** Build a 2 by 2 bank with each deliberately broken helper.
- **Expect:** RuntimeError names frequency coverage.
- **Why:** NaN and infinity must not be repaired into apparently usable windows.

### Q01k — test_nonfinite_basis_is_rejected

This test aims to verify that build_shearlet_bank reports nonfinite basis terms.

Method: `ShearletBankTests.test_nonfinite_basis_is_rejected`.

- **Given:** A deliberately broken basis helper returning NaN or infinity.
- **When:** Build a 2 by 2 bank with each helper.
- **Expect:** RuntimeError names basis terms.
- **Why:** Numerical failures in band statistics must remain visible to callers.

### Q02a — test_shapes_follow_the_explicit_spatial_grid

This test aims to verify that build_shearlet_bank preserves rectangular rFFT shapes.

Method: `ShearletBankTests.test_shapes_follow_the_explicit_spatial_grid`.

- **Given:** Odd, even, rectangular and singleton grids.
- **When:** Build each bank with shears=(1,2).
- **Expect:** Windows end in (H,W//2+1), basis adds four terms, and IDs align with bands.
- **Why:** An rFFT width does not uniquely identify its original spatial width.

### Q02b — test_windows_have_a_unit_squared_partition

This test aims to verify that build_shearlet_bank covers every frequency with unit energy.

Method: `ShearletBankTests.test_windows_have_a_unit_squared_partition`.

- **Given:** Singleton, odd, even and rectangular grids with several shear schedules.
- **When:** Sum the squared windows at every frequency.
- **Expect:** One within 3e-7 absolute error, allowing float32 accumulation.
- **Why:** Constant per-band mixing should not inherit gaps or extra gain from the bank.

### Q02c — test_windows_are_finite

This test aims to verify that build_shearlet_bank returns finite sampled windows.

Method: `ShearletBankTests.test_windows_are_finite`.

- **Given:** A 9 by 12 grid with shears=(1,2,4).
- **When:** Build the bank and inspect every window value.
- **Expect:** No NaN or infinity.
- **Why:** Frequency normalization must be defined at axes, DC and cone seams.

### Q02d — test_windows_are_nonnegative

This test aims to verify that build_shearlet_bank returns nonnegative windows.

Method: `ShearletBankTests.test_windows_are_nonnegative`.

- **Given:** A 9 by 12 grid with shears=(1,2,4).
- **When:** Inspect every constructed window.
- **Expect:** All values are at least zero.
- **Why:** Cosine bumps on their stated support must not introduce sign flips.

### Q02e — test_empty_shears_produces_one_fullband_window

This test aims to verify that build_shearlet_bank gives an explicit fullband construction.

Method: `ShearletBankTests.test_empty_shears_produces_one_fullband_window`.

- **Given:** Empty tuple and list shear schedules on a 5 by 7 grid.
- **When:** Build each bank.
- **Expect:** Exactly one all-ones window with candidate ID zero.
- **Why:** Zero directional levels should have a simple, defined mathematical meaning.

### Q02f — test_only_the_lowpass_contains_dc

This test aims to verify that build_shearlet_bank assigns DC only to the lowpass.

Method: `ShearletBankTests.test_only_the_lowpass_contains_dc`.

- **Given:** A 16 by 16 grid with shears=(1,2).
- **When:** Inspect all windows at frequency (0,0).
- **Expect:** Candidate zero equals one and every other window equals zero.
- **Why:** Directional bands must not independently duplicate the spatial mean.

### Q02g — test_lowpass_contains_the_unit_axis_modes

This test aims to verify that build_shearlet_bank uses the unit-radius lowpass plateau.

Method: `ShearletBankTests.test_lowpass_contains_the_unit_axis_modes`.

- **Given:** An 8 by 8 bank with shears=(1,).
- **When:** Inspect frequencies (ky,kx)=(0,1),(1,0),(-1,0).
- **Expect:** Only the lowpass has value one at each location.
- **Why:** The radial coordinate is integer frequency, not radius normalized by grid size.

### Q02h — test_radial_levels_follow_powers_of_two

This test aims to verify that build_shearlet_bank places radial centers at powers of two.

Method: `ShearletBankTests.test_radial_levels_follow_powers_of_two`.

- **Given:** A 32 by 32 grid with shears=(1,2).
- **When:** Inspect positive horizontal modes two and four.
- **Expect:** Only candidate two is one at mode two; only candidate seven is one at mode four.
- **Why:** This distinguishes log-radius bands from linearly spaced or grid-normalized bands.

### Q02i — test_outer_level_covers_frequencies_beyond_its_center

This test aims to verify that build_shearlet_bank keeps its final radial plateau.

Method: `ShearletBankTests.test_outer_level_covers_frequencies_beyond_its_center`.

- **Given:** A 32 by 32 grid with shears=(1,2).
- **When:** Inspect horizontal modes eight and sixteen, beyond the outer center four.
- **Expect:** The outer horizontal-center candidate seven has value one.
- **Why:** High frequencies must remain covered without adding another radial level.

### Q02j — test_diagonal_radial_overlap_has_equal_weights

This test aims to verify that build_shearlet_bank shares the first diagonal across two levels.

Method: `ShearletBankTests.test_diagonal_radial_overlap_has_equal_weights`.

- **Given:** An 8 by 8 bank with shears=(1,).
- **When:** Inspect frequency (ky,kx)=(1,1), whose log-radius is one half.
- **Expect:** Lowpass and positive seam windows equal 1/sqrt(2); all others are zero.
- **Why:** Radial overlap and exclusive diagonal cone ownership must preserve unit energy.

### Q02k — test_horizontal_slope_is_split_between_adjacent_directions

This test aims to verify that build_shearlet_bank interpolates between horizontal directions.

Method: `ShearletBankTests.test_horizontal_slope_is_split_between_adjacent_directions`.

- **Given:** An 8 by 8 bank with shears=(1,).
- **When:** Inspect frequency (ky,kx)=(1,2), with slope one half.
- **Expect:** Horizontal center and positive seam windows each equal 1/sqrt(2).
- **Why:** Angular overlap must follow the cosine bump rather than nearest-direction assignment.

### Q02l — test_vertical_slope_uses_its_own_interior_window

This test aims to verify that build_shearlet_bank separates vertical cone interiors.

Method: `ShearletBankTests.test_vertical_slope_uses_its_own_interior_window`.

- **Given:** An 8 by 8 bank with shears=(1,).
- **When:** Inspect frequency (ky,kx)=(2,1), with vertical slope one half.
- **Expect:** Vertical center and positive seam windows each equal 1/sqrt(2).
- **Why:** Transposed frequencies share seam windows but use distinct interior bands.

### Q02m — test_seam_windows_join_both_cones

This test aims to verify that build_shearlet_bank joins each signed seam across cones.

Method: `ShearletBankTests.test_seam_windows_join_both_cones`.

- **Given:** A 16 by 16 bank with shears=(1,).
- **When:** Compare each seam window at (ky,kx)=(+-2,3) and (+-3,2).
- **Expect:** Equal nonzero values on either side of the corresponding diagonal.
- **Why:** The endpoint directional atom must be one shared band across the cone boundary.

### Q02n — test_pruning_keeps_original_candidate_indices

This test aims to verify that build_shearlet_bank removes empty windows without relabeling.

Method: `ShearletBankTests.test_pruning_keeps_original_candidate_indices`.

- **Given:** A 2 by 2 grid with shears=(1,2), where only lowpass and negative seam are sampled.
- **When:** Build the bank.
- **Expect:** Two nonempty windows with original candidate indices zero and one.
- **Why:** Band identity must remain explicit when a coarse grid misses directional windows.

### Q02o — test_nyquist_windows_are_not_silently_symmetrized

This test aims to verify that build_shearlet_bank preserves its signed Nyquist directions.

Method: `ShearletBankTests.test_nyquist_windows_are_not_silently_symmetrized`.

- **Given:** An 8 by 8 bank with shears=(1,).
- **When:** Inspect the positive seam at paired rows ky=2 and ky=-2 on kx=4.
- **Expect:** Values 1/sqrt(2) and zero respectively.
- **Why:** Adding a Hermitian boundary repair would change the specified spectral multiplier.

### Q02p — test_pruning_retains_tiny_nonzero_windows

This test aims to verify that build_shearlet_bank prunes exact zeros without a magnitude threshold.

Method: `ShearletBankTests.test_pruning_retains_tiny_nonzero_windows`.

- **Given:** Raw windows containing ones, exact zeros and constant 1e-20 values.
- **When:** Build a 2 by 2 bank using this deliberately controlled raw-window helper.
- **Expect:** Candidate indices zero and two remain, including the tiny nonzero window.
- **Why:** A numerical pruning threshold would silently change the represented frequency basis.

### Q02q — test_rectangular_grid_uses_integer_domain_frequencies

This test aims to verify that build_shearlet_bank uses the same physical frequency units on both axes.

Method: `ShearletBankTests.test_rectangular_grid_uses_integer_domain_frequencies`.

- **Given:** A 12 by 8 grid with shears=(1,) on the unit periodic domain.
- **When:** Inspect frequency (ky,kx)=(1,2).
- **Expect:** Horizontal center and positive seam windows equal 1/sqrt(2), as for slope one half.
- **Why:** Frequencies measured per array sample would give the wrong slope on rectangular grids.

### Q03a — test_constant_basis_is_the_squared_window

This test aims to verify that build_shearlet_bank uses squared windows in its constant term.

Method: `ShearletBankTests.test_constant_basis_is_the_squared_window`.

- **Given:** A 9 by 12 bank with shears=(1,2).
- **When:** Compare basis term zero with every squared window.
- **Expect:** Exact equality, including zero imaginary components.
- **Why:** Using each window once defines a different learned spectral layer.

### Q03b — test_basis_terms_are_finite_after_empty_band_pruning

This test aims to verify that build_shearlet_bank avoids division by empty-band mass.

Method: `ShearletBankTests.test_basis_terms_are_finite_after_empty_band_pruning`.

- **Given:** Very small grids with the long default shear schedule.
- **When:** Construct all retained basis terms.
- **Expect:** Every complex value is finite.
- **Why:** Empty high-frequency bands must be removed before weighted statistics are computed.

### Q03c — test_singleton_grid_has_only_the_constant_basis_term

This test aims to verify that build_shearlet_bank handles a grid containing only DC.

Method: `ShearletBankTests.test_singleton_grid_has_only_the_constant_basis_term`.

- **Given:** A 1 by 1 grid with the default schedule.
- **When:** Construct its basis.
- **Expect:** One band with terms (1,0,0,0).
- **Why:** Zero radial and angular variance must have a finite explicit result.

### Q03d — test_radial_statistics_weight_stored_half_plane_points_equally

This test aims to verify that build_shearlet_bank uses half-plane radial statistics.

Method: `ShearletBankTests.test_radial_statistics_weight_stored_half_plane_points_equally`.

- **Given:** A fullband 3 by 3 grid with stored log-radii -1,0,0,1/2,0,1/2.
- **When:** Inspect its radial basis at DC.
- **Expect:** -1/(1/2+1e-6) within 5e-7; their mean is zero and standard deviation is one half.
- **Why:** Full-spectrum multiplicity weights would change the learned basis normalization.

### Q03e — test_radial_basis_matches_independent_two_by_two_statistics

This test aims to verify that build_shearlet_bank centers and scales the lowpass radial term.

Method: `ShearletBankTests.test_radial_basis_matches_independent_two_by_two_statistics`.

- **Given:** A 2 by 2 bank whose lowpass powers are (1,1,1,1/2) and log-radii (-1,0,0,1/2).
- **When:** Compute the four radial basis values.
- **Expect:** The independent weighted-mean and variance calculation within 6e-7.
- **Why:** This checks centering, standard-deviation scaling and multiplication by window power.

### Q03f — test_angular_basis_matches_independent_two_by_two_statistics

This test aims to verify that build_shearlet_bank uses wrapped directional angular offsets.

Method: `ShearletBankTests.test_angular_basis_matches_independent_two_by_two_statistics`.

- **Given:** A 2 by 2 lowpass with powers (1,1,1,1/2) and doubled-angle mean (2/7,-1/7).
- **When:** Inspect its angular basis.
- **Expect:** Independent offsets around -atan(1/2)/2, scaled by their weighted RMS, within 6e-7.
- **Why:** A circular direction and wrapped offsets must replace an ordinary average of angles.

### Q03g — test_isotropic_band_has_no_angular_basis_term

This test aims to verify that build_shearlet_bank disables the angular term for isotropic bands.

Method: `ShearletBankTests.test_isotropic_band_has_no_angular_basis_term`.

- **Given:** One fullband window on a 4 by 4 grid, whose doubled-angle mean magnitude is below 0.3.
- **When:** Inspect its angular basis term.
- **Expect:** Exact zeros at every frequency.
- **Why:** A band without a preferred orientation must not acquire an unstable angular coordinate.

### Q03h — test_isotropic_odd_term_uses_the_horizontal_direction

This test aims to verify that build_shearlet_bank gives isotropic bands an explicit odd direction.

Method: `ShearletBankTests.test_isotropic_odd_term_uses_the_horizontal_direction`.

- **Given:** A fullband 4 by 4 bank and frequency (ky,kx)=(1,1).
- **When:** Inspect its imaginary directional term.
- **Expect:** i/(sqrt(2)+1) within 1e-7.
- **Why:** The isotropic direction fallback must be reproducible rather than depend on numerical angles.

### Q03i — test_directional_odd_term_matches_a_single_frequency_band

This test aims to verify that build_shearlet_bank aligns its odd term with the band direction.

Method: `ShearletBankTests.test_directional_odd_term_matches_a_single_frequency_band`.

- **Given:** The negative seam on a 2 by 2 grid, containing only (ky,kx)=(-1,1) with power 1/2.
- **When:** Inspect its imaginary directional term at that frequency.
- **Expect:** i*sqrt(2)/(2*(sqrt(2)+1)) within 1e-7.
- **Why:** The directional sign, radius damping and squared-window factor all affect transport-like kernels.

### Q03j — test_single_frequency_band_has_zero_radial_slope

This test aims to verify that build_shearlet_bank handles zero radial variance.

Method: `ShearletBankTests.test_single_frequency_band_has_zero_radial_slope`.

- **Given:** The negative seam on a 2 by 2 grid with only one nonzero sampled frequency.
- **When:** Inspect its radial basis term.
- **Expect:** Zeros at every frequency.
- **Why:** The 1e-6 denominator regularizer must prevent division by zero without inventing variation.

### Q03k — test_single_frequency_band_has_zero_angular_slope

This test aims to verify that build_shearlet_bank handles zero angular variance.

Method: `ShearletBankTests.test_single_frequency_band_has_zero_angular_slope`.

- **Given:** The negative seam on a 2 by 2 grid with only one sampled direction.
- **When:** Inspect its angular basis term.
- **Expect:** Zeros at every frequency.
- **Why:** A single direction has no angular offset from its own center.

### Q03l — test_first_three_basis_terms_are_real

This test aims to verify that build_shearlet_bank keeps its first three basis terms real.

Method: `ShearletBankTests.test_first_three_basis_terms_are_real`.

- **Given:** A 9 by 12 bank with shears=(1,2).
- **When:** Inspect imaginary parts of the constant, radial and angular terms.
- **Expect:** Exact zeros.
- **Why:** Their learned real matrices must contribute only to the real multiplier component.

### Q03m — test_fourth_basis_term_is_imaginary

This test aims to verify that build_shearlet_bank keeps its fourth basis term imaginary.

Method: `ShearletBankTests.test_fourth_basis_term_is_imaginary`.

- **Given:** A 9 by 12 bank with shears=(1,2).
- **When:** Inspect the real part of its directional term.
- **Expect:** Exact zeros.
- **Why:** This term supplies the imaginary, directional contribution rather than another real slope.

### Q03n — test_angular_offsets_wrap_opposite_directions_together

This test aims to verify that build_shearlet_bank treats opposite vertical frequencies as one orientation.

Method: `ShearletBankTests.test_angular_offsets_wrap_opposite_directions_together`.

- **Given:** A fullband 8 by 1 grid with positive and negative vertical modes.
- **When:** Inspect the angular basis at every nonzero frequency.
- **Expect:** Zero offsets within 5e-7, although their ordinary angles differ by pi.
- **Why:** Shearlet orientation is defined modulo pi; unwrapped offsets would create a false angular slope.

### Q04a — test_small_grid_default_schedule_is_explicit

This test aims to verify that build_shearlet_bank selects the documented small-grid schedule.

Method: `ShearletBankTests.test_small_grid_default_schedule_is_explicit`.

- **Given:** A rectangular 3 by 128 grid and shears=None.
- **When:** Compare the result with explicit shears=(1,1,2,2,4,4).
- **Expect:** Exact windows, basis and candidate IDs.
- **Why:** Default experiments must have a reproducible directional schedule at the threshold.

### Q04b — test_large_grid_default_uses_the_largest_axis

This test aims to verify that build_shearlet_bank selects the extra level above 128 samples.

Method: `ShearletBankTests.test_large_grid_default_uses_the_largest_axis`.

- **Given:** Rectangular grids (3,129) and (129,3).
- **When:** Compare default banks with explicit shears=(1,1,2,2,4,4,8).
- **Expect:** Exact windows, basis and candidate IDs for both orientations.
- **Why:** A rectangular grid must not pick a schedule using only one arbitrarily chosen axis.

### Q04c — test_cpu_dtype_is_independent_of_torch_defaults

This test aims to verify that build_shearlet_bank chooses explicit CPU storage and precision.

Method: `ShearletBankTests.test_cpu_dtype_is_independent_of_torch_defaults`.

- **Given:** Global float64 default dtype and a meta default-device context.
- **When:** Build an 8 by 8 bank.
- **Expect:** CPU float32 windows, complex64 basis and int64 indices.
- **Why:** Global model settings must not silently alter fixed scientific construction.

### Q04d — test_bank_does_not_require_gradients

This test aims to verify that build_shearlet_bank returns parameter-free tensors.

Method: `ShearletBankTests.test_bank_does_not_require_gradients`.

- **Given:** Gradient recording enabled during construction.
- **When:** Build a 5 by 7 bank.
- **Expect:** No returned tensor requires gradients or has a grad_fn.
- **Why:** Learning belongs to the channel-mixing matrices, not to these fixed basis values.

### Q04e — test_bank_does_not_consume_random_state

This test aims to verify that build_shearlet_bank leaves the global Torch RNG untouched.

Method: `ShearletBankTests.test_bank_does_not_consume_random_state`.

- **Given:** A snapshot of the CPU Torch RNG state.
- **When:** Build a 5 by 7 bank.
- **Expect:** The RNG state is byte-for-byte unchanged.
- **Why:** Adding fixed windows must not shift later model parameter initialization.

### Q04f — test_repeated_construction_is_exactly_deterministic

This test aims to verify that build_shearlet_bank repeats the same numerical construction.

Method: `ShearletBankTests.test_repeated_construction_is_exactly_deterministic`.

- **Given:** The same size (5,7) and shear schedule (1,2).
- **When:** Construct the bank twice in the same environment.
- **Expect:** Exact equality of windows, basis and original candidate IDs.
- **Why:** Parameter initialization should receive a reproducible fixed basis.

### Q04g — test_calls_return_independent_writable_storage

This test aims to verify that build_shearlet_bank gives each caller its own tensor storage.

Method: `ShearletBankTests.test_calls_return_independent_writable_storage`.

- **Given:** Two banks built with the same size and schedule.
- **When:** Fill all tensors in the first result with minus one.
- **Expect:** Every tensor in the second result retains its saved values.
- **Why:** A caller modifying a bank must not corrupt another model through a shared cache.

### Q04h — test_input_lists_are_not_modified

This test aims to verify that build_shearlet_bank preserves caller configuration lists.

Method: `ShearletBankTests.test_input_lists_are_not_modified`.

- **Given:** Mutable size=[5,7] and shears=[1,2].
- **When:** Build a bank.
- **Expect:** Both input lists retain their original contents.
- **Why:** Numerical construction must not rewrite a configuration used by other code.

### Q04i — test_later_input_edits_do_not_change_the_bank

This test aims to verify that build_shearlet_bank does not retain mutable configuration state.

Method: `ShearletBankTests.test_later_input_edits_do_not_change_the_bank`.

- **Given:** A bank built from size=[5,7] and shears=[1,2].
- **When:** Replace both input lists with different values after construction.
- **Expect:** The bank's windows, basis and candidate IDs retain their saved values.
- **Why:** A caller's later configuration edits must not alter an existing model basis.

## test_sno.py

### C01a — test_channel_counts_require_python_integers

This test aims to verify that SNOConv2d refuses noninteger channel counts.

Method: `LayerValidationTests.test_channel_counts_require_python_integers`.

- **Given:** Either channel count supplied as True, 1.0, "1" or None.
- **When:** Construct the layer.
- **Expect:** TypeError identifies that channel argument.
- **Why:** Implicit conversion would hide a malformed architecture declaration.

### C01b — test_channel_counts_must_be_positive

This test aims to verify that SNOConv2d refuses empty channel axes.

Method: `LayerValidationTests.test_channel_counts_must_be_positive`.

- **Given:** Either channel count supplied as zero or minus one.
- **When:** Construct the layer.
- **Expect:** ValueError identifies that channel argument.
- **Why:** A convolution must have at least one input and one output channel.

### C01c — test_truncated_mode_counts_are_rejected

This test aims to verify that SNOConv2d rejects spectral truncation requests.

Method: `LayerValidationTests.test_truncated_mode_counts_are_rejected`.

- **Given:** A 12 by 10 bank and n_modes=(6, 10) or (12, 6).
- **When:** Construct the layer.
- **Expect:** ValueError identifies n_modes instead of silently using the whole bank.
- **Why:** The first SNO API promises full-grid multiplication only.

### C01d — test_modes_require_an_ordered_two_item_declaration

This test aims to verify that SNOConv2d rejects unordered or scalar mode declarations.

Method: `LayerValidationTests.test_modes_require_an_ordered_two_item_declaration`.

- **Given:** n_modes supplied as 12, a string, a set, an iterator or None.
- **When:** Construct the layer.
- **Expect:** TypeError identifies n_modes.
- **Why:** Axis counts must have an explicit and reproducible order.

### C01e — test_modes_require_exactly_two_axes

This test aims to verify that SNOConv2d refuses one-dimensional or three-dimensional modes.

Method: `LayerValidationTests.test_modes_require_exactly_two_axes`.

- **Given:** n_modes supplied as (), (12,) or (12, 10, 8).
- **When:** Construct the two-dimensional layer.
- **Expect:** ValueError identifies n_modes.
- **Why:** The layer must not reinterpret an incompatible spatial dimension.

### C01f — test_mode_counts_require_python_integers

This test aims to verify that SNOConv2d refuses noninteger mode counts.

Method: `LayerValidationTests.test_mode_counts_require_python_integers`.

- **Given:** Either n_modes entry replaced by True, a float, a string or None.
- **When:** Construct the layer.
- **Expect:** TypeError identifies n_modes.
- **Why:** Equality with a grid count must not accidentally accept 12.0 as a count.

### C01g — test_mode_setter_refuses_a_different_grid

This test aims to verify that SNOConv2d cannot change its fixed bank through n_modes.

Method: `LayerValidationTests.test_mode_setter_refuses_a_different_grid`.

- **Given:** A layer constructed for 12 by 10 samples.
- **When:** Assign n_modes=(6, 10).
- **Expect:** ValueError identifies n_modes and the original full counts remain available.
- **Why:** Native mode scheduling must not silently disagree with the stored bank.

### C01h — test_unchanged_modes_can_be_assigned

This test aims to verify that SNOConv2d accepts a native reassignment of its full counts.

Method: `LayerValidationTests.test_unchanged_modes_can_be_assigned`.

- **Given:** A layer with n_modes=(12, 10).
- **When:** Assign the equivalent list [12, 10].
- **Expect:** n_modes still reports exactly (12, 10).
- **Why:** Neuralop exposes a writable n_modes property even for a fixed-grid layer.

### C01i — test_resolution_scaling_is_rejected

This test aims to verify that SNOConv2d rejects requested resolution scaling.

Method: `LayerValidationTests.test_resolution_scaling_is_rejected`.

- **Given:** resolution_scaling_factor=2.0 or [1.0, 1.0].
- **When:** Construct the fixed-grid layer.
- **Expect:** ValueError identifies resolution_scaling_factor.
- **Why:** An unsupported backend option must not be silently ignored, even at unit scale.

### C01j — test_factorization_is_rejected

This test aims to verify that SNOConv2d rejects tensor factorization requests.

Method: `LayerValidationTests.test_factorization_is_rejected`.

- **Given:** factorization="Tucker".
- **When:** Construct the layer.
- **Expect:** ValueError identifies factorization.
- **Why:** Its four dense matrices per band must not pretend to implement a compressed model.

### C01k — test_nondefault_rank_is_rejected

This test aims to verify that SNOConv2d rejects an unused factorization rank.

Method: `LayerValidationTests.test_nondefault_rank_is_rejected`.

- **Given:** rank=0.5.
- **When:** Construct the dense layer.
- **Expect:** ValueError identifies rank.
- **Why:** A rank setting must not suggest that it changes this dense parameterization.

### C01l — test_fixed_rank_modes_are_rejected

This test aims to verify that SNOConv2d rejects fixed-rank mode settings.

Method: `LayerValidationTests.test_fixed_rank_modes_are_rejected`.

- **Given:** fixed_rank_modes=True.
- **When:** Construct the layer.
- **Expect:** ValueError identifies fixed_rank_modes.
- **Why:** The dense shearlet parameterization has no factorized modes to fix.

### C01m — test_separable_channel_mixing_is_rejected

This test aims to verify that SNOConv2d rejects separable channel mixing.

Method: `LayerValidationTests.test_separable_channel_mixing_is_rejected`.

- **Given:** separable=True.
- **When:** Construct the layer.
- **Expect:** ValueError identifies separable.
- **Why:** The layer implements full input-to-output channel matrices.

### C01n — test_complex_spatial_data_is_rejected

This test aims to verify that SNOConv2d rejects a complex spatial-data contract.

Method: `LayerValidationTests.test_complex_spatial_data_is_rejected`.

- **Given:** complex_data=True.
- **When:** Construct the layer.
- **Expect:** ValueError identifies complex_data.
- **Why:** A real FFT cannot represent an arbitrary complex input field.

### C01o — test_reduced_precision_modes_are_rejected

This test aims to verify that SNOConv2d rejects half and mixed precision policies.

Method: `LayerValidationTests.test_reduced_precision_modes_are_rejected`.

- **Given:** fno_block_precision="half" or "mixed".
- **When:** Construct the layer.
- **Expect:** ValueError identifies fno_block_precision.
- **Why:** The verified multiplier uses float32 parameters and complex64 transforms.

### C01p — test_maximum_mode_schedule_is_rejected

This test aims to verify that SNOConv2d rejects a maximum-mode schedule.

Method: `LayerValidationTests.test_maximum_mode_schedule_is_rejected`.

- **Given:** max_n_modes=(12, 10).
- **When:** Construct the fixed-grid layer.
- **Expect:** ValueError identifies max_n_modes.
- **Why:** This API has no dynamic truncation schedule.

### C01q — test_decomposition_options_are_rejected

This test aims to verify that SNOConv2d rejects unused decomposition options.

Method: `LayerValidationTests.test_decomposition_options_are_rejected`.

- **Given:** decomposition_kwargs contains a tolerance setting.
- **When:** Construct the dense layer.
- **Expect:** ValueError identifies decomposition_kwargs.
- **Why:** Numerical decomposition arguments must not appear effective when no decomposition occurs.

### C01r — test_alternate_implementation_selection_is_rejected

This test aims to verify that SNOConv2d rejects alternate backend contraction selections.

Method: `LayerValidationTests.test_alternate_implementation_selection_is_rejected`.

- **Given:** implementation="unknown".
- **When:** Construct the layer.
- **Expect:** ValueError identifies implementation.
- **Why:** Unknown contraction selections must not be silently accepted.

### C01s — test_input_must_be_a_tensor

This test aims to verify that SNOConv2d refuses Python sequences as field inputs.

Method: `LayerValidationTests.test_input_must_be_a_tensor`.

- **Given:** A nested list instead of a tensor.
- **When:** Evaluate the layer.
- **Expect:** TypeError identifies x.
- **Why:** Implicit tensor conversion would hide dtype and device decisions.

### C01t — test_input_must_have_batch_channel_and_two_spatial_axes

This test aims to verify that SNOConv2d rejects tensors without four axes.

Method: `LayerValidationTests.test_input_must_have_batch_channel_and_two_spatial_axes`.

- **Given:** A 12 by 10 matrix or a tensor with five axes.
- **When:** Evaluate the layer.
- **Expect:** ValueError identifies the required input shape.
- **Why:** The FFT and channel contraction require unambiguous BCHW axes.

### C01u — test_empty_input_dimensions_are_rejected

This test aims to verify that SNOConv2d refuses any empty input dimension.

Method: `LayerValidationTests.test_empty_input_dimensions_are_rejected`.

- **Given:** A BCHW tensor with batch, channel, height or width set to zero.
- **When:** Evaluate the layer.
- **Expect:** ValueError reports an empty or nonempty dimension requirement.
- **Why:** Empty FFTs and empty batches must not pass through as valid fields.

### C01v — test_input_channel_count_must_match

This test aims to verify that SNOConv2d rejects an undeclared input channel count.

Method: `LayerValidationTests.test_input_channel_count_must_match`.

- **Given:** A one-input-channel layer and a two-channel 12 by 10 tensor.
- **When:** Evaluate the layer.
- **Expect:** ValueError identifies the channel mismatch.
- **Why:** Channel matrices must be applied to the channels declared at construction.

### C01w — test_input_grid_must_match_the_bank

This test aims to verify that SNOConv2d refuses a different spatial grid.

Method: `LayerValidationTests.test_input_grid_must_match_the_bank`.

- **Given:** A 12 by 10 layer and inputs shaped 10 by 10 or 12 by 11.
- **When:** Evaluate the layer.
- **Expect:** ValueError identifies the grid or spatial size mismatch.
- **Why:** Learned matrices refer to basis functions sampled on one fixed grid.

### C01x — test_input_requires_float32

This test aims to verify that SNOConv2d rejects unverified input precisions.

Method: `LayerValidationTests.test_input_requires_float32`.

- **Given:** Integer, float16, float64 or complex64 input tensors.
- **When:** Evaluate the layer.
- **Expect:** TypeError identifies float32.
- **Why:** Dtype conversion must be explicit rather than occurring silently inside the layer.

### C01y — test_forward_refuses_output_resizing

This test aims to verify that SNOConv2d refuses an output shape unlike its grid.

Method: `LayerValidationTests.test_forward_refuses_output_resizing`.

- **Given:** A 12 by 10 input and output_shape=(24, 20).
- **When:** Evaluate the layer.
- **Expect:** ValueError identifies output_shape.
- **Why:** The adapter must not pretend to support spectral resizing.

### C01z — test_transform_refuses_output_resizing

This test aims to verify that SNOConv2d.transform refuses resized skip connections.

Method: `LayerValidationTests.test_transform_refuses_output_resizing`.

- **Given:** A 12 by 10 skip tensor and output_shape=(24, 20).
- **When:** Transform the skip connection.
- **Expect:** ValueError identifies output_shape.
- **Why:** A resized skip must not silently disagree with the spectral branch.

### C01aa — test_float64_module_conversion_is_rejected

This test aims to verify that SNOConv2d rejects parameters converted outside float32.

Method: `LayerValidationTests.test_float64_module_conversion_is_rejected`.

- **Given:** A layer converted with double() and a float32 field.
- **When:** Evaluate the layer.
- **Expect:** TypeError identifies the required float32 module state.
- **Why:** Unsupported parameter precision should fail explicitly before contraction.

### C01ab — test_spectral_bias_is_rejected

This test aims to verify that SNOConv2d rejects a requested additive bias.

Method: `LayerValidationTests.test_spectral_bias_is_rejected`.

- **Given:** bias=True at construction.
- **When:** Construct the spectral layer.
- **Expect:** ValueError identifies bias.
- **Why:** This SNO contract is a homogeneous Fourier multiplier with no learned offset.

### C01ac — test_input_and_module_must_share_a_device

This test aims to verify that SNOConv2d rejects device mismatches before computing an FFT.

Method: `LayerValidationTests.test_input_and_module_must_share_a_device`.

- **Given:** A CPU layer and a shape-only meta-device input with the matching dtype and dimensions.
- **When:** Evaluate the layer.
- **Expect:** ValueError identifies the device mismatch.
- **Why:** The entire module and its input must move together; the meta tensor tests this without a GPU.

### C02a — test_constant_basis_scales_one_fourier_mode

This test aims to verify that SNOConv2d applies the constant basis coefficient to a cosine.

Method: `LayerNumericalTests.test_constant_basis_scales_one_fourier_mode`.

- **Given:** The (ky=1, kx=2) cosine on a 12 by 10 grid and one nonzero constant-term weight.
- **When:** Evaluate the layer.
- **Expect:** The cosine is multiplied by 1.75 times that band's squared-window value.
- **Why:** The layer must use the squared window once, without adding another analysis window.

### C02b — test_radial_basis_scales_one_fourier_mode

This test aims to verify that SNOConv2d applies its radial basis term.

Method: `LayerNumericalTests.test_radial_basis_scales_one_fourier_mode`.

- **Given:** The (1, 2) cosine and one nonzero radial-term weight equal to 1.75.
- **When:** Evaluate the layer.
- **Expect:** The cosine is scaled by its declared radial coefficient times 1.75.
- **Why:** Omitting or swapping the radial matrix would remove the intended within-band variation.

### C02c — test_angular_basis_scales_one_fourier_mode

This test aims to verify that SNOConv2d applies its angular basis term.

Method: `LayerNumericalTests.test_angular_basis_scales_one_fourier_mode`.

- **Given:** The (1, 2) cosine and one nonzero angular-term weight equal to 1.75.
- **When:** Evaluate the layer.
- **Expect:** The cosine is scaled by its declared angular coefficient times 1.75.
- **Why:** Omitting or swapping the angular matrix would remove directional variation.

### C02d — test_imaginary_basis_rotates_cosine_to_negative_sine

This test aims to verify that SNOConv2d preserves the sign of its imaginary directional term.

Method: `LayerNumericalTests.test_imaginary_basis_rotates_cosine_to_negative_sine`.

- **Given:** The (1, 2) cosine and one nonzero imaginary-term weight equal to 1.75.
- **When:** Evaluate the layer.
- **Expect:** A negative sine with amplitude 1.75 times the basis coefficient's imaginary part.
- **Why:** Discarding the imaginary buffer or reversing the FFT sign changes the directional response.

### C02e — test_identity_matrices_reconstruct_rectangular_even_and_odd_grids

This test aims to verify that SNOConv2d can represent an identity on every grid parity.

Method: `LayerNumericalTests.test_identity_matrices_reconstruct_rectangular_even_and_odd_grids`.

- **Given:** Two-channel fields on rectangular grids with every parity and on singleton axes.
- **When:** Set each band's constant matrix to the identity and all other matrices to zero.
- **Expect:** Output equals input within 2e-6 absolute and 2e-5 relative float32 tolerance.
- **Why:** Correct inverse FFT sizes and a squared-window partition must preserve all modes.

### C02f — test_unequal_channel_matrices_have_input_then_output_axis_order

This test aims to verify that SNOConv2d mixes unequal channel counts in the declared order.

Method: `LayerNumericalTests.test_unequal_channel_matrices_have_input_then_output_axis_order`.

- **Given:** Two input fields a and b and three requested output channels.
- **When:** Give every constant matrix columns (2, -1), (0, 3) and (4, 2), with other terms zero.
- **Expect:** The output fields are 2a-b, 3b and 4a+2b.
- **Why:** Transposing matrix axes can go unnoticed when input and output widths happen to match.

### C02g — test_zero_matrices_produce_zero_without_a_bias

This test aims to verify that SNOConv2d has no additive spectral bias.

Method: `LayerNumericalTests.test_zero_matrices_produce_zero_without_a_bias`.

- **Given:** Nonzero input fields and all learned matrices set to zero.
- **When:** Evaluate the layer.
- **Expect:** Every output element equals zero exactly.
- **Why:** An added bias would change the specified homogeneous linear operation.

### C02h — test_mean_depends_only_on_the_dc_multiplier

This test aims to verify that SNOConv2d changes the spatial mean only through its DC coefficient.

Method: `LayerNumericalTests.test_mean_depends_only_on_the_dc_multiplier`.

- **Given:** A seeded scalar layer and a field with mean 2 plus a nonzero cosine mode.
- **When:** Evaluate the layer.
- **Expect:** Its output mean equals 2 times the real learned multiplier at zero frequency.
- **Why:** Off-zero bands must not leak into the constant mode through shifting or axis mistakes.

### C02i — test_self_conjugate_columns_use_the_real_inverse_projection

This test aims to verify that SNOConv2d preserves real-inverse behavior on rFFT boundary columns.

Method: `LayerNumericalTests.test_self_conjugate_columns_use_the_real_inverse_projection`.

- **Given:** A seeded scalar layer and cosines at (ky=1, kx=0) and (ky=1, kx=5).
- **When:** Evaluate each cosine on a 12 by 10 grid.
- **Expect:** The effective coefficient is half of K(1,kx) plus conjugate(K(-1,kx)).
- **Why:** Boundary rows form conjugate pairs; using only one stored coefficient gives the wrong real output.

### C02j — test_fully_self_conjugate_mode_discards_the_imaginary_multiplier

This test aims to verify that SNOConv2d gives no imaginary response at a self-conjugate corner.

Method: `LayerNumericalTests.test_fully_self_conjugate_mode_discards_the_imaginary_multiplier`.

- **Given:** A width-Nyquist checkerboard and nonzero weights only on imaginary basis terms.
- **When:** Evaluate the 12 by 10 layer.
- **Expect:** The real output is zero within 2e-6 absolute tolerance.
- **Why:** A real field cannot carry an independent sine component at this Nyquist corner.

### C02k — test_layer_commutes_with_periodic_integer_translation

This test aims to verify that SNOConv2d is equivariant to periodic grid translations.

Method: `LayerNumericalTests.test_layer_commutes_with_periodic_integer_translation`.

- **Given:** A seeded layer and a field translated by three rows and minus two columns.
- **When:** Compare convolution after translation with translation after convolution.
- **Expect:** Both results agree within 3e-6 absolute and 2e-5 relative tolerance.
- **Why:** A position-independent Fourier multiplier must not introduce location-dependent behavior.

### C02l — test_layer_is_linear_in_the_input

This test aims to verify that SNOConv2d is linear before the surrounding model's activations.

Method: `LayerNumericalTests.test_layer_is_linear_in_the_input`.

- **Given:** Two deterministic fields a and b and a seeded layer.
- **When:** Compare the output for 2a-0.5b with 2*layer(a)-0.5*layer(b).
- **Expect:** Both tensors agree within float32 FFT tolerance.
- **Why:** Nonlinear operations belong to surrounding blocks rather than this spectral multiplier.

### C02m — test_input_gradient_agrees_with_a_directional_finite_difference

This test aims to verify that SNOConv2d differentiates its input through both FFTs.

Method: `LayerNumericalTests.test_input_gradient_agrees_with_a_directional_finite_difference`.

- **Given:** A seeded layer, a deterministic input and an independent perturbation direction.
- **When:** Compare the autograd directional derivative of mean squared output to a centered difference.
- **Expect:** Derivatives agree within 0.5 percent relative and 2e-5 absolute tolerance at step 0.002.
- **Why:** A correct forward pass alone does not establish that training can differentiate through it.

### C02n — test_weight_gradient_agrees_with_a_directional_finite_difference

This test aims to verify that SNOConv2d differentiates all four learned matrix terms.

Method: `LayerNumericalTests.test_weight_gradient_agrees_with_a_directional_finite_difference`.

- **Given:** A seeded two-input, three-output layer and a direction spanning every weight.
- **When:** Compare the autograd directional derivative of mean squared output to a centered difference.
- **Expect:** Derivatives agree within 0.5 percent relative and 2e-5 absolute tolerance at step 0.002.
- **Why:** Dropped, detached or misindexed basis terms can prevent the intended parameters from training.

### C02o — test_noncontiguous_input_has_the_same_result_as_its_copy

This test aims to verify that SNOConv2d accepts noncontiguous BCHW inputs.

Method: `LayerNumericalTests.test_noncontiguous_input_has_the_same_result_as_its_copy`.

- **Given:** A 12 by 20 field sliced to every second column, leaving a 12 by 10 view.
- **When:** Evaluate that view and its contiguous copy.
- **Expect:** Both output tensors are exactly equal.
- **Why:** Ordinary dataset slicing must not require an undocumented contiguous-memory restriction.

### C02p — test_matching_explicit_output_shape_preserves_the_prediction

This test aims to verify that SNOConv2d accepts its own grid as an explicit output shape.

Method: `LayerNumericalTests.test_matching_explicit_output_shape_preserves_the_prediction`.

- **Given:** A 12 by 10 layer and the same input for both evaluations.
- **When:** Evaluate once without output_shape and once with output_shape=[12, 10].
- **Expect:** Both predictions are exactly equal.
- **Why:** Native callers may explicitly pass the unchanged resolution.

### C03a — test_only_four_real_channel_matrices_per_band_are_learned

This test aims to verify that SNOConv2d learns only its four real matrices per band.

Method: `LayerStateTests.test_only_four_real_channel_matrices_per_band_are_learned`.

- **Given:** A two-input, three-output layer with an explicit shear schedule.
- **When:** Inspect its named parameters.
- **Expect:** Only weight exists, with shape (bands, 4, 2, 3) and float32 dtype.
- **Why:** Gates, complex matrices or a bias would change the chosen SNO parameterization.

### C03b — test_initialization_matches_the_declared_normal_scale

This test aims to verify that SNOConv2d initializes weights with its declared channel scale.

Method: `LayerStateTests.test_initialization_matches_the_declared_normal_scale`.

- **Given:** A two-input, three-output layer constructed from PyTorch seed 23.
- **When:** Independently draw a normal tensor of the same shape from seed 23 and divide by four.
- **Expect:** The independently drawn tensor exactly equals weight.
- **Why:** Initialization must preserve the specified four-term and input-channel normalization.

### C03c — test_initialization_advances_only_the_declared_random_draw

This test aims to verify that SNOConv2d consumes only the weight initialization RNG draw.

Method: `LayerStateTests.test_initialization_advances_only_the_declared_random_draw`.

- **Given:** Layer construction and an independent normal draw both start at seed 23.
- **When:** Compare the CPU RNG states after those operations.
- **Expect:** The RNG states are exactly equal.
- **Why:** Building deterministic windows must not reseed or consume additional random values.

### C03d — test_forward_leaves_the_input_unchanged

This test aims to verify that SNOConv2d does not overwrite caller-owned input data.

Method: `LayerStateTests.test_forward_leaves_the_input_unchanged`.

- **Given:** A deterministic input and an exact copy of its values.
- **When:** Evaluate the layer.
- **Expect:** The original input still equals the copy exactly.
- **Why:** Reusing a field in another model or residual path must remain safe.

### C03e — test_forward_does_not_consume_random_values

This test aims to verify that SNOConv2d evaluation leaves the RNG state unchanged.

Method: `LayerStateTests.test_forward_does_not_consume_random_values`.

- **Given:** An already initialized layer and the current CPU RNG state.
- **When:** Evaluate a deterministic input.
- **Expect:** The RNG state is exactly unchanged.
- **Why:** This spectral operation has no stochastic forward behavior.

### C03f — test_transform_is_identity_for_projected_skip_channels

This test aims to verify that SNOConv2d.transform returns fixed-grid skip tensors unchanged.

Method: `LayerStateTests.test_transform_is_identity_for_projected_skip_channels`.

- **Given:** A two-input, three-output layer and an already projected three-channel skip tensor.
- **When:** Call transform with no output shape or the matching shape (12, 10).
- **Expect:** Both calls return the same tensor object.
- **Why:** Neuralop calls transform after its skip projection, whose channels can differ from input channels.

### C03g — test_mutating_configuration_lists_does_not_change_the_layer

This test aims to verify that SNOConv2d owns its grid and shear declarations.

Method: `LayerStateTests.test_mutating_configuration_lists_does_not_change_the_layer`.

- **Given:** Caller-owned size, n_modes and shear lists used to construct a layer.
- **When:** Replace the contents of those lists after construction.
- **Expect:** Evaluation on the original grid gives exactly the original prediction.
- **Why:** Later experiment-configuration edits must not silently alter an existing model.

### C03h — test_layers_own_independent_basis_buffers

This test aims to verify that SNOConv2d does not share writable basis storage between instances.

Method: `LayerStateTests.test_layers_own_independent_basis_buffers`.

- **Given:** Two separately constructed layers with the same grid and shears.
- **When:** Clear the first layer's real and imaginary basis buffers.
- **Expect:** Both buffers in the second layer retain their exact original values.
- **Why:** Shared mutable buffers would allow one model to corrupt another model's operator.

### C03i — test_checkpoint_round_trip_preserves_predictions

This test aims to verify that SNOConv2d predictions survive a serialized state round trip.

Method: `LayerStateTests.test_checkpoint_round_trip_preserves_predictions`.

- **Given:** A seeded layer saved to an in-memory checkpoint and a newly initialized matching layer.
- **When:** Deserialize the checkpoint and load it with strict checking.
- **Expect:** Both layers predict exactly the same output for a fixed input.
- **Why:** Learned matrices, basis buffers and construction metadata must remain reusable together.

### C03j — test_checkpoint_rejects_same_shaped_but_different_shear_layout

This test aims to verify that SNOConv2d rejects a checkpoint whose band meaning differs.

Method: `LayerStateTests.test_checkpoint_rejects_same_shaped_but_different_shear_layout`.

- **Given:** Two 12 by 10 layers using shears (1, 2) and (2, 1), which have equal band counts.
- **When:** Load the first layer's state into the second.
- **Expect:** An error names the incompatible configuration or shear declaration.
- **Why:** Matching parameter shapes cannot establish matching radial and angular band identities.

### C03k — test_checkpoint_rejects_an_unknown_metadata_version

This test aims to verify that SNOConv2d refuses an unknown checkpoint schema version.

Method: `LayerStateTests.test_checkpoint_rejects_an_unknown_metadata_version`.

- **Given:** A saved layer state whose extra-state version is changed from one to 999.
- **When:** Load that state into a matching layer.
- **Expect:** An error identifies the incompatible version or configuration.
- **Why:** Future parameter interpretations must not be silently accepted as today's contract.

### C03l — test_constructor_ignores_global_default_dtype_and_device

This test aims to verify that SNOConv2d explicitly creates float32 CPU state.

Method: `LayerStateTests.test_constructor_ignores_global_default_dtype_and_device`.

- **Given:** PyTorch's default dtype is float64 inside a default meta-device context.
- **When:** Construct a layer and inspect its parameters and buffers.
- **Expect:** Every tensor is float32 on CPU.
- **Why:** Global settings must not silently alter the declared initialization precision or placement.

### C03m — test_real_module_conversion_preserves_the_imaginary_basis

This test aims to verify that SNOConv2d.float keeps its directional imaginary basis intact.

Method: `LayerStateTests.test_real_module_conversion_preserves_the_imaginary_basis`.

- **Given:** A layer with a nonzero imaginary basis buffer and its original prediction.
- **When:** Apply float() to the module and evaluate the same input.
- **Expect:** The imaginary buffer and prediction are exactly unchanged.
- **Why:** Storing a complex buffer directly could silently discard its imaginary part during real conversion.

### C03n — test_dense_backend_implementation_labels_are_equivalent

This test aims to verify that SNOConv2d treats both supported dense implementation labels identically.

Method: `LayerStateTests.test_dense_backend_implementation_labels_are_equivalent`.

- **Given:** Two layers initialized from seed 47 with implementation factorized and reconstructed.
- **When:** Evaluate both on the same input with factorization=None.
- **Expect:** Their predictions are exactly equal.
- **Why:** Both backend labels denote the same contraction when there is no tensor factorization.

### C03o — test_empty_decomposition_dictionary_matches_omission

This test aims to verify that SNOConv2d accepts neuralop's empty decomposition dictionary.

Method: `LayerStateTests.test_empty_decomposition_dictionary_matches_omission`.

- **Given:** Two equally seeded dense layers, one with decomposition_kwargs={} and one with None.
- **When:** Evaluate the same input.
- **Expect:** Their predictions are exactly equal.
- **Why:** The two empty native declarations carry no decomposition instructions.

### C03p — test_checkpoint_rejects_equal_rfft_shapes_with_different_spatial_widths

This test aims to verify that SNOConv2d checks spatial size rather than only stored spectral shape.

Method: `LayerStateTests.test_checkpoint_rejects_equal_rfft_shapes_with_different_spatial_widths`.

- **Given:** Full-band layers for widths 10 and 11, both with height 12 and six rFFT columns.
- **When:** Load the even-width layer's state into the odd-width layer.
- **Expect:** An error identifies the incompatible size or configuration.
- **Why:** Equal parameter and buffer shapes cannot distinguish different inverse-FFT widths.

### N02a — test_every_native_block_uses_an_independent_sno_layer

This test aims to verify that build_sno installs one independent SNOConv2d in each native block.

Method: `ModelTests.test_every_native_block_uses_an_independent_sno_layer`.

- **Given:** A model requested with two blocks and hidden width four.
- **When:** Inspect its native spectral layers and their parameter storage.
- **Expect:** Both layers are SNOConv2d instances with distinct weight storage.
- **Why:** Reusing one layer instance would unintentionally tie the learned operators across depth.

### N02b — test_default_depth_is_four

This test aims to verify that build_sno uses four layers when depth is omitted.

Method: `ModelTests.test_default_depth_is_four`.

- **Given:** Explicit channel counts, size and shear schedule, with no n_layers argument.
- **When:** Construct the model.
- **Expect:** Exactly four spectral layers are present.
- **Why:** The convenience entry point must give its documented default depth a stable meaning.

### N02c — test_prediction_matches_an_explicit_native_architecture

This test aims to verify that build_sno preserves the explicitly specified native backbone computation.

Method: `ModelTests.test_prediction_matches_an_explicit_native_architecture`.

- **Given:** The public builder and an independent native FNO declaration each start from seed 31.
- **When:** Evaluate both on two-channel 8 by 9 fields.
- **Expect:** Their three-channel predictions are exactly equal.
- **Why:** A custom spectral method must not silently alter surrounding lifts, skips, normalization or projection.

### N02d — test_input_gradient_matches_the_explicit_native_model

This test aims to verify that build_sno preserves the native derivative with respect to input fields.

Method: `ModelTests.test_input_gradient_matches_the_explicit_native_model`.

- **Given:** Equally seeded public and explicit native models and separate copies of one input.
- **When:** Differentiate each mean squared prediction with respect to its input.
- **Expect:** The finite input gradients are exactly equal.
- **Why:** Backend integration must retain differentiability through skips, normalization and custom convolutions.

### N02e — test_all_model_parameters_receive_native_gradients

This test aims to verify that build_sno preserves gradients for every native model parameter.

Method: `ModelTests.test_all_model_parameters_receive_native_gradients`.

- **Given:** Equally seeded public and explicit native models and a fixed input field.
- **When:** Backpropagate mean squared predictions through each model.
- **Expect:** Corresponding parameters all receive finite and exactly equal gradient tensors.
- **Why:** Correct outputs alone cannot rule out detached spectral weights or missing training paths.

### N02f — test_full_model_checkpoint_restores_predictions

This test aims to verify that build_sno predictions survive native model serialization.

Method: `ModelTests.test_full_model_checkpoint_restores_predictions`.

- **Given:** A seeded model saved to an in-memory checkpoint and a freshly initialized matching model.
- **When:** Load the trusted serialized state using a copy of its mapping.
- **Expect:** Both models produce exactly the same prediction.
- **Why:** Native callable metadata and layer-specific bank state must coexist in a reusable checkpoint.

### N02g — test_builder_consumes_the_same_rng_as_native_construction

This test aims to verify that build_sno uses the same initialization stream as its native declaration.

Method: `ModelTests.test_builder_consumes_the_same_rng_as_native_construction`.

- **Given:** Both construction paths start at seed 41.
- **When:** Read their resulting CPU RNG states.
- **Expect:** The states are exactly equal.
- **Why:** A convenience builder must not reseed experiments or add hidden random draws.

### N02h — test_builder_rejects_unexposed_architecture_options

This test aims to verify that build_sno rejects settings outside its declared model API.

Method: `ModelTests.test_builder_rejects_unexposed_architecture_options`.

- **Given:** An attempted padding override, alternative convolution factory or n_modes override.
- **When:** Call build_sno with that extra keyword.
- **Expect:** TypeError identifies the unexpected keyword.
- **Why:** The common comparison architecture and full-grid spectral contract must remain explicit.

### N02i — test_builder_keeps_the_native_even_height_requirement

This test aims to verify that build_sno retains its shared backbone's documented even-height restriction.

Method: `ModelTests.test_builder_keeps_the_native_even_height_requirement`.

- **Given:** A requested model grid with height seven and width nine.
- **When:** Construct and attempt to evaluate that model.
- **Expect:** ValueError identifies the even-height requirement before a prediction is returned.
- **Why:** Standalone-layer parity support must not be confused with the current shared model contract.

### N02j — test_builder_copies_caller_grid_and_shear_lists

This test aims to verify that build_sno predictions do not follow later caller-list edits.

Method: `ModelTests.test_builder_copies_caller_grid_and_shear_lists`.

- **Given:** A model built from caller-owned size=[8, 9] and shears=[1, 1].
- **When:** Replace those lists with [16, 18] and [2, 2] after construction.
- **Expect:** The original 8 by 9 prediction remains exactly unchanged.
- **Why:** A model's spectral meaning must not depend on mutable experiment configuration.

### N02k — test_model_rejects_a_different_input_grid

This test aims to verify that build_sno enforces its fixed spatial size during model evaluation.

Method: `ModelTests.test_model_rejects_a_different_input_grid`.

- **Given:** A model built for 8 by 9 samples and an 8 by 11 input.
- **When:** Evaluate the model.
- **Expect:** ValueError identifies the spatial size mismatch.
- **Why:** The native backbone must not bypass the custom layer's bank-grid contract.

### N02l — test_model_blocks_have_independent_basis_storage

This test aims to verify that build_sno gives each spectral block its own basis buffers.

Method: `ModelTests.test_model_blocks_have_independent_basis_storage`.

- **Given:** A two-block model with the same grid and shear schedule in both blocks.
- **When:** Inspect the storage addresses of their real and imaginary bases.
- **Expect:** The two real buffers differ in address, as do the two imaginary buffers.
- **Why:** An explicit buffer edit in one block must not unexpectedly affect another block.

## test_training.py

### TR01a — test_model_requires_torch_module

This test aims to verify that OperatorModule rejects objects that are not nn.Module instances.

Method: `TrainingConfigurationTests.test_model_requires_torch_module`.

- **Given:** None, a dictionary or a callable function in place of model.
- **When:** Construct the training adapter.
- **Expect:** TypeError for every value.
- **Why:** Parameter ownership and checkpoint state require a registered PyTorch model.

### TR01b — test_loss_name_must_be_supported

This test aims to verify that OperatorModule rejects unknown loss choices.

Method: `TrainingConfigurationTests.test_loss_name_must_be_supported`.

- **Given:** Loss names "relative", "MSE", an empty string or None.
- **When:** Construct an adapter around LearnedScale.
- **Expect:** ValueError.
- **Why:** A misspelled objective must not silently select a different optimization problem.

### TR01c — test_optimizer_settings_require_real_numbers

This test aims to verify that OperatorModule rejects ambiguous optimizer-setting types.

Method: `TrainingConfigurationTests.test_optimizer_settings_require_real_numbers`.

- **Given:** optimizer.lr or optimizer.weight_decay receives True, a string, None or a complex value.
- **When:** Construct each adapter.
- **Expect:** TypeError.
- **Why:** Optimizer settings must not be inferred through implicit boolean or string conversion.

### TR01d — test_learning_rate_must_be_positive_and_finite

This test aims to verify that OperatorModule requires a positive finite learning rate.

Method: `TrainingConfigurationTests.test_learning_rate_must_be_positive_and_finite`.

- **Given:** Learning rates zero, -0.1, NaN or either infinity.
- **When:** Construct each adapter.
- **Expect:** ValueError.
- **Why:** The declared optimizer must have a usable finite update scale.

### TR01e — test_weight_decay_must_be_nonnegative_and_finite

This test aims to verify that OperatorModule requires nonnegative finite weight decay.

Method: `TrainingConfigurationTests.test_weight_decay_must_be_nonnegative_and_finite`.

- **Given:** Weight decays -0.1, NaN or either infinity.
- **When:** Construct each adapter.
- **Expect:** ValueError.
- **Why:** An invalid regularization setting must fail before training begins.

### TR01f — test_model_must_have_a_trainable_parameter

This test aims to verify that OperatorModule rejects models without trainable parameters.

Method: `TrainingConfigurationTests.test_model_must_have_a_trainable_parameter`.

- **Given:** nn.Identity and a LearnedScale whose only parameter is frozen.
- **When:** Construct each adapter.
- **Expect:** ValueError.
- **Why:** Creating an optimizer for a model that cannot update is an invalid training request.

### TR01g — test_model_parameter_dtype_must_be_supported

This test aims to verify that OperatorModule rejects unsupported parameter precision.

Method: `TrainingConfigurationTests.test_model_parameter_dtype_must_be_supported`.

- **Given:** A trainable scalar parameter stored as float16, float64 or complex128.
- **When:** Construct the adapter.
- **Expect:** TypeError rather than a silent parameter cast.
- **Why:** The adapter's verified training contract uses float32 and native complex64 parameters.

### TR01h — test_setup_rejects_unsupported_trainer_precision

This test aims to verify that OperatorModule.setup requires Trainer precision 32-true.

Method: `TrainingConfigurationTests.test_setup_rejects_unsupported_trainer_precision`.

- **Given:** Trainer declarations for 16-mixed, bf16-mixed or 64-true.
- **When:** Call setup for fitting.
- **Expect:** ValueError before training proceeds.
- **Why:** Automatic precision changes can violate the operator's real and complex parameter contract.

### TR02a — test_adapter_keeps_the_supplied_model_and_parameters

This test aims to verify that OperatorModule owns the supplied model object without copying or casting it.

Method: `TrainingOwnershipAndLossTests.test_adapter_keeps_the_supplied_model_and_parameters`.

- **Given:** An evaluation-mode FNO containing real and native complex parameters.
- **When:** Wrap it in OperatorModule.
- **Expect:** The model, parameter identities, parameter values, dtypes and evaluation mode are unchanged.
- **Why:** Training must update the user's existing operator and preserve its Fourier representation.

### TR02b — test_forward_delegates_without_preprocessing

This test aims to verify that OperatorModule.forward passes the original tensor directly to the model.

Method: `TrainingOwnershipAndLossTests.test_forward_delegates_without_preprocessing`.

- **Given:** A model returning three times its input and an input tensor containing negative and positive values.
- **When:** Call the adapter's forward while observing the model input.
- **Expect:** The model receives the same tensor object and the result equals exactly three times that tensor.
- **Why:** Wrapping a model must not introduce normalization, reshaping or copying during inference.

### TR02c — test_construction_does_not_change_torch_rng_state

This test aims to verify that OperatorModule construction neither reseeds nor consumes the PyTorch RNG.

Method: `TrainingOwnershipAndLossTests.test_construction_does_not_change_torch_rng_state`.

- **Given:** A previously constructed operator and a saved RNG state.
- **When:** Wrap the operator.
- **Expect:** The RNG state remains exactly equal to the saved state.
- **Why:** Adding a training adapter must not change later stochastic initialization or sampling.

### TR02d — test_training_step_does_not_modify_batch_tensors

This test aims to verify that OperatorModule.training_step leaves inputs and targets unchanged.

Method: `TrainingOwnershipAndLossTests.test_training_step_does_not_modify_batch_tensors`.

- **Given:** Distinct input and target tensors and copies of their original values.
- **When:** Calculate and backpropagate a training loss.
- **Expect:** Both original batch tensors retain their values exactly.
- **Why:** Reusing examples across batches or evaluations must not expose hidden preprocessing mutation.

### TR02e — test_mse_loss_and_parameter_gradient_match_manual_answer

This test aims to verify that OperatorModule computes the mean squared error and its correct gradient.

Method: `TrainingOwnershipAndLossTests.test_mse_loss_and_parameter_gradient_match_manual_answer`.

- **Given:** Inputs [1, 2, 3, 4], zero targets and a learned multiplier w=2.
- **When:** Calculate MSE and backpropagate to w.
- **Expect:** Loss equals (4+16+36+64)/4=30 and dL/dw=2*w*(1+4+9+16)/4=30 exactly.
- **Why:** A correct training objective must average all elements and preserve its analytical derivative.

### TR02f — test_mae_loss_and_parameter_gradient_match_manual_answer

This test aims to verify that OperatorModule computes mean absolute error and its correct gradient.

Method: `TrainingOwnershipAndLossTests.test_mae_loss_and_parameter_gradient_match_manual_answer`.

- **Given:** Inputs [1, 2, 3, 4], zero targets and a positive learned multiplier w=2.
- **When:** Calculate MAE and backpropagate to w.
- **Expect:** Loss equals (2+4+6+8)/4=5 and dL/dw=(1+2+3+4)/4=2.5 exactly.
- **Why:** Configurable loss selection must change both the objective and its derivative as declared.

### TR02g — test_train_and_validation_logs_request_sample_weighted_distributed_epoch_means

This test aims to verify that OperatorModule logs each stage with explicit epoch aggregation settings.

Method: `TrainingOwnershipAndLossTests.test_train_and_validation_logs_request_sample_weighted_distributed_epoch_means`.

- **Given:** A batch containing two examples.
- **When:** Run a training step and a validation step while capturing log calls.
- **Expect:** train_loss and val_loss each request on_step=False, on_epoch=True, sync_dist=True and batch_size=2.
- **Why:** Correct distributed and final-short-batch aggregation requires an explicit example count.

### TR02h — test_saved_hyperparameters_exclude_model_objects

This test aims to verify that OperatorModule saves only explicit loss and optimizer configuration.

Method: `TrainingOwnershipAndLossTests.test_saved_hyperparameters_exclude_model_objects`.

- **Given:** An operator with loss="mae" and AdamW options lr=0.03 and weight_decay=0.2.
- **When:** Inspect the adapter's saved hyperparameters.
- **Expect:** Loss and resolved optimizer settings are present, with no model or architecture factory.
- **Why:** Checkpoints should restore into an explicitly rebuilt model rather than pickle an architecture object.

### TR03a — test_batch_requires_exactly_two_ordered_entries

This test aims to verify that OperatorModule requires a two-item tuple or list batch.

Method: `TrainingBatchValidationTests.test_batch_requires_exactly_two_ordered_entries`.

- **Given:** A dictionary, a bare tensor, a one-item tuple or a three-item tuple.
- **When:** Run a training step.
- **Expect:** ValueError for each batch.
- **Why:** Inputs and targets must be explicit rather than inferred from arbitrary loader output.

### TR03b — test_batch_fields_must_be_tensors

This test aims to verify that OperatorModule rejects non-tensor inputs or targets.

Method: `TrainingBatchValidationTests.test_batch_fields_must_be_tensors`.

- **Given:** Either batch entry is a Python list rather than a tensor.
- **When:** Run a training step.
- **Expect:** TypeError.
- **Why:** Implicit array construction could change dtype, device or shape.

### TR03c — test_batch_fields_require_bchw_rank

This test aims to verify that OperatorModule rejects batch fields that do not have four axes.

Method: `TrainingBatchValidationTests.test_batch_fields_require_bchw_rank`.

- **Given:** Either inputs or targets has shape (1, 2, 2), omitting its channel axis.
- **When:** Run a training step.
- **Expect:** ValueError.
- **Why:** Channel insertion and model-specific shape packing must happen explicitly before training.

### TR03d — test_batch_fields_must_have_nonempty_dimensions

This test aims to verify that OperatorModule rejects tensors with empty BCHW dimensions.

Method: `TrainingBatchValidationTests.test_batch_fields_must_have_nonempty_dimensions`.

- **Given:** Shapes with zero examples, zero channels, zero height or zero width.
- **When:** Run training with each empty input and target pair.
- **Expect:** ValueError rather than a NaN reduction or empty optimizer update.
- **Why:** A training batch must contain actual numerical observations.

### TR03e — test_batch_fields_require_float32_without_casting

This test aims to verify that OperatorModule rejects non-float32 batch fields.

Method: `TrainingBatchValidationTests.test_batch_fields_require_float32_without_casting`.

- **Given:** Either inputs or targets uses float64, float16 or integer values.
- **When:** Run a training step.
- **Expect:** TypeError.
- **Why:** The adapter must not silently cast scientific values into its supported precision.

### TR03f — test_batch_fields_must_contain_finite_values

This test aims to verify that OperatorModule rejects nonfinite inputs and targets.

Method: `TrainingBatchValidationTests.test_batch_fields_must_contain_finite_values`.

- **Given:** Either batch field contains NaN, positive infinity or negative infinity.
- **When:** Run a training step.
- **Expect:** ValueError before a loss can be logged or optimized.
- **Why:** Invalid observations must not silently contaminate parameters or reported metrics.

### TR03g — test_input_and_target_batch_counts_must_match

This test aims to verify that OperatorModule rejects different input and target example counts.

Method: `TrainingBatchValidationTests.test_input_and_target_batch_counts_must_match`.

- **Given:** Two input examples and one target example.
- **When:** Run a training step.
- **Expect:** ValueError rather than broadcasting the single target over the batch.
- **Why:** Every input example needs its own explicitly paired target.

### TR03h — test_input_and_target_devices_must_match

This test aims to verify that OperatorModule rejects mismatched batch devices before reading tensor values.

Method: `TrainingBatchValidationTests.test_input_and_target_devices_must_match`.

- **Given:** CPU inputs and a same-shaped target tensor on the metadata-only meta device.
- **When:** Run a training step.
- **Expect:** ValueError identifying the same-device requirement.
- **Why:** Device validation should precede numerical reduction and must not silently transfer targets.

### TR03i — test_prediction_shape_must_match_targets_without_broadcasting

This test aims to verify that OperatorModule rejects a broadcastable prediction-target shape mismatch.

Method: `TrainingBatchValidationTests.test_prediction_shape_must_match_targets_without_broadcasting`.

- **Given:** A (1,1,2,2) prediction and a target of shape (1,1,1,1).
- **When:** Run a training step.
- **Expect:** ValueError requiring an exact shape match.
- **Why:** Broadcasting a scalar spatial target would silently change the supervised task.

### TR03j — test_prediction_requires_float32_tensor

This test aims to verify that OperatorModule rejects predictions outside the float32 tensor contract.

Method: `TrainingBatchValidationTests.test_prediction_requires_float32_tensor`.

- **Given:** A model deliberately returning a dictionary or a float64 tensor.
- **When:** Run a training step with otherwise valid inputs and targets.
- **Expect:** TypeError.
- **Why:** Auxiliary objects and unsupported precision must not be implicitly converted into predictions.

### TR03k — test_prediction_must_be_finite

This test aims to verify that OperatorModule rejects nonfinite model predictions.

Method: `TrainingBatchValidationTests.test_prediction_must_be_finite`.

- **Given:** A model deliberately returning same-shaped float32 NaN predictions.
- **When:** Run a training step on finite data.
- **Expect:** ValueError identifying prediction values.
- **Why:** Finite inputs do not guarantee a numerically valid model output.

### TR03l — test_loss_overflow_is_rejected_even_with_finite_predictions

This test aims to verify that OperatorModule rejects a reduced loss that overflows float32.

Method: `TrainingBatchValidationTests.test_loss_overflow_is_rejected_even_with_finite_predictions`.

- **Given:** Finite predictions of 1e20 and zero targets under MSE.
- **When:** Square and reduce the prediction errors during training.
- **Expect:** ValueError identifying the nonfinite loss.
- **Why:** Squaring a finite error can overflow before any optimizer step occurs.

### TR04a — test_adamw_uses_requested_settings_and_only_trainable_parameters

This test aims to verify that configure_optimizers builds AdamW over exactly the trainable model parameters.

Method: `TrainingIntegrationTests.test_adamw_uses_requested_settings_and_only_trainable_parameters`.

- **Given:** One trainable scalar, one frozen scalar and AdamW settings lr=0.03 and weight_decay=0.2.
- **When:** Configure the optimizer.
- **Expect:** AdamW contains only the trainable scalar at lr=0.03 and exempts it from weight decay.
- **Why:** Frozen parameters must not be optimized, and scalar gates must follow the declared decay exclusion.

### TR04b — test_unet_variants_register_each_trainable_parameter_once

This test aims to verify that configure_optimizers includes each U/IU parameter exactly once.

Method: `TrainingIntegrationTests.test_unet_variants_register_each_trainable_parameter_once`.

- **Given:** U and three-iteration IU enhancements for FNO, SNO, LSNO and LFNO.
- **When:** Wrap each model and inspect its AdamW parameter groups.
- **Expect:** Parameter identities have no duplicates and exactly equal the trainable model parameter set.
- **Why:** Recurrent IU sharing must not multiply optimizer updates to a shared weight.

### TR04c — test_real_trainer_reduces_loss_on_tiny_deterministic_problem

This test aims to verify that OperatorModule can learn a known mapping through a real Lightning Trainer.

Method: `TrainingIntegrationTests.test_real_trainer_reduces_loss_on_tiny_deterministic_problem`.

- **Given:** Four examples of the mapping y=2*x, a learned scalar initialized at zero and AdamW learning rate 0.1.
- **When:** Fit twenty deterministic full-batch epochs on CPU.
- **Expect:** Final MSE is less than one tenth of its initial value and the parameter remains finite.
- **Why:** Correct loss tensors alone do not prove that automatic backward and optimizer stepping are connected.

### TR04d — test_all_operator_families_learn_during_short_cpu_fits

This test aims to verify that the same OperatorModule trains each supported operator family.

Method: `TrainingIntegrationTests.test_all_operator_families_learn_during_short_cpu_fits`.

- **Given:** Small FNO, SNO, LSNO and LFNO models and two fixed 8-by-8 examples with shifted targets.
- **When:** Fit each model for eight full-batch AdamW updates on CPU.
- **Expect:** Each model reduces its MSE and retains finite parameters and connected finite gradients.
- **Why:** Native complex Fourier weights and zero-initialized Lagrangian projections need actual optimization coverage.

### TR04e — test_validation_epoch_loss_weights_unequal_batches_by_sample_count

This test aims to verify that Lightning reports the sample-weighted validation loss across unequal batches.

Method: `TrainingIntegrationTests.test_validation_epoch_loss_weights_unequal_batches_by_sample_count`.

- **Given:** Three examples with individual MSE values 1, 1 and 9, loaded in batches of two and one.
- **When:** Validate with a real single-device Trainer.
- **Expect:** val_loss equals 11/3 within float32 rounding, rather than the unweighted batch mean of 5.
- **Why:** A smaller final batch must not receive the same total weight as a larger batch.

### TR04f — test_lightning_checkpoint_restores_predictions_into_explicit_model

This test aims to verify that OperatorModule checkpoints restore trained predictions into a rebuilt architecture.

Method: `TrainingIntegrationTests.test_lightning_checkpoint_restores_predictions_into_explicit_model`.

- **Given:** An FNO trained for two updates and saved through Lightning.
- **When:** Load its checkpoint while explicitly supplying a newly constructed matching FNO.
- **Expect:** Restored predictions exactly equal the trained model's predictions on CPU.
- **Why:** Checkpoint reuse must preserve learned real and complex weights without relying on a pickled model object.

### TR04g — test_full_resume_restores_optimizer_state_and_matches_uninterrupted_fit

This test aims to verify that resuming OperatorModule restores AdamW state and training progress exactly.

Method: `TrainingIntegrationTests.test_full_resume_restores_optimizer_state_and_matches_uninterrupted_fit`.

- **Given:** Deterministic two-batch epochs for a learned scalar and identical optimizer settings.
- **When:** Compare four uninterrupted epochs with two epochs, a checkpoint, and two resumed epochs.
- **Expect:** Final weights, optimizer moments, optimizer step counts and Trainer global_step match exactly.
- **Why:** Restoring weights alone changes AdamW's next updates and does not resume the same optimization run.

### TR04h — test_checkpoint_training_configuration_cannot_silently_change

This test aims to verify that OperatorModule rejects checkpoint training settings that disagree with its configuration.

Method: `TrainingIntegrationTests.test_checkpoint_training_configuration_cannot_silently_change`.

- **Given:** A version-one checkpoint configuration with a changed loss, learning rate, weight decay or a missing setting.
- **When:** Invoke the checkpoint-load hook on the requested adapter.
- **Expect:** ValueError for every inconsistent declaration.
- **Why:** Resuming under a different objective or optimizer configuration must not happen silently.

### TR04i — test_saved_checkpoint_training_configuration_is_an_independent_snapshot

This test aims to verify that on_save_checkpoint preserves an independent training configuration.

Method: `TrainingIntegrationTests.test_saved_checkpoint_training_configuration_is_an_independent_snapshot`.

- **Given:** An adapter using MAE, learning rate 0.03 and weight decay 0.2.
- **When:** Save checkpoint metadata, then change the live loss and Lightning's hyperparameter dictionary.
- **Expect:** The saved version-one training configuration retains the original loss and nested optimizer values.
- **Why:** Lightning merges load-time overrides into hyper_parameters before the checkpoint-load hook runs.

### TR04j — test_load_from_checkpoint_rejects_training_configuration_overrides

This test aims to verify that load_from_checkpoint rejects changes to saved training settings.

Method: `TrainingIntegrationTests.test_load_from_checkpoint_rejects_training_configuration_overrides`.

- **Given:** A trained scalar checkpoint using MSE, learning rate 0.03 and weight decay 0.1.
- **When:** Load that checkpoint with a changed loss, learning rate or weight decay keyword argument.
- **Expect:** ValueError naming the changed setting for every override.
- **Why:** Lightning's hyperparameter merge must not bypass the original saved-configuration check.

### TR04k — test_checkpoint_requires_saved_training_configuration

This test aims to verify that on_load_checkpoint requires the independent configuration dictionary.

Method: `TrainingIntegrationTests.test_checkpoint_requires_saved_training_configuration`.

- **Given:** A checkpoint with matching Lightning hyperparameters but no training_configuration dictionary.
- **When:** Invoke the checkpoint-load hook with the field absent, None, a list or a string.
- **Expect:** ValueError identifying training_configuration for every malformed checkpoint.
- **Why:** Falling back to Lightning's mutable hyperparameters would reintroduce the override bypass.

### TR04l — test_checkpoint_requires_supported_training_configuration_version

This test aims to verify that on_load_checkpoint requires training configuration schema version one.

Method: `TrainingIntegrationTests.test_checkpoint_requires_supported_training_configuration_version`.

- **Given:** Matching training settings with an absent, zero, two, boolean or string version declaration.
- **When:** Invoke the checkpoint-load hook for each declaration.
- **Expect:** ValueError identifying the unsupported version.
- **Why:** Unknown schemas must not be interpreted as the currently supported saved-configuration contract.

### TR05a — test_plateau_resume_from_train_epoch_checkpoint_matches_uninterrupted_fit

This test aims to verify that OperatorModule resumes plateau scheduling from a train-epoch-end checkpoint exactly.

Method: `TrainingSchedulerTests.test_plateau_resume_from_train_epoch_checkpoint_matches_uninterrupted_fit`.

- **Given:** A learned scalar, lr=0.1, factor=0.5, patience=0 and validation loss fixed at one.
- **When:** Compare four uninterrupted epochs with two epochs and two resumed from the automatic epoch-end checkpoint.
- **Expect:** Final weights, AdamW state, scheduler state and global step match exactly on CPU.
- **Why:** Epoch-end checkpointing precedes scheduler updates, so one pending validation observation must be replayed.

### TR05b — test_plateau_resume_from_validation_checkpoint_matches_uninterrupted_fit

This test aims to verify that OperatorModule resumes plateau scheduling from a validation-end checkpoint exactly.

Method: `TrainingSchedulerTests.test_plateau_resume_from_validation_checkpoint_matches_uninterrupted_fit`.

- **Given:** A learned scalar, a constant validation loss and ModelCheckpoint(save_on_train_epoch_end=False).
- **When:** Compare four uninterrupted epochs with two epochs and two resumed from its automatic validation-end checkpoint.
- **Expect:** Final weights, AdamW state, scheduler state and global step match exactly on CPU.
- **Why:** Validation-end saving happens before the train-epoch-end hook and must still preserve the pending scheduler observation.

### TR05c — test_module_owns_nested_optimizer_settings

This test aims to verify that OperatorModule copies the caller's nested optimizer settings.

Method: `TrainingSchedulerTests.test_module_owns_nested_optimizer_settings`.

- **Given:** A caller dictionary declaring plateau patience=2.
- **When:** Construct the module, then change the caller's nested patience to 9.
- **Expect:** The module's saved optimizer retains patience=2.
- **Why:** Reusing a settings dictionary for another run must not change this module's checkpoint configuration.

### TR05d — test_checkpoint_rejects_changed_scheduler_settings

This test aims to verify that OperatorModule rejects a changed nested scheduler configuration when loading a checkpoint.

Method: `TrainingSchedulerTests.test_checkpoint_rejects_changed_scheduler_settings`.

- **Given:** Matching loss and optimizer values except a saved plateau patience changed from zero to three.
- **When:** Load the checkpoint training configuration.
- **Expect:** ValueError identifying optimizer configuration.
- **Why:** Restoring weights under a different scheduler must not be mistaken for continuation of the same training run.

### TR05e — test_epoch_learning_rate_log_uses_current_optimizer_value

This test aims to verify that OperatorModule logs the current optimizer learning rate at the start of an epoch.

Method: `TrainingSchedulerTests.test_epoch_learning_rate_log_uses_current_optimizer_value`.

- **Given:** A module configured at lr=0.1 whose live optimizer has already been reduced to 0.025.
- **When:** Call on_train_epoch_start while observing its log call.
- **Expect:** The logged lr is 0.025 with epoch-only distributed synchronization.
- **Why:** Reporting the initial configuration would conceal reductions made by the scheduler.

## test_training_distributed.py

### TD01a — test_distributed_sampler_visits_disjoint_training_shards

This test aims to verify that Lightning splits training examples across two ranks.

Method: `DistributedTrainingTests.test_distributed_sampler_visits_disjoint_training_shards`.

- **Given:** Eight examples and two CPU workers for FNO, SNO, LSNO, LFNO, U-FNO and IU-LSNO.
- **When:** Inspect the actual distributed sampler indices used by each fit.
- **Expect:** Two disjoint four-example shards together contain indices zero through seven.
- **Why:** Running replicas on identical batches would not provide data-parallel training.

### TD01b — test_ddp_synchronizes_different_initializations

This test aims to verify that DDP broadcasts one initial model to both ranks.

Method: `DistributedTrainingTests.test_ddp_synchronizes_different_initializations`.

- **Given:** Each rank initializes the same model family using a different seed.
- **When:** Compare parameter digests at the start of distributed training.
- **Expect:** The digests match for every model family.
- **Why:** Gradient averaging assumes all ranks start from identical parameter values.

### TD01c — test_distributed_updates_remain_synchronized

This test aims to verify that training leaves all model parameters equal across ranks.

Method: `DistributedTrainingTests.test_distributed_updates_remain_synchronized`.

- **Given:** Four optimizer updates on different local batches for each model family.
- **When:** Compare all parameter bytes after the two-epoch fit.
- **Expect:** The final digests match between ranks and differ from their initial digest.
- **Why:** Successful launch alone does not establish that distributed gradients update replicas consistently.

### TD01d — test_native_complex_fourier_weights_are_updated

This test aims to verify that native complex Fourier parameters participate in DDP updates.

Method: `DistributedTrainingTests.test_native_complex_fourier_weights_are_updated`.

- **Given:** FNO, LSNO, LFNO and their selected enhancements contain native complex weights.
- **When:** Compare these parameters before and after four distributed updates.
- **Expect:** Every Fourier-containing family retains complex parameters and changes at least one.
- **Why:** Synchronizing only real parameters would silently leave Fourier cores or transport predictors untrained.

### TD01e — test_optimizer_advances_once_per_distributed_batch

This test aims to verify that each rank performs the expected number of optimizer updates.

Method: `DistributedTrainingTests.test_optimizer_advances_once_per_distributed_batch`.

- **Given:** Four examples per rank, batch size two and two epochs.
- **When:** Read AdamW step counters after each fit.
- **Expect:** Every initialized optimizer state has step count four on both ranks.
- **Why:** Accidental extra updates would change the learning schedule across model families or workers.

### TD01f — test_distributed_validation_matches_global_example_mean

This test aims to verify that val_loss weights unequal local batches across ranks.

Method: `DistributedTrainingTests.test_distributed_validation_matches_global_example_mean`.

- **Given:** Eight distinct examples, two validation shards and local batches of sizes three and one.
- **When:** Compare logged val_loss with a direct mean squared error over all eight examples.
- **Expect:** Both ranks agree with the direct calculation within 3e-6 relative and absolute tolerance.
- **Why:** Averaging batch means equally would overweight each rank's shorter final batch.

### TD01g — test_short_distributed_fits_keep_parameters_finite

This test aims to verify that the tested distributed fits retain finite model parameters.

Method: `DistributedTrainingTests.test_short_distributed_fits_keep_parameters_finite`.

- **Given:** Four AdamW updates at learning rate 0.005 on the fixed eight-example fixture.
- **When:** Check every parameter after fitting each model family on two CPU ranks.
- **Expect:** All real and complex parameters remain finite.
- **Why:** Agreement between replicas would also hold if both replicas had identical invalid values.

## test_trajectory_pairs.py

### TP01a — test_single_frame_values_follow_saved_record_and_time_order

This test aims to verify that trajectory_pairs returns every adjacent frame in saved role order.

Method: `TrajectoryPairTests.test_single_frame_values_follow_saved_record_and_time_order`.

- **Given:** Four-frame trajectories in catalog order c,a,d,b and training order b,a.
- **When:** Build the default history-one datasets.
- **Expect:** Six training pairs, with b's 0-to-1, 1-to-2 and 2-to-3 pairs before a's pairs.
- **Why:** Sorting catalog entries or skipping an endpoint would change the training examples.

### TP01b — test_history_packs_oldest_time_then_physical_channels

This test aims to verify that trajectory_pairs packs history channels in chronological order.

Method: `TrajectoryPairTests.test_history_packs_oldest_time_then_physical_channels`.

- **Given:** Four-frame trajectories with two channels on a rectangular 2-by-3 grid.
- **When:** Read the first training sample with history two.
- **Expect:** Input channels contain b.frame0.u, b.frame0.v, b.frame1.u, b.frame1.v; target is frame two.
- **Why:** Reversing time, interleaving channels or transposing space would train a different operator.

### TP01c — test_history_count_is_number_of_input_frames

This test aims to verify that trajectory_pairs creates T-minus-history samples per trajectory.

Method: `TrajectoryPairTests.test_history_count_is_number_of_input_frames`.

- **Given:** Two training trajectories with four frames each.
- **When:** Request history lengths one, two and three.
- **Expect:** Training sample counts six, four and two respectively.
- **Why:** Counting prior frames instead of all input frames creates an off-by-one window.

### TP01d — test_final_complete_history_predicts_last_frame

This test aims to verify that trajectory_pairs retains the final complete history window.

Method: `TrajectoryPairTests.test_final_complete_history_predicts_last_frame`.

- **Given:** A four-frame validation trajectory and history three.
- **When:** Read its sole sample.
- **Expect:** Input frames zero, one and two predict target frame three.
- **Why:** Requiring a frame after the target would wrongly discard the last observation.

### TP01e — test_windows_never_cross_record_boundaries

This test aims to verify that trajectory_pairs never joins neighboring trajectory records.

Method: `TrajectoryPairTests.test_windows_never_cross_record_boundaries`.

- **Given:** Training record b contains only 100 and record a contains only -100.
- **When:** Build history-three windows for saved order b,a.
- **Expect:** Exactly two samples, each with one identical sentinel in every input and target value.
- **Why:** Concatenating trajectories before slicing would fabricate histories across independent solutions.

### TP01f — test_variable_trajectory_lengths_keep_all_complete_samples

This test aims to verify that trajectory_pairs allows different trajectory lengths.

Method: `TrajectoryPairTests.test_variable_trajectory_lengths_keep_all_complete_samples`.

- **Given:** Training b has five frames while training a and validation c have four.
- **When:** Build history-two windows.
- **Expect:** Five training samples and two validation samples, ending b's samples at target four.
- **Why:** Duration differences need not discard observations or cause cross-record padding.

### TP01g — test_roles_retain_saved_record_and_group_membership

This test aims to verify that trajectory_pairs assigns samples exclusively to their saved role.

Method: `TrajectoryPairTests.test_roles_retain_saved_record_and_group_membership`.

- **Given:** Training b,a, validation c and test d are disjoint saved memberships.
- **When:** Explicitly construct all three roles.
- **Expect:** Every sample's record and group match its role, with disjoint identities between roles.
- **Why:** Splitting overlapping windows instead of whole trajectories would leak information across evaluation roles.

### TP01h — test_related_records_remain_separate_windows_in_one_role

This test aims to verify that trajectory_pairs accepts related records within one saved role.

Method: `TrajectoryPairTests.test_related_records_remain_separate_windows_in_one_role`.

- **Given:** Training a and b share group 'related', while validation and test use other groups.
- **When:** Build history-two samples from the valid fold.
- **Expect:** Four training samples retaining their separate a/b record identities and common group.
- **Why:** Related fragments must stay together without being joined into an artificial trajectory.

### TP01i — test_default_roles_do_not_read_test_fields

This test aims to verify that trajectory_pairs leaves test payloads untouched by default.

Method: `TrajectoryPairTests.test_default_roles_do_not_read_test_fields`.

- **Given:** Test record d exposes valid identities but raises if its fields are read.
- **When:** Construct default training and validation datasets.
- **Expect:** Both datasets succeed and no test dataset is returned.
- **Why:** Test values must not contribute to fitting, validation selection or training preprocessing.

### TP01j — test_explicit_test_role_does_not_read_development_fields

This test aims to verify that trajectory_pairs constructs test samples only when requested.

Method: `TrajectoryPairTests.test_explicit_test_role_does_not_read_development_fields`.

- **Given:** Train/validation records raise on field access and test d is readable.
- **When:** Request roles containing only test.
- **Expect:** Three test samples from d and no development datasets.
- **Why:** Evaluation selection must use its saved role without requiring training payloads.

### TP01k — test_validation_value_changes_do_not_change_training_samples

This test aims to verify that trajectory_pairs isolates training values from validation values.

Method: `TrajectoryPairTests.test_validation_value_changes_do_not_change_training_samples`.

- **Given:** Every value of validation c is changed to 1e10 with its metadata unchanged.
- **When:** Build history-two pairs before and after that replacement.
- **Expect:** Exactly equal training samples and validation samples containing the new sentinel.
- **Why:** Held-out values must never influence training inputs or fitted preprocessing.

### TP01l — test_sample_target_does_not_enter_its_input_history

This test aims to verify that trajectory_pairs excludes each sample's target from its own inputs.

Method: `TrajectoryPairTests.test_sample_target_does_not_enter_its_input_history`.

- **Given:** Frame two of training b changes to -700 while its earlier frames stay fixed.
- **When:** Compare the first history-two sample before and after the change.
- **Expect:** Identical input history and a target containing -700.
- **Why:** Using the target to construct the same sample's inputs would leak the answer.

### TP01m — test_later_same_role_history_can_use_an_earlier_target

This test aims to verify that trajectory_pairs retains valid overlap between consecutive samples.

Method: `TrajectoryPairTests.test_later_same_role_history_can_use_an_earlier_target`.

- **Given:** A four-frame training trajectory with history two.
- **When:** Compare the first target and the last two channels of the second input.
- **Expect:** Equal frame-two values, still belonging to the same trajectory and role.
- **Why:** Same-role temporal overlap is valid and must not be mistaken for cross-role leakage.

### TP01n — test_input_mutation_cannot_change_overlapping_or_repeated_reads

This test aims to verify that trajectory_pairs returns independent writable input tensors.

Method: `TrajectoryPairTests.test_input_mutation_cannot_change_overlapping_or_repeated_reads`.

- **Given:** Two overlapping history-two samples from immutable training b.
- **When:** Change frame one's first value in the first returned input to -999.
- **Expect:** Raw b, a repeated first read and the overlapping second read retain value 112.
- **Why:** Augmentation must not contaminate another training sample through shared storage.

### TP01o — test_target_mutation_cannot_change_later_inputs

This test aims to verify that trajectory_pairs returns targets without shared writable storage.

Method: `TrajectoryPairTests.test_target_mutation_cannot_change_later_inputs`.

- **Given:** First target frame two also appears in the next sample's input history.
- **When:** Replace the returned first target with -999.
- **Expect:** Repeated target access and later input channels retain their original frame-two values.
- **Why:** Target-side transforms must not alter future inputs through temporal overlap.

### TP01p — test_lineage_reports_exact_indices_and_physical_times

This test aims to verify that sample_info identifies every observation used by a sample.

Method: `TrajectoryPairTests.test_lineage_reports_exact_indices_and_physical_times`.

- **Given:** Training b has quarter-second observations and history two.
- **When:** Read metadata for its second sample.
- **Expect:** Record b, group-b, input frames [1,2] at [.25,.5] and target frame 3 at .75.
- **Why:** Tensor shapes alone cannot reconstruct the scientific origin of training examples.

### TP01q — test_lineage_lists_are_owned_by_each_result

This test aims to verify that sample_info returns independently owned index and time lists.

Method: `TrajectoryPairTests.test_lineage_lists_are_owned_by_each_result`.

- **Given:** A metadata result for the first history-two sample.
- **When:** Mutate its input frame and physical-time lists.
- **Expect:** A repeated metadata call still reports [0,1] and [0,.25].
- **Why:** Experiment bookkeeping must not mutate the dataset's authoritative sample lineage.

### TP01r — test_description_reports_packed_and_physical_shapes

This test aims to verify that trajectory_pairs describes packed inputs and scientific target channels.

Method: `TrajectoryPairTests.test_description_reports_packed_and_physical_shapes`.

- **Given:** Two channels on a 2-by-3 grid, quarter-second observations and history two.
- **When:** Build datasets and inspect their shared description.
- **Expect:** Input shape [4,2,3], target shape [2,2,3], history two and unchanged channel/grid/unit metadata.
- **Why:** Model dimensions and reproducibility records must distinguish history channels from physical channels.

### TP01s — test_absolute_time_origins_may_differ

This test aims to verify that trajectory_pairs permits different absolute time origins.

Method: `TrajectoryPairTests.test_absolute_time_origins_may_differ`.

- **Given:** Validation c begins at time 10 with the same quarter-second intervals as training.
- **When:** Build history-two samples.
- **Expect:** Shared time_step .25 and validation metadata preserving input times [10,10.25] and target 10.5.
- **Why:** Equal autonomous prediction intervals do not require every trajectory to start at the same time.

### TP01t — test_float64_coordinate_rounding_does_not_reject_uniform_steps

This test aims to verify that trajectory_pairs tolerates rounding in regularly sampled physical times.

Method: `TrajectoryPairTests.test_float64_coordinate_rounding_does_not_reject_uniform_steps`.

- **Given:** Time vectors arange(4)*.1 and 10+arange(4)*.1 differ slightly in their float64 intervals.
- **When:** Construct history-two samples together.
- **Expect:** Successful selection with a time step equal to .1 within relative tolerance 1e-10.
- **Why:** Exact subtraction equality would reject a common uniform grid because of representation error.

### TP01u — test_record_iterators_preserve_saved_order

This test aims to verify that trajectory_pairs uses saved memberships rather than catalog iteration order.

Method: `TrajectoryPairTests.test_record_iterators_preserve_saved_order`.

- **Given:** The same catalog supplied as a reversed single-use iterator.
- **When:** Build history-two datasets.
- **Expect:** Training lineage remains b,b,a,a.
- **Why:** Filesystem or iterator order must not change the identity of generated training samples.

### TP01v — test_dataloader_collates_packed_inputs_and_single_targets

This test aims to verify that trajectory_pairs works with ordinary PyTorch batch collation.

Method: `TrajectoryPairTests.test_dataloader_collates_packed_inputs_and_single_targets`.

- **Given:** History-two samples with two channels and a 2-by-3 grid.
- **When:** Read an unshuffled batch of three samples from DataLoader.
- **Expect:** Float32 input shape (3,4,2,3) and target shape (3,2,2,3).
- **Why:** The reusable slicer must deliver the batch contract expected by spectral training models.

### TP01w — test_out_of_range_indices_are_rejected

This test aims to verify that trajectory datasets reject indices outside their sample count.

Method: `TrajectoryPairTests.test_out_of_range_indices_are_rejected`.

- **Given:** A history-two validation dataset containing two samples.
- **When:** Request tensor or metadata index two.
- **Expect:** IndexError instead of padding, wrapping or inventing a sample.
- **Why:** An out-of-range observation must not silently select a different trajectory.

### TP01x — test_negative_indices_select_the_same_sample_and_lineage

This test aims to verify that trajectory dataset indices follow normal Python negative indexing.

Method: `TrajectoryPairTests.test_negative_indices_select_the_same_sample_and_lineage`.

- **Given:** A history-two validation dataset containing two samples.
- **When:** Read tensors and lineage at indices minus one and one.
- **Expect:** Exactly equal tensors and metadata for the final sample.
- **Why:** Tensor and lineage access must identify the same observation under standard sequence indexing.

### TP01y — test_slicing_does_not_change_global_random_streams

This test aims to verify that trajectory_pairs leaves global random streams unchanged.

Method: `TrajectoryPairTests.test_slicing_does_not_change_global_random_streams`.

- **Given:** Saved Python, NumPy and PyTorch CPU RNG states before dataset construction.
- **When:** Build history-two datasets and read every sample and its lineage.
- **Expect:** Every global RNG state remains exactly equal to its saved state.
- **Why:** Deterministic slicing must not perturb model initialization or a training sampler's random stream.

### TP01z — test_description_preserves_channel_specific_units

This test aims to verify that trajectory_pairs preserves distinct physical units per channel.

Method: `TrajectoryPairTests.test_description_preserves_channel_specific_units`.

- **Given:** All selected trajectories declare channel units metres and metres/second with no shared unit.
- **When:** Build history-two datasets and inspect their description.
- **Expect:** unit remains None and channel_units remains ['m','m/s'].
- **Why:** Packing temporal histories must not replace physical component units with invented shared units.

### TP02a — test_history_requires_an_exact_python_integer

This test aims to verify that trajectory_pairs rejects non-integer history lengths.

Method: `TrajectoryPairValidationTests.test_history_requires_an_exact_python_integer`.

- **Given:** History True, 1.0, '1', None or NumPy integer one.
- **When:** Construct next-frame datasets.
- **Expect:** TypeError naming history.
- **Why:** A frame count must be explicitly specified without coercion or boolean ambiguity.

### TP02b — test_history_must_be_positive

This test aims to verify that trajectory_pairs rejects empty or negative input histories.

Method: `TrajectoryPairValidationTests.test_history_must_be_positive`.

- **Given:** History zero or minus one.
- **When:** Construct next-frame datasets.
- **Expect:** ValueError naming history.
- **Why:** Every supervised sample needs at least one earlier input frame.

### TP02c — test_field_name_must_be_nonblank

This test aims to verify that trajectory_pairs requires an explicit scientific field name.

Method: `TrajectoryPairValidationTests.test_field_name_must_be_nonblank`.

- **Given:** Field names '', whitespace, None or an integer.
- **When:** Construct next-frame datasets.
- **Expect:** ValueError naming field.
- **Why:** Automatically choosing a record field could mix state and coefficient arrays.

### TP02d — test_roles_must_not_be_empty

This test aims to verify that trajectory_pairs rejects an empty role selection.

Method: `TrajectoryPairValidationTests.test_roles_must_not_be_empty`.

- **Given:** No requested roles.
- **When:** Construct datasets.
- **Expect:** ValueError explaining that roles must not be empty.
- **Why:** An empty result cannot define a shared scientific sample description.

### TP02e — test_roles_must_be_known_names

This test aims to verify that trajectory_pairs rejects unrecognized role names.

Method: `TrajectoryPairValidationTests.test_roles_must_be_known_names`.

- **Given:** A requested role 'validation', 'tst', None or an integer.
- **When:** Construct datasets.
- **Expect:** ValueError listing the accepted train, val and test names.
- **Why:** Misspelled evaluation roles must not silently select or omit records.

### TP02f — test_roles_must_be_unique

This test aims to verify that trajectory_pairs rejects duplicate requested roles.

Method: `TrajectoryPairValidationTests.test_roles_must_be_unique`.

- **Given:** The requested role sequence train, train.
- **When:** Construct datasets.
- **Expect:** ValueError naming duplicate roles.
- **Why:** A dictionary must not silently overwrite a previously assembled role.

### TP02g — test_roles_cannot_be_one_string

This test aims to verify that trajectory_pairs rejects a bare string instead of a role sequence.

Method: `TrajectoryPairValidationTests.test_roles_cannot_be_one_string`.

- **Given:** roles='train' rather than ('train',).
- **When:** Construct datasets.
- **Expect:** TypeError explaining that a role-name iterable is required.
- **Why:** Iterating over characters must not produce confusing role errors.

### TP02h — test_fold_requires_validated_membership_type

This test aims to verify that trajectory_pairs requires a FoldMembership object.

Method: `TrajectoryPairValidationTests.test_fold_requires_validated_membership_type`.

- **Given:** A plain dictionary pretending to describe fold roles.
- **When:** Construct datasets.
- **Expect:** TypeError naming FoldMembership.
- **Why:** Saved role validation must not be bypassed through an ambiguous container.

### TP02i — test_duplicate_catalog_record_ids_are_rejected

This test aims to verify that trajectory_pairs rejects repeated catalog record IDs.

Method: `TrajectoryPairValidationTests.test_duplicate_catalog_record_ids_are_rejected`.

- **Given:** Catalog record b appears twice, even with identical content.
- **When:** Construct datasets.
- **Expect:** ValueError identifying duplicate record b.
- **Why:** Building a dictionary must not silently replace an ambiguous scientific identity.

### TP02j — test_missing_fold_reference_is_rejected_before_slicing

This test aims to verify that trajectory_pairs checks every saved record reference before field access.

Method: `TrajectoryPairValidationTests.test_missing_fold_reference_is_rejected_before_slicing`.

- **Given:** Test d is absent from the catalog and all remaining fields raise if accessed.
- **When:** Construct the default development datasets.
- **Expect:** ValueError naming missing test record d before any field access.
- **Why:** An incomplete catalog must not be accepted merely because its missing role is held out.

### TP02k — test_catalog_groups_must_match_saved_references

This test aims to verify that trajectory_pairs rejects changed scientific group identities.

Method: `TrajectoryPairValidationTests.test_catalog_groups_must_match_saved_references`.

- **Given:** Catalog record c declares group-b while its saved reference declares group-c.
- **When:** Construct datasets with the original saved fold.
- **Expect:** ValueError naming c and its different group_id.
- **Why:** Changed ancestry must not bypass saved cross-role group separation.

### TP02l — test_fold_record_overlap_is_rechecked

This test aims to verify that trajectory_pairs rechecks disjoint record membership before slicing.

Method: `TrajectoryPairValidationTests.test_fold_record_overlap_is_rechecked`.

- **Given:** A FoldMembership is deliberately corrupted so training b also appears in validation.
- **When:** Construct datasets.
- **Expect:** ValueError reporting that record b occurs in both roles.
- **Why:** Shared train/evaluation trajectories must fail even when an object was altered after construction.

### TP02m — test_fold_group_overlap_is_rechecked

This test aims to verify that trajectory_pairs rechecks scientific-group separation across roles.

Method: `TrajectoryPairValidationTests.test_fold_group_overlap_is_rechecked`.

- **Given:** A corrupted fold assigns distinct validation record c to training record b's group.
- **When:** Construct datasets.
- **Expect:** ValueError naming group-b crossing train and val.
- **Why:** Distinct IDs do not make related trajectory fragments independent evaluation data.

### TP02n — test_duplicate_references_inside_role_are_rechecked

This test aims to verify that trajectory_pairs rechecks uniqueness within each saved role.

Method: `TrajectoryPairValidationTests.test_duplicate_references_inside_role_are_rechecked`.

- **Given:** A corrupted fold lists training b twice.
- **When:** Construct datasets.
- **Expect:** ValueError stating that b occurs twice in training.
- **Why:** Repeated references must not silently overweight one trajectory's windows.

### TP02o — test_missing_selected_field_identifies_record

This test aims to verify that trajectory_pairs identifies a record lacking the selected field.

Method: `TrajectoryPairValidationTests.test_missing_selected_field_identifies_record`.

- **Given:** Training b has a field named coefficient and no state field.
- **When:** Request state histories.
- **Expect:** ValueError naming record b and field state.
- **Why:** A different field must not be selected implicitly when assembling samples.

### TP02p — test_axes_must_declare_time_channel_x_y_order

This test aims to verify that trajectory_pairs rejects undeclared spatial-axis permutations.

Method: `TrajectoryPairValidationTests.test_axes_must_declare_time_channel_x_y_order`.

- **Given:** Training b declares axes time,channel,y,x with matching coordinate lengths.
- **When:** Construct trajectory samples.
- **Expect:** ValueError naming b and the required time/channel/x/y order.
- **Why:** Reinterpreting axis positions would silently transpose the physical grid.

### TP02q — test_evolution_axis_must_be_declared

This test aims to verify that trajectory_pairs requires an explicit time evolution axis.

Method: `TrajectoryPairValidationTests.test_evolution_axis_must_be_declared`.

- **Given:** Training b names a time dimension but declares no evolution axis.
- **When:** Construct trajectory samples.
- **Expect:** ValueError naming b and the trajectory declaration.
- **Why:** A dimension name alone does not establish ordered physical observations.

### TP02r — test_channel_axis_must_be_declared

This test aims to verify that trajectory_pairs requires explicit channel semantics.

Method: `TrajectoryPairValidationTests.test_channel_axis_must_be_declared`.

- **Given:** Training b names a channel dimension but declares neither channel axis nor names.
- **When:** Construct trajectory samples.
- **Expect:** ValueError naming b and the required trajectory declaration.
- **Why:** A model channel must have a known physical component order before history packing.

### TP02s — test_insufficient_frames_are_rejected_without_dropping_records

This test aims to verify that trajectory_pairs rejects trajectories too short for the requested history.

Method: `TrajectoryPairValidationTests.test_insufficient_frames_are_rejected_without_dropping_records`.

- **Given:** Training b contains two frames while history is two.
- **When:** Construct trajectory samples.
- **Expect:** ValueError naming b and the need for more than two frames.
- **Why:** Silently skipping short records would change the authoritative training population.

### TP02t — test_physical_coordinates_cannot_be_invented

This test aims to verify that trajectory_pairs requires time and spatial coordinate vectors.

Method: `TrajectoryPairValidationTests.test_physical_coordinates_cannot_be_invented`.

- **Given:** Training b is missing one of its time, x or y coordinate vectors.
- **When:** Construct trajectory samples.
- **Expect:** ValueError naming b and the required coordinates.
- **Why:** Index positions cannot substitute for physical times or grid geometry.

### TP02u — test_each_trajectory_requires_uniform_observation_intervals

This test aims to verify that trajectory_pairs rejects unequal physical steps within a trajectory.

Method: `TrajectoryPairValidationTests.test_each_trajectory_requires_uniform_observation_intervals`.

- **Given:** Training b has increasing times [0,.25,.5,1.0].
- **When:** Construct next-frame samples.
- **Expect:** ValueError naming b and its nonuniform time step.
- **Why:** The input contains no time-step feature to distinguish .25-second from .5-second predictions.

### TP02v — test_observation_interval_must_agree_across_roles

This test aims to verify that trajectory_pairs rejects different prediction intervals across roles.

Method: `TrajectoryPairValidationTests.test_observation_interval_must_agree_across_roles`.

- **Given:** Validation c has uniform half-second steps while training uses quarter-second steps.
- **When:** Construct the development datasets.
- **Expect:** ValueError naming c and its different time step.
- **Why:** Validation must evaluate the same unconditioned next-frame operator as training.

### TP02w — test_finite_times_must_produce_finite_intervals

This test aims to verify that trajectory_pairs rejects time subtraction overflow.

Method: `TrajectoryPairValidationTests.test_finite_times_must_produce_finite_intervals`.

- **Given:** Training b has finite increasing times [-1e308,1e308,1.1e308,1.2e308].
- **When:** Derive the first next-frame interval.
- **Expect:** ValueError naming b and a nonfinite time step.
- **Why:** Finite observation coordinates do not guarantee a representable physical prediction interval.

### TP02x — test_channel_names_must_agree

This test aims to verify that trajectory_pairs rejects different physical channel ordering.

Method: `TrajectoryPairValidationTests.test_channel_names_must_agree`.

- **Given:** Validation c names its channels v,u while training uses u,v.
- **When:** Construct trajectory samples.
- **Expect:** ValueError naming c and its channel disagreement.
- **Why:** Equal shapes do not make reordered physical components interchangeable.

### TP02y — test_spatial_coordinates_must_agree

This test aims to verify that trajectory_pairs rejects different physical grids.

Method: `TrajectoryPairValidationTests.test_spatial_coordinates_must_agree`.

- **Given:** Validation c changes its second x coordinate from .5 to .6.
- **When:** Construct trajectory samples.
- **Expect:** ValueError naming c and its grid disagreement.
- **Why:** Equal array dimensions can still represent different spatial discretizations.

### TP02z — test_value_units_must_agree

This test aims to verify that trajectory_pairs rejects inconsistent field units.

Method: `TrajectoryPairValidationTests.test_value_units_must_agree`.

- **Given:** Validation c declares kelvin while training fields are dimensionless.
- **When:** Construct trajectory samples.
- **Expect:** ValueError naming c and its unit disagreement.
- **Why:** The slicer does not convert physical units before fitting.

### TP02aa — test_coordinate_units_must_agree

This test aims to verify that trajectory_pairs rejects inconsistent coordinate units.

Method: `TrajectoryPairValidationTests.test_coordinate_units_must_agree`.

- **Given:** Validation c labels its numerical times in minutes while training uses seconds.
- **When:** Construct trajectory samples.
- **Expect:** ValueError naming c and its unit disagreement.
- **Why:** Equal coordinate numbers in different units do not define equal physical prediction intervals.

### TP02ab — test_channel_units_must_agree

This test aims to verify that trajectory_pairs rejects different per-channel units.

Method: `TrajectoryPairValidationTests.test_channel_units_must_agree`.

- **Given:** Channels use metres and metres/second, except validation uses centimetres/second.
- **When:** Construct trajectory samples.
- **Expect:** ValueError naming c and its unit disagreement.
- **Why:** An unknown shared field unit must not conceal a component-specific unit mismatch.

### TP02ac — test_spatial_shape_must_agree

This test aims to verify that trajectory_pairs rejects different spatial array shapes.

Method: `TrajectoryPairValidationTests.test_spatial_shape_must_agree`.

- **Given:** Validation c has a 2-by-4 grid while training uses a 2-by-3 grid.
- **When:** Construct trajectory samples.
- **Expect:** ValueError identifying c's scientific grid disagreement.
- **Why:** Shape disagreement must be reported before a less informative batch-stacking failure.

### TP02ad — test_float32_overflow_is_rejected_before_training

This test aims to verify that trajectory_pairs rejects trajectory values outside float32 range.

Method: `TrajectoryPairValidationTests.test_float32_overflow_is_rejected_before_training`.

- **Given:** Training b contains finite float64 value 1e100 in its first input or final target frame.
- **When:** Construct the datasets.
- **Expect:** ValueError naming b and float32 representability.
- **Why:** An explicit precision conversion must never create infinite model inputs or targets.

### TP02ae — test_small_time_steps_do_not_receive_absolute_tolerance

This test aims to verify that trajectory_pairs compares tiny prediction intervals relatively.

Method: `TrajectoryPairValidationTests.test_small_time_steps_do_not_receive_absolute_tolerance`.

- **Given:** Training intervals are 1e-12 seconds and validation intervals are 2e-12 seconds.
- **When:** Construct datasets.
- **Expect:** ValueError naming c's different time step despite both intervals being tiny.
- **Why:** An absolute comparison tolerance could accept a factor-two error at small physical time scales.

## test_transport.py

### T01a — test_identity_grid_orders_normalized_coordinates_as_x_then_y

This test aims to verify that identity_grid maps array columns to x and rows to y.

Method: `SamplingTests.test_identity_grid_orders_normalized_coordinates_as_x_then_y`.

- **Given:** A two-batch, three-channel field with height four and width six.
- **When:** Construct its identity grid.
- **Expect:** Shape (2,4,6,2), x values (-1,-2/3,-1/3,0,1/3,2/3) and y values (-1,-1/2,0,1/2).
- **Why:** Each axis samples the fixed period [-1,1) once, without storing its duplicate endpoint.

### T01b — test_identity_grid_preserves_input_precision_and_device

This test aims to verify that identity_grid uses its field's dtype and device.

Method: `SamplingTests.test_identity_grid_preserves_input_precision_and_device`.

- **Given:** CPU fields supplied separately in float32 and float64.
- **When:** Construct the identity grid for each field.
- **Expect:** Its dtype and device equal those of the corresponding field.
- **Why:** Coordinate construction must not silently reduce precision or move data.

### T01c — test_sampling_identity_reconstructs_every_batch_and_channel

This test aims to verify that periodic_sample preserves a field at its original pixel coordinates.

Method: `SamplingTests.test_sampling_identity_reconstructs_every_batch_and_channel`.

- **Given:** Distinct values across two batches and three channels on grids (5,6), (2,2), (2,3) and (3,2).
- **When:** Sample an independently constructed identity grid with each interpolation mode and precision.
- **Expect:** The original field is recovered within 2e-5 for float32 or 3e-14 for float64.
- **Why:** Identity transport must preserve all channels and handle the minimum supported padding sizes.

### T01d — test_integer_queries_have_the_correct_shift_sign_and_wrap

This test aims to verify that periodic_sample performs signed periodic integer gathers.

Method: `SamplingTests.test_integer_queries_have_the_correct_shift_sign_and_wrap`.

- **Given:** A 5 by 6 field queried at offsets (dx=2,dy=-1) and (dx=-9,dy=11).
- **When:** Sample with bilinear and bicubic interpolation.
- **Expect:** The answer equals a tensor roll by (-dy,-dx), including shifts beyond a full period.
- **Why:** A positive sampling displacement moves visible data in the opposite direction and must wrap at seams.

### T01e — test_bilinear_corner_query_uses_four_periodic_neighbors

This test aims to verify that periodic_sample interpolates across both periodic seams bilinearly.

Method: `SamplingTests.test_bilinear_corner_query_uses_four_periodic_neighbors`.

- **Given:** A 4 by 5 field and a query at pixel coordinates x=-0.25, y=-0.5.
- **When:** Sample every output point at that location with bilinear interpolation.
- **Expect:** The value is (f[-1,-1]+3*f[-1,0]+f[0,-1]+3*f[0,0])/8 everywhere.
- **Why:** Correct interpolation requires opposite-edge values and the correct fractional corner weights.

### T01f — test_bicubic_corner_query_matches_the_independent_cubic_stencil

This test aims to verify that periodic_sample uses the declared bicubic kernel across both seams.

Method: `SamplingTests.test_bicubic_corner_query_matches_the_independent_cubic_stencil`.

- **Given:** A 5 by 6 field queried halfway between its last and first pixels on both axes.
- **When:** Sample with bicubic interpolation.
- **Expect:** The tensor-product stencil uses weights (-3,19,19,-3)/32 on indices (-2,-1,0,1).
- **Why:** These analytical half-cell weights distinguish the cubic kernel from bilinear interpolation or broken padding.

### T01g — test_adding_whole_coordinate_periods_does_not_change_the_sample

This test aims to verify that periodic_sample has coordinate period two at every grid resolution.

Method: `SamplingTests.test_adding_whole_coordinate_periods_does_not_change_the_sample`.

- **Given:** Fractional queries on 5 by 6 and 8 by 10 grids, shifted by +2 or -2 along either coordinate axis.
- **When:** Compare the shifted and original queries with each interpolation mode.
- **Expect:** Predictions agree within 4e-14 for every sign, axis and resolution.
- **Why:** Refining the grid must not change the physical period represented by a coordinate displacement.

### T01h — test_bilinear_sampling_approaches_the_analytic_translation_under_refinement

This test aims to verify that bilinear periodic_sample approaches an analytic translated sinusoid under refinement.

Method: `SamplingTests.test_bilinear_sampling_approaches_the_analytic_translation_under_refinement`.

- **Given:** sin(pi*x) on [-1,1) grids with widths 10 and 30.
- **When:** Sample 0.5 coordinate units to the right, at shifts of 2.5 and 7.5 pixels.
- **Expect:** Maximum error against cos(pi*x) is smaller on the finer grid.
- **Why:** Correct seam values alone do not establish useful interpolation accuracy between grid points.

### T01i — test_omitted_sampling_mode_means_bilinear

This test aims to verify that periodic_sample defaults to bilinear interpolation.

Method: `SamplingTests.test_omitted_sampling_mode_means_bilinear`.

- **Given:** A fixed field and fractional query grid.
- **When:** Compare sampling with no mode argument and with mode="bilinear".
- **Expect:** Both results are exactly equal.
- **Why:** Map composition relies on the documented default interpolation policy.

### T01j — test_bicubic_sampling_approaches_the_analytic_translation_under_refinement

This test aims to verify that bicubic periodic_sample approaches an analytic translated sinusoid under refinement.

Method: `SamplingTests.test_bicubic_sampling_approaches_the_analytic_translation_under_refinement`.

- **Given:** sin(pi*x) on [-1,1) grids with widths 10 and 30.
- **When:** Sample 0.5 coordinate units to the right, at shifts of 2.5 and 7.5 pixels.
- **Expect:** Maximum error against cos(pi*x) is smaller on the finer grid.
- **Why:** The declared cubic kernel needs an accuracy check without assuming it exactly reproduces every cubic polynomial.

### T01k — test_positive_and_negative_endpoints_sample_the_same_first_pixel

This test aims to verify that periodic_sample identifies coordinates +1 and -1 on the fixed torus.

Method: `SamplingTests.test_positive_and_negative_endpoints_sample_the_same_first_pixel`.

- **Given:** 5 by 6 and 8 by 10 fields queried with either x or y fixed at +1 or -1.
- **When:** Sample with bilinear and bicubic interpolation.
- **Expect:** Both endpoints return the first column for x or the first row for y.
- **Why:** The right endpoint is the periodic copy of the first pixel, rather than the last stored pixel.

### T02a — test_noncommuting_maps_apply_the_outer_map_after_the_inner_map

This test aims to verify that compose_displacements applies its maps in the declared order.

Method: `CompositionTests.test_noncommuting_maps_apply_the_outer_map_after_the_inner_map`.

- **Given:** An outer x displacement that varies by row and an inner translation of one row in y.
- **When:** Compose outer after inner on a 6 by 8 grid.
- **Expect:** The x profile shifts by one sampled row and the y displacement remains one row.
- **Why:** These maps do not commute, so simple addition or reversing the composition produces a different answer.

### T02b — test_zero_displacement_is_the_composition_identity

This test aims to verify that compose_displacements treats a zero map as the identity on either side.

Method: `CompositionTests.test_zero_displacement_is_the_composition_identity`.

- **Given:** A nonconstant two-component displacement and a zero displacement with the same shape.
- **When:** Compose them in either order.
- **Expect:** Both results equal the nonconstant displacement within floating-point interpolation tolerance.
- **Why:** Displacements encode identity as zero, rather than as the coordinate grid itself.

### T02c — test_zero_velocity_has_zero_time_one_displacement

This test aims to verify that exp_velocity maps a zero velocity to the identity displacement.

Method: `CompositionTests.test_zero_velocity_has_zero_time_one_displacement`.

- **Given:** Zero velocities in float32 and float64 and squaring counts zero, one and seven.
- **When:** Exponentiate each velocity.
- **Expect:** Every displacement element is exactly zero with the original dtype.
- **Why:** An initialized zero warp must not move the field.

### T02d — test_constant_velocity_integrates_to_its_exact_translation

This test aims to verify that exp_velocity integrates a constant velocity for one unit of time.

Method: `CompositionTests.test_constant_velocity_integrates_to_its_exact_translation`.

- **Given:** The constant normalized velocity (0.3,-0.4) in float32 and float64.
- **When:** Exponentiate it with zero, one, four or seven squaring steps.
- **Expect:** The displacement equals the original velocity within dtype roundoff.
- **Why:** Scaling by 2**steps must be exactly undone by the repeated time-doubling compositions.

### T02e — test_stationary_shear_has_its_exact_time_one_displacement

This test aims to verify that exp_velocity preserves an analytically solvable nonconstant shear flow.

Method: `CompositionTests.test_stationary_shear_has_its_exact_time_one_displacement`.

- **Given:** Row r has velocity v_x=0.2*sin(2*pi*r/6), v_y=0 on a 6 by 8 grid.
- **When:** Exponentiate it with five squaring steps.
- **Expect:** Its displacement equals the supplied velocity within 3e-14 absolute tolerance.
- **Why:** Each trajectory keeps its y coordinate, so its x velocity stays constant throughout the unit interval.

### T02f — test_zero_squaring_steps_returns_the_initial_euler_displacement

This test aims to verify that exp_velocity with steps=0 returns its initial unit-time Euler displacement.

Method: `CompositionTests.test_zero_squaring_steps_returns_the_initial_euler_displacement`.

- **Given:** A nonconstant two-component velocity and steps=0.
- **When:** Exponentiate the velocity.
- **Expect:** The result equals the input values exactly.
- **Why:** Zero squaring steps must not secretly apply interpolation or another integration rule.

### T02g — test_exponentiated_translation_has_the_same_physical_meaning_at_two_resolutions

This test aims to verify that exp_velocity and periodic_sample share a fixed coordinate domain across resolutions.

Method: `CompositionTests.test_exponentiated_translation_has_the_same_physical_meaning_at_two_resolutions`.

- **Given:** The field sin(pi*x)+0.3*cos(pi*y) on [-1,1)^2, sampled at 8 by 12 and 16 by 24 points.
- **When:** Exponentiate velocity (0.5,-0.5) for unit time and sample the resulting map.
- **Expect:** Both sampled fields equal cos(pi*x)+0.3*sin(pi*y) within 1e-13 absolute tolerance.
- **Why:** A learned coordinate velocity must represent the same physical displacement when the grid is refined.

### T03a — test_field_arguments_must_be_tensors

This test aims to verify that all transport entry points reject non-tensor fields.

Method: `ValidationTests.test_field_arguments_must_be_tensors`.

- **Given:** A Python list supplied as a field or displacement argument.
- **When:** Call identity_grid, periodic_sample, compose_displacements or exp_velocity.
- **Expect:** TypeError reports that the field argument must be a tensor.
- **Why:** The helpers must not silently choose a tensor dtype or device for callers.

### T03b — test_fields_must_have_four_axes

This test aims to verify that all transport entry points require BCHW fields.

Method: `ValidationTests.test_fields_must_have_four_axes`.

- **Given:** A two-dimensional matrix or a tensor with five dimensions.
- **When:** Supply it as a field argument to each transport helper.
- **Expect:** ValueError identifies the required four-axis shape.
- **Why:** Batch, channel and spatial axes must not be guessed from an ambiguous input.

### T03c — test_fields_must_have_nonempty_dimensions

This test aims to verify that transport helpers reject empty field dimensions.

Method: `ValidationTests.test_fields_must_have_nonempty_dimensions`.

- **Given:** A BCHW tensor with each of its four dimensions separately replaced by zero.
- **When:** Supply it to each transport entry point.
- **Expect:** ValueError identifies an empty dimension or the minimum spatial size.
- **Why:** Empty tensors cannot define a sampled periodic field or a valid transport batch.

### T03d — test_spatial_dimensions_must_be_at_least_two

This test aims to verify that transport helpers reject singleton spatial axes.

Method: `ValidationTests.test_spatial_dimensions_must_be_at_least_two`.

- **Given:** A field with height one or width one.
- **When:** Call each transport entry point.
- **Expect:** ValueError reports the minimum spatial size.
- **Why:** The supported circular bicubic padding needs two samples on each spatial axis.

### T03e — test_fields_require_float32_or_float64

This test aims to verify that transport helpers reject unverified field dtypes.

Method: `ValidationTests.test_fields_require_float32_or_float64`.

- **Given:** Integer, float16, bfloat16 and complex64 fields.
- **When:** Supply them to each transport entry point.
- **Expect:** TypeError identifies the allowed float32 or float64 dtypes.
- **Why:** Interpolation and coordinate arithmetic require an explicitly supported real precision.

### T03f — test_fields_must_be_finite

This test aims to verify that transport helpers reject nonfinite field values.

Method: `ValidationTests.test_fields_must_be_finite`.

- **Given:** A field containing NaN, positive infinity or negative infinity at one point.
- **When:** Supply it to each transport entry point.
- **Expect:** ValueError identifies nonfinite values.
- **Why:** Invalid values must not silently contaminate composed maps or sampled fields.

### T03g — test_displacements_require_exactly_two_components

This test aims to verify that displacement operations require x and y channels only.

Method: `ValidationTests.test_displacements_require_exactly_two_components`.

- **Given:** A displacement or velocity with one or three channels.
- **When:** Compose it on either side or call exp_velocity.
- **Expect:** ValueError identifies the two-component channel requirement.
- **Why:** A transport vector must have one x component and one y component.

### T03h — test_sampling_grid_must_be_a_tensor

This test aims to verify that periodic_sample rejects non-tensor query grids.

Method: `ValidationTests.test_sampling_grid_must_be_a_tensor`.

- **Given:** A valid field and a nested Python list in place of its query grid.
- **When:** Sample the field.
- **Expect:** TypeError identifies the grid tensor requirement.
- **Why:** Grid conversion must not silently select coordinate precision or device placement.

### T03i — test_sampling_grid_shape_must_match_the_field

This test aims to verify that periodic_sample requires one x,y query per field output location.

Method: `ValidationTests.test_sampling_grid_shape_must_match_the_field`.

- **Given:** Query grids with a wrong batch count, height, width, component count or rank.
- **When:** Sample a two-batch 5 by 6 field.
- **Expect:** ValueError identifies the grid shape mismatch.
- **Why:** This fixed-grid API must not silently broadcast batches or change spatial resolution.

### T03j — test_sampling_grid_dtype_must_match_the_field

This test aims to verify that periodic_sample rejects mixed coordinate and field precisions.

Method: `ValidationTests.test_sampling_grid_dtype_must_match_the_field`.

- **Given:** A float64 field and a float32 grid of the correct shape.
- **When:** Sample the field.
- **Expect:** TypeError identifies the dtype mismatch.
- **Why:** Silent coordinate casting can change interpolation locations and gradients.

### T03k — test_sampling_grid_must_be_finite

This test aims to verify that periodic_sample refuses nonfinite query coordinates.

Method: `ValidationTests.test_sampling_grid_must_be_finite`.

- **Given:** A grid containing NaN or either infinity in one coordinate.
- **When:** Sample a finite field.
- **Expect:** ValueError identifies nonfinite grid values.
- **Why:** Invalid coordinates must not be interpreted as an ordinary pixel or boundary value.

### T03l — test_sampling_mode_must_be_a_string

This test aims to verify that periodic_sample rejects non-string interpolation modes.

Method: `ValidationTests.test_sampling_mode_must_be_a_string`.

- **Given:** mode supplied as None, True or an integer.
- **When:** Sample a valid field and grid.
- **Expect:** TypeError identifies mode.
- **Why:** The interpolation policy must be an explicit supported name.

### T03m — test_sampling_mode_must_be_bilinear_or_bicubic

This test aims to verify that periodic_sample rejects interpolation modes outside its contract.

Method: `ValidationTests.test_sampling_mode_must_be_bilinear_or_bicubic`.

- **Given:** mode="nearest", "linear" or "BICUBIC".
- **When:** Sample a valid field and grid.
- **Expect:** ValueError identifies mode.
- **Why:** Unsupported names must not fall back silently to another numerical method.

### T03n — test_composed_displacements_must_have_matching_shapes

This test aims to verify that compose_displacements rejects different batch or grid dimensions.

Method: `ValidationTests.test_composed_displacements_must_have_matching_shapes`.

- **Given:** An outer displacement shaped (2,2,5,6) and an inner displacement with a different batch, height or width.
- **When:** Compose them.
- **Expect:** ValueError identifies the shape mismatch.
- **Why:** Map composition requires both displacement fields on the same sampled domain.

### T03o — test_composed_displacements_must_have_matching_dtypes

This test aims to verify that compose_displacements refuses mixed displacement precisions.

Method: `ValidationTests.test_composed_displacements_must_have_matching_dtypes`.

- **Given:** Matching float32 and float64 displacement arrays.
- **When:** Compose them.
- **Expect:** TypeError identifies the dtype mismatch.
- **Why:** Implicit promotion would hide a precision change in the learned map.

### T03p — test_squaring_count_requires_a_python_integer

This test aims to verify that exp_velocity rejects noninteger squaring counts.

Method: `ValidationTests.test_squaring_count_requires_a_python_integer`.

- **Given:** steps supplied as True, 2.0, "2" or None.
- **When:** Exponentiate a valid velocity.
- **Expect:** TypeError identifies steps.
- **Why:** An integration-work count must not depend on implicit conversion.

### T03q — test_squaring_count_cannot_be_negative

This test aims to verify that exp_velocity refuses negative squaring counts.

Method: `ValidationTests.test_squaring_count_cannot_be_negative`.

- **Given:** steps=-1 or steps=-5.
- **When:** Exponentiate a valid velocity.
- **Expect:** ValueError identifies steps.
- **Why:** A negative count has no meaning in the scaling-and-squaring algorithm.

### T03r — test_squaring_count_respects_the_dtype_representability_limit

This test aims to verify that exp_velocity rejects a scaling factor below the dtype's normal range.

Method: `ValidationTests.test_squaring_count_respects_the_dtype_representability_limit`.

- **Given:** A float32 velocity with steps=127 or a float64 velocity with steps=1023.
- **When:** Request exponentiation.
- **Expect:** ValueError identifies the allowed squaring count before interpolation begins.
- **Why:** Excessive scaling can erase velocity values through underflow and needlessly extend the loop.

### T03s — test_sampling_grid_and_field_must_share_a_device

This test aims to verify that periodic_sample rejects a grid on a different device before reading its values.

Method: `ValidationTests.test_sampling_grid_and_field_must_share_a_device`.

- **Given:** A CPU field and a matching float64 grid on the shape-only meta device.
- **When:** Sample the field.
- **Expect:** ValueError identifies the device mismatch.
- **Why:** A learned map and its field must move together; this check does not require a physical accelerator.

### T03t — test_composed_displacements_must_share_a_device

This test aims to verify that compose_displacements rejects maps on different devices before inspecting their values.

Method: `ValidationTests.test_composed_displacements_must_share_a_device`.

- **Given:** Matching float64 outer and inner arrays on CPU and the shape-only meta device.
- **When:** Compose the maps.
- **Expect:** ValueError identifies the device mismatch.
- **Why:** Cross-device composition is not part of this numerical API.

### T03u — test_finite_coordinates_that_overflow_pixel_conversion_are_rejected

This test aims to verify that periodic_sample catches overflow while converting finite coordinates to pixels.

Method: `ValidationTests.test_finite_coordinates_that_overflow_pixel_conversion_are_rejected`.

- **Given:** A finite float32 grid filled with the dtype's largest value on a 5 by 6 field.
- **When:** Convert its normalized coordinates into pixel indices during sampling.
- **Expect:** ValueError identifies nonfinite sampling coordinates.
- **Why:** Finite user input alone does not guarantee finite intermediate arithmetic.

### T03v — test_bicubic_output_overflow_is_rejected

This test aims to verify that periodic_sample rejects overflow caused by bicubic overshoot.

Method: `ValidationTests.test_bicubic_output_overflow_is_rejected`.

- **Given:** Finite float32 seam values whose negative outer stencil weights make the interpolated result exceed the dtype maximum.
- **When:** Sample halfway across the x seam with bicubic interpolation.
- **Expect:** ValueError identifies the nonfinite sampled field.
- **Why:** Bicubic interpolation can exceed the input range even when every supplied field value is finite.

### T03w — test_composition_result_overflow_is_rejected

This test aims to verify that compose_displacements rejects an overflowing displacement sum.

Method: `ValidationTests.test_composition_result_overflow_is_rejected`.

- **Given:** Two finite constant float32 maps, each equal to three quarters of the dtype maximum on a 2 by 2 grid.
- **When:** Compose the maps, which adds their constant displacements.
- **Expect:** ValueError identifies the nonfinite composed displacement.
- **Why:** Input validation does not guarantee that adding two valid maps remains representable.

### T04a — test_identity_grid_leaves_the_field_unchanged

This test aims to verify that identity_grid does not overwrite its reference field.

Method: `GradientAndOwnershipTests.test_identity_grid_leaves_the_field_unchanged`.

- **Given:** A deterministic field and an exact copy of its values.
- **When:** Construct its identity grid.
- **Expect:** The field still equals the copy exactly.
- **Why:** Constructing coordinates must not alter data shared by model branches.

### T04b — test_sampling_leaves_the_field_and_grid_unchanged

This test aims to verify that periodic_sample does not overwrite caller-owned field or grid tensors.

Method: `GradientAndOwnershipTests.test_sampling_leaves_the_field_and_grid_unchanged`.

- **Given:** A field, a fractional query grid and exact copies of both.
- **When:** Sample using each interpolation mode.
- **Expect:** Both input tensors retain their exact values.
- **Why:** The same field and coordinates may be reused by other model computations.

### T04c — test_composition_leaves_both_displacements_unchanged

This test aims to verify that compose_displacements does not modify either supplied displacement.

Method: `GradientAndOwnershipTests.test_composition_leaves_both_displacements_unchanged`.

- **Given:** Two nonconstant displacement tensors and exact copies of their values.
- **When:** Compose the maps.
- **Expect:** Both original arrays remain exactly unchanged.
- **Why:** In-place map updates would corrupt inputs needed by later compositions or autograd.

### T04d — test_exponentiation_leaves_the_velocity_unchanged

This test aims to verify that exp_velocity does not overwrite its velocity field.

Method: `GradientAndOwnershipTests.test_exponentiation_leaves_the_velocity_unchanged`.

- **Given:** A nonconstant velocity and an exact copy of its values.
- **When:** Exponentiate it with four squaring steps.
- **Expect:** The velocity remains exactly unchanged.
- **Why:** The velocity remains available for diagnostics, regularization and other uses.

### T04e — test_sampling_gradient_with_respect_to_field_matches_finite_differences

This test aims to verify that periodic_sample differentiates its sampled field correctly.

Method: `GradientAndOwnershipTests.test_sampling_gradient_with_respect_to_field_matches_finite_differences`.

- **Given:** A float64 3 by 4 field requiring gradients and fixed fractional queries away from interpolation knots.
- **When:** Run centered-difference gradcheck with step 1e-6 for each interpolation mode.
- **Expect:** Field derivatives agree within 1e-5 relative and 1e-7 absolute tolerance.
- **Why:** Training must differentiate the field values through periodic padding and interpolation.

### T04f — test_sampling_gradient_with_respect_to_coordinates_matches_finite_differences

This test aims to verify that periodic_sample differentiates its query coordinates correctly.

Method: `GradientAndOwnershipTests.test_sampling_gradient_with_respect_to_coordinates_matches_finite_differences`.

- **Given:** A float64 3 by 4 field and fractional grid coordinates requiring gradients.
- **When:** Run centered-difference gradcheck with step 1e-6 for each interpolation mode.
- **Expect:** Coordinate derivatives agree within 1e-5 relative and 1e-7 absolute tolerance away from knots.
- **Why:** A learned warp needs gradients with respect to sampling locations, including wrapped queries.

### T04g — test_outer_composition_gradient_matches_finite_differences

This test aims to verify that compose_displacements differentiates the outer displacement.

Method: `GradientAndOwnershipTests.test_outer_composition_gradient_matches_finite_differences`.

- **Given:** A float64 outer map requiring gradients and a fixed inner fractional translation.
- **When:** Run centered-difference gradcheck with step 1e-6 on the outer argument.
- **Expect:** Derivatives agree within 1e-5 relative and 1e-7 absolute tolerance.
- **Why:** Learning a sequence of maps requires gradients to earlier sampled displacement values.

### T04h — test_inner_composition_gradient_matches_finite_differences

This test aims to verify that compose_displacements differentiates the inner displacement.

Method: `GradientAndOwnershipTests.test_inner_composition_gradient_matches_finite_differences`.

- **Given:** A fixed float64 outer map and an inner fractional translation requiring gradients.
- **When:** Run centered-difference gradcheck with step 1e-6 on the inner argument.
- **Expect:** Derivatives agree within 1e-5 relative and 1e-7 absolute tolerance.
- **Why:** Inner-map gradients include both direct displacement addition and changed outer sampling locations.

### T04i — test_velocity_gradient_matches_finite_differences_through_squaring

This test aims to verify that exp_velocity differentiates its repeated map compositions.

Method: `GradientAndOwnershipTests.test_velocity_gradient_matches_finite_differences_through_squaring`.

- **Given:** A nonconstant positive float64 velocity on a 3 by 4 grid requiring gradients.
- **When:** Run centered-difference gradcheck with step 1e-6 through two squaring steps.
- **Expect:** Velocity derivatives agree within 1e-5 relative and 1e-7 absolute tolerance.
- **Why:** Scaling-and-squaring must retain the computation graph across every composition.

### T04j — test_transport_helpers_do_not_consume_random_values

This test aims to verify that the transport helpers leave the CPU RNG stream unchanged.

Method: `GradientAndOwnershipTests.test_transport_helpers_do_not_consume_random_values`.

- **Given:** Deterministic fields, maps and the current CPU RNG state.
- **When:** Build a grid, sample a field, compose maps and exponentiate a velocity.
- **Expect:** The RNG state remains exactly unchanged.
- **Why:** These numerical helpers must not introduce stochastic behavior into model evaluation.

### T04k — test_identity_grid_batch_items_have_independent_storage

This test aims to verify that identity_grid returns independently writable batch grids.

Method: `GradientAndOwnershipTests.test_identity_grid_batch_items_have_independent_storage`.

- **Given:** An identity grid created for two batches.
- **When:** Overwrite every coordinate in the first batch.
- **Expect:** The second batch retains its original coordinates exactly.
- **Why:** An expanded shared view would let one sample's map edit corrupt another sample's map.

### T04l — test_zero_step_exponential_owns_its_returned_storage

This test aims to verify that exp_velocity with steps=0 returns an owned displacement array.

Method: `GradientAndOwnershipTests.test_zero_step_exponential_owns_its_returned_storage`.

- **Given:** A nonconstant velocity and an exact copy of its values.
- **When:** Exponentiate with zero squaring steps and clear the returned tensor.
- **Expect:** The original velocity remains exactly unchanged.
- **Why:** The no-squaring case must not expose caller storage through an alias.

## test_transport_predictor.py

### V01a — test_periodic_coordinate_channels_match_rectangular_trigonometric_landmarks

This test aims to verify that periodic_coordinates orders its four periodic features correctly.

Method: `CoordinateAndSmoothingTests.test_periodic_coordinate_channels_match_rectangular_trigonometric_landmarks`.

- **Given:** A two-batch field on a 6 by 4 grid.
- **When:** Construct its periodic coordinate channels.
- **Expect:** Channels contain sin(x phase), cos(x phase), sin(y phase), cos(y phase) with exact quarter-turn and sixth-turn landmarks.
- **Why:** Rectangular grids expose swapped axes, swapped channels and a duplicated periodic endpoint.

### V01b — test_coordinate_features_preserve_reference_precision_and_device

This test aims to verify that periodic_coordinates inherits its reference field's dtype and device.

Method: `CoordinateAndSmoothingTests.test_coordinate_features_preserve_reference_precision_and_device`.

- **Given:** CPU fields in float32 and float64.
- **When:** Construct their coordinate features.
- **Expect:** Each result has the corresponding dtype and device.
- **Why:** Coordinate generation must not silently lower precision or move model inputs.

### V01c — test_anisotropic_gaussian_impulse_wraps_across_both_seams

This test aims to verify that smooth_periodic applies the normalized Gaussian with the declared axis widths.

Method: `CoordinateAndSmoothingTests.test_anisotropic_gaussian_impulse_wraps_across_both_seams`.

- **Given:** An impulse at row zero, column zero on an 8 by 10 grid and sigma=(0.5,1.0).
- **When:** Smooth the impulse.
- **Expect:** Wrapped offsets receive the product of normalized exp(-r*r/(2*sigma*sigma)) weights with radii two and three.
- **Why:** An independent impulse response exposes wrong normalization, reversed axis widths and missing periodic padding.

### V01d — test_gaussian_smoothing_preserves_each_channel_constant

This test aims to verify that smooth_periodic preserves the DC value in every batch and channel.

Method: `CoordinateAndSmoothingTests.test_gaussian_smoothing_preserves_each_channel_constant`.

- **Given:** Six different constant fields across two batches and three channels.
- **When:** Smooth with sigma=1 in float32 and float64.
- **Expect:** Each constant survives within the dtype's floating-point roundoff.
- **Why:** A normalized smoothing kernel must neither change the mean of constants nor mix channels.

### V01e — test_sinusoidal_amplitude_matches_the_gaussian_frequency_response

This test aims to verify that smooth_periodic attenuates a Fourier mode by the declared discrete kernel response.

Method: `CoordinateAndSmoothingTests.test_sinusoidal_amplitude_matches_the_gaussian_frequency_response`.

- **Given:** A cosine with row mode two and column mode three on a 12 by 14 grid, with sigma=(0.75,1.25).
- **When:** Smooth the field.
- **Expect:** Its amplitude is multiplied by the product of independently summed one-dimensional cosine responses.
- **Why:** The complete spatial operation must agree with the analytical frequency response of its finite kernels.

### V01f — test_default_smoothing_width_scales_with_each_grid_axis

This test aims to verify that smooth_periodic resolves its default sigma from both spatial dimensions.

Method: `CoordinateAndSmoothingTests.test_default_smoothing_width_scales_with_each_grid_axis`.

- **Given:** A nonconstant field on an 8 by 12 grid.
- **When:** Compare omitted sigma with the explicit pair (8/64,12/64).
- **Expect:** Both smoothed tensors are exactly equal.
- **Why:** The default physical smoothing width must remain consistent when rectangular grids are used.

### V01g — test_zero_vertical_width_skips_vertical_smoothing

This test aims to verify that smooth_periodic treats a zero axis width as an identity on that axis.

Method: `CoordinateAndSmoothingTests.test_zero_vertical_width_skips_vertical_smoothing`.

- **Given:** An 8 by 10 field equal to one along row two and zero elsewhere.
- **When:** Smooth with sigma=(0,1).
- **Expect:** The field remains unchanged within float64 roundoff.
- **Why:** A disabled vertical filter must not spread a row into its neighbors.

### V01h — test_periodic_coordinate_batches_have_independent_storage

This test aims to verify that periodic_coordinates returns independently writable features for each batch item.

Method: `CoordinateAndSmoothingTests.test_periodic_coordinate_batches_have_independent_storage`.

- **Given:** Coordinate features constructed for two input samples.
- **When:** Overwrite every feature value in the first sample.
- **Expect:** The second sample retains its original features exactly.
- **Why:** A shared expanded view would allow one sample's feature edit to corrupt another sample.

### V02a — test_sinusoidal_stream_has_the_correct_discrete_curl_amplitudes

This test aims to verify that stream_velocity uses the correct curl signs and period-two finite-difference scales.

Method: `CurlTests.test_sinusoidal_stream_has_the_correct_discrete_curl_amplitudes`.

- **Given:** sin(2*pi*(row/10+2*column/14)) as one stream on a 10 by 14 grid.
- **When:** Compute its velocity.
- **Expect:** v_x=5*sin(2*pi/10)*cos(phase) and v_y=-7*sin(4*pi/14)*cos(phase).
- **Why:** Reversing x/y, changing the curl sign or using an endpoint-inclusive spacing changes these amplitudes.

### V02b — test_discrete_divergence_of_the_stream_curl_is_zero

This test aims to verify that stream_velocity produces zero divergence under the same centered periodic derivatives.

Method: `CurlTests.test_discrete_divergence_of_the_stream_curl_is_zero`.

- **Given:** Nonconstant streams across two batches and three stream channels on a 9 by 10 grid.
- **When:** Differentiate the resulting x velocity in x and y velocity in y, then add.
- **Expect:** Every discrete divergence value is zero within 3e-14 absolute tolerance.
- **Why:** The centered derivative operators commute, which is the discrete incompressibility guarantee of this construction.

### V02c — test_stream_channels_produce_independent_velocities

This test aims to verify that stream_velocity keeps each stream channel independent.

Method: `CurlTests.test_stream_channels_produce_independent_velocities`.

- **Given:** Three streams containing f, 2*f and zero in each of two batches.
- **When:** Compute all velocities together.
- **Expect:** Shape (2,3,2,8,10), the second velocity is twice the first, and the third is zero.
- **Why:** Multiple predicted stream functions represent distinct maps rather than channels to be summed.

### V02d — test_constant_stream_offsets_have_zero_velocity

This test aims to verify that stream_velocity removes spatially constant stream offsets.

Method: `CurlTests.test_constant_stream_offsets_have_zero_velocity`.

- **Given:** Distinct constant stream values in each batch and channel.
- **When:** Compute the curl.
- **Expect:** Every velocity component is exactly zero.
- **Why:** Stream-function offsets have no physical effect and a projection bias cannot create transport by itself.

### V02e — test_periodic_stream_velocities_have_zero_spatial_mean

This test aims to verify that stream_velocity cannot produce a uniform drift component.

Method: `CurlTests.test_periodic_stream_velocities_have_zero_spatial_mean`.

- **Given:** Nonconstant periodic streams across two batches and three channels on a 9 by 10 grid.
- **When:** Compute each velocity component's mean over both spatial axes.
- **Expect:** Every mean equals zero within 3e-15 absolute tolerance.
- **Why:** Periodic centered derivatives telescope to zero, which limits the motions a pure stream-function predictor can represent.

### V02f — test_even_axis_nyquist_streams_have_zero_centered_derivative

This test aims to verify that stream_velocity annihilates the Nyquist checkerboard of either even spatial axis.

Method: `CurlTests.test_even_axis_nyquist_streams_have_zero_centered_derivative`.

- **Given:** One stream alternates -1,+1 across columns and another across rows on an 8 by 10 grid.
- **When:** Compute their velocities.
- **Expect:** Every velocity value is exactly zero.
- **Why:** Opposite centered neighbors coincide for Nyquist modes; this finite-difference nullspace differs from a general continuous derivative.

### V03a — test_helpers_reject_nonfinite_reference_fields

This test aims to verify that the stream helpers reject nonfinite field values explicitly.

Method: `HelperContractTests.test_helpers_reject_nonfinite_reference_fields`.

- **Given:** A field containing NaN or either infinity at one location.
- **When:** Call periodic_coordinates, smooth_periodic or stream_velocity.
- **Expect:** ValueError identifies nonfinite values.
- **Why:** Invalid data must not enter feature construction, smoothing or differentiation silently.

### V03b — test_smoothing_widths_require_real_numbers

This test aims to verify that smooth_periodic rejects nonnumeric smoothing widths.

Method: `HelperContractTests.test_smoothing_widths_require_real_numbers`.

- **Given:** Sigma supplied as True, a string, a mapping or a pair containing a complex number.
- **When:** Smooth a valid field.
- **Expect:** TypeError identifies sigma.
- **Why:** Kernel widths must not depend on implicit conversion or ambiguous containers.

### V03c — test_smoothing_widths_must_be_nonnegative_and_finite

This test aims to verify that smooth_periodic rejects widths outside the finite nonnegative range.

Method: `HelperContractTests.test_smoothing_widths_must_be_nonnegative_and_finite`.

- **Given:** Scalar or axis-specific sigma values containing a negative number, NaN or infinity.
- **When:** Smooth a valid field.
- **Expect:** ValueError identifies sigma.
- **Why:** Invalid widths cannot define the finite normalized Gaussian kernel.

### V03d — test_axis_specific_smoothing_requires_exactly_two_widths

This test aims to verify that smooth_periodic rejects incomplete or extra axis widths.

Method: `HelperContractTests.test_axis_specific_smoothing_requires_exactly_two_widths`.

- **Given:** Sigma declared as (), (1,) or (1,1,1).
- **When:** Smooth a two-dimensional field.
- **Expect:** ValueError identifies sigma.
- **Why:** Each spatial axis needs exactly one declared width.

### V03e — test_smoothing_rejects_a_radius_larger_than_its_axis

This test aims to verify that smooth_periodic rejects a kernel exceeding its supported circular-padding radius.

Method: `HelperContractTests.test_smoothing_rejects_a_radius_larger_than_its_axis`.

- **Given:** A 4 by 6 field with sigma=(2,0) or sigma=(0,3).
- **When:** Construct the smoothing stencil.
- **Expect:** ValueError identifies the excessive radius or sigma before padding executes.
- **Why:** The requested radii six and nine exceed their respective axis lengths.

### V03f — test_zero_smoothing_returns_an_owned_copy

This test aims to verify that smooth_periodic with zero widths returns independent storage.

Method: `HelperContractTests.test_zero_smoothing_returns_an_owned_copy`.

- **Given:** A nonconstant field and sigma=0.
- **When:** Smooth, verify equal values, then clear the returned tensor.
- **Expect:** Smoothing initially equals the field exactly and clearing the result leaves the input unchanged.
- **Why:** Disabling smoothing must not expose caller-owned data through a mutable alias.

### V03g — test_smoothing_gradient_matches_finite_differences

This test aims to verify that smooth_periodic differentiates its input through periodic filtering.

Method: `HelperContractTests.test_smoothing_gradient_matches_finite_differences`.

- **Given:** A float64 4 by 5 field requiring gradients and sigma=(0.5,0.5).
- **When:** Run centered-difference gradcheck with step 1e-6.
- **Expect:** Derivatives agree within 1e-5 relative and 1e-7 absolute tolerance.
- **Why:** The smoothing stage must preserve the learning path from velocity to predicted streams.

### V03h — test_stream_curl_gradient_matches_finite_differences

This test aims to verify that stream_velocity differentiates each stream field correctly.

Method: `HelperContractTests.test_stream_curl_gradient_matches_finite_differences`.

- **Given:** Two float64 stream channels on a 4 by 5 grid requiring gradients.
- **When:** Run centered-difference gradcheck with step 1e-6.
- **Expect:** Derivatives agree within 1e-5 relative and 1e-7 absolute tolerance.
- **Why:** Predicting differentiable velocities requires retaining gradients through both centered derivatives.

### V03i — test_helpers_leave_their_input_fields_unchanged

This test aims to verify that the stream helpers do not overwrite caller-owned fields.

Method: `HelperContractTests.test_helpers_leave_their_input_fields_unchanged`.

- **Given:** A field and an exact copy of its values.
- **When:** Construct coordinates, smooth the field and compute its curl.
- **Expect:** The original field still equals the copy exactly.
- **Why:** The same tensors may be reused in model branches and regularization calculations.

### V03j — test_stream_velocity_rejects_overflow_from_finite_stream_values

This test aims to verify that stream_velocity rejects nonfinite derivative arithmetic even for finite inputs.

Method: `HelperContractTests.test_stream_velocity_rejects_overflow_from_finite_stream_values`.

- **Given:** A four-column stream with the dtype maximum in column zero and its negative in column two.
- **When:** Compute the centered derivative at column one in float32 and float64.
- **Expect:** ValueError identifies a nonfinite velocity rather than returning the overflowing difference.
- **Why:** Subtracting two finite stream values can exceed the output dtype's range.

### V04a — test_initial_prediction_is_zero_for_every_stream

This test aims to verify that StreamFunctionPredictor initially produces identity-generating velocities.

Method: `PredictorComputationTests.test_initial_prediction_is_zero_for_every_stream`.

- **Given:** A fresh predictor requesting three streams and a two-batch 8 by 10 input.
- **When:** Predict velocities.
- **Expect:** A float32 tensor of shape (2,3,2,8,10) containing only zeros.
- **Why:** A zero-initialized predictor should begin without moving any input field.

### V04b — test_last_projection_weights_and_bias_are_zero_at_initialization

This test aims to verify that StreamFunctionPredictor explicitly zeros both final projection tensors.

Method: `PredictorComputationTests.test_last_projection_weights_and_bias_are_zero_at_initialization`.

- **Given:** A freshly initialized predictor.
- **When:** Inspect its final native projection layer.
- **Expect:** Both weight and bias contain only zeros.
- **Why:** Zero velocities alone would not detect a nonzero constant stream bias, which the curl removes.

### V04c — test_final_projection_weight_can_learn_from_the_initial_zero_velocity

This test aims to verify that StreamFunctionPredictor can start learning despite its zero initial output.

Method: `PredictorComputationTests.test_final_projection_weight_can_learn_from_the_initial_zero_velocity`.

- **Given:** A fresh predictor and a nonconstant linear probe of its velocity output.
- **When:** Backpropagate that probe.
- **Expect:** The final projection weight receives a finite nonzero gradient.
- **Why:** A squared norm of zero output has zero derivative and would be an invalid learnability test.

### V04d — test_zero_output_weight_initially_blocks_input_and_earlier_gradients

This test aims to verify that StreamFunctionPredictor has the expected upstream gradient behavior at zero initialization.

Method: `PredictorComputationTests.test_zero_output_weight_initially_blocks_input_and_earlier_gradients`.

- **Given:** A fresh predictor, an input requiring gradients and a nonconstant linear output probe.
- **When:** Backpropagate the probe before changing the zero output weight.
- **Expect:** Input and first spectral-layer gradients are exactly zero.
- **Why:** The final zero matrix blocks those paths initially; this must not be mistaken for a permanently detached graph.

### V04e — test_nonzero_output_weight_enables_upstream_and_scale_gradients

This test aims to verify that StreamFunctionPredictor retains trainable input, spectral and scale paths after activation.

Method: `PredictorComputationTests.test_nonzero_output_weight_enables_upstream_and_scale_gradients`.

- **Given:** A predictor whose final projection weights are changed to deterministic nonzero values.
- **When:** Backpropagate a nonconstant linear output probe.
- **Expect:** Input, first spectral-weight and scale gradients are finite and nonzero.
- **Why:** The model must remain trainable beyond its initial output projection, while constant stream biases remain a curl nullspace.

### V04f — test_native_lifting_receives_only_fields_and_four_periodic_features

This test aims to verify that StreamFunctionPredictor supplies exactly four periodic coordinate channels to native neuralop.

Method: `PredictorComputationTests.test_native_lifting_receives_only_fields_and_four_periodic_features`.

- **Given:** A two-input-channel predictor and an 8 by 10 field.
- **When:** Capture the tensor entering the native lifting layer during prediction.
- **Expect:** It contains the two original channels followed by four periodic features, with no additional positional embedding.
- **Why:** An extra raw coordinate grid would change the requested periodic architecture.

### V04g — test_predictor_scales_and_smooths_prescribed_streams_before_their_curl

This test aims to verify that StreamFunctionPredictor combines its scale, Gaussian and curl with the declared signs.

Method: `PredictorComputationTests.test_predictor_scales_and_smooths_prescribed_streams_before_their_curl`.

- **Given:** A predictor whose operator returns one known sine stream, with scale=-2 and sigma=(0.5,1).
- **When:** Predict velocity on an 8 by 10 grid.
- **Expect:** The analytical discrete curl is multiplied by -2 and the independently computed Gaussian frequency gain.
- **Why:** Individually correct helpers must also be connected with the correct scaling and axis conventions.

### V04h — test_predictor_uses_native_fourier_layers_in_every_block

This test aims to verify that StreamFunctionPredictor uses neuralop's native Fourier convolution throughout its operator.

Method: `PredictorComputationTests.test_predictor_uses_native_fourier_layers_in_every_block`.

- **Given:** A predictor requested with two Fourier blocks.
- **When:** Inspect the two spectral layers inside its native operator.
- **Expect:** Both have exactly the SpectralConv type supplied by neuralop.
- **Why:** The velocity predictor must reuse the selected backend rather than silently substitute a custom spectral layer.

### V04i — test_zero_initial_scale_blocks_learning_through_the_zero_projection

This test aims to verify that StreamFunctionPredictor documents the blocked learning path when both scale and projection start at zero.

Method: `PredictorComputationTests.test_zero_initial_scale_blocks_learning_through_the_zero_projection`.

- **Given:** A fresh predictor with scale=0 and its default zero final projection.
- **When:** Backpropagate a nonconstant linear probe of its velocity output.
- **Expect:** Every model parameter receives an exactly zero gradient.
- **Why:** Zero scale blocks projection updates while zero streams block scale updates, so this initialization cannot learn from velocity loss alone.

### V04j — test_prediction_does_not_consume_random_values

This test aims to verify that StreamFunctionPredictor evaluation leaves the CPU RNG stream unchanged.

Method: `PredictorComputationTests.test_prediction_does_not_consume_random_values`.

- **Given:** An already constructed predictor with nonzero output weights and the current RNG state.
- **When:** Predict velocities from deterministic fields.
- **Expect:** The RNG state is exactly unchanged.
- **Why:** Forward evaluation and its numerical helpers have no stochastic policy.

### V05a — test_serialized_checkpoint_restores_nonzero_predictions

This test aims to verify that StreamFunctionPredictor preserves learned predictions through serialization.

Method: `PredictorStateAndValidationTests.test_serialized_checkpoint_restores_nonzero_predictions`.

- **Given:** A predictor with activated output weights saved to an in-memory checkpoint.
- **When:** Deserialize with weights_only=True and load into a matching fresh predictor.
- **Expect:** Predictions on the same input are exactly equal.
- **Why:** The nested native model, learned scale and plain configuration must replay without executable checkpoint metadata.

### V05b — test_checkpoint_rejects_a_different_smoothing_configuration

This test aims to verify that StreamFunctionPredictor rejects checkpoints with a different smoothing policy.

Method: `PredictorStateAndValidationTests.test_checkpoint_rejects_a_different_smoothing_configuration`.

- **Given:** Equal-shaped predictors constructed with sigma=0.5 and sigma=1.
- **When:** Load the first state into the second.
- **Expect:** An error identifies incompatible configuration or sigma.
- **Why:** Equal parameter shapes do not establish equal velocity construction.

### V05c — test_checkpoint_restores_learned_scale_independently_of_its_initial_value

This test aims to verify that StreamFunctionPredictor treats scale as learned state rather than fixed configuration.

Method: `PredictorStateAndValidationTests.test_checkpoint_restores_learned_scale_independently_of_its_initial_value`.

- **Given:** A saved predictor whose scale was changed to 3.5 and a fresh predictor initialized with scale=-7.
- **When:** Load the saved state.
- **Expect:** The restored learned scale equals 3.5 exactly without a configuration error.
- **Why:** Training updates the scalar parameter, so its initialization must not prohibit checkpoint reuse.

### V05d — test_predictor_copies_the_caller_sigma_list

This test aims to verify that StreamFunctionPredictor owns its smoothing declaration.

Method: `PredictorStateAndValidationTests.test_predictor_copies_the_caller_sigma_list`.

- **Given:** A caller-owned sigma=[0.5,0.75] used to construct an activated predictor.
- **When:** Replace the list's contents after recording a prediction.
- **Expect:** Sigma remains the immutable pair (0.5,0.75) and the prediction remains exactly unchanged.
- **Why:** Later experiment-configuration edits must not silently change an existing predictor.

### V05e — test_predictor_rejects_an_undeclared_input_channel_count

This test aims to verify that StreamFunctionPredictor rejects inputs with the wrong number of channels.

Method: `PredictorStateAndValidationTests.test_predictor_rejects_an_undeclared_input_channel_count`.

- **Given:** A two-channel predictor and a three-channel field.
- **When:** Predict velocities.
- **Expect:** ValueError identifies the channel mismatch.
- **Why:** Coordinate augmentation must not conceal a mismatch in the supplied scientific fields.

### V05f — test_predictor_rejects_float64_model_inputs

This test aims to verify that StreamFunctionPredictor enforces its native backbone's float32 input contract.

Method: `PredictorStateAndValidationTests.test_predictor_rejects_float64_model_inputs`.

- **Given:** A valid float64 field supplied to the model.
- **When:** Predict velocities.
- **Expect:** TypeError identifies float32.
- **Why:** Float64 numerical helper support does not imply float64 support in the pinned neuralop backbone.

### V05g — test_predictor_rejects_odd_heights

This test aims to verify that StreamFunctionPredictor retains the native backbone's even-height restriction.

Method: `PredictorStateAndValidationTests.test_predictor_rejects_odd_heights`.

- **Given:** An otherwise valid field with height seven and width ten.
- **When:** Predict velocities.
- **Expect:** ValueError identifies the even-height requirement.
- **Why:** The pinned backend's odd-height inverse-spectrum shift is outside the verified model contract.

### V05h — test_predictor_rejects_nonfinite_input_fields

This test aims to verify that StreamFunctionPredictor rejects nonfinite input data before prediction.

Method: `PredictorStateAndValidationTests.test_predictor_rejects_nonfinite_input_fields`.

- **Given:** A field with NaN or infinity at one point.
- **When:** Predict velocities.
- **Expect:** ValueError identifies nonfinite values.
- **Why:** Invalid scientific fields must not propagate into learned maps silently.

### V05i — test_predictor_rejects_nonfinite_learned_scale

This test aims to verify that StreamFunctionPredictor detects a nonfinite learned scale during evaluation.

Method: `PredictorStateAndValidationTests.test_predictor_rejects_nonfinite_learned_scale`.

- **Given:** A predictor whose scalar parameter is overwritten with infinity.
- **When:** Predict velocities from a finite field.
- **Expect:** ValueError identifies nonfinite state or output.
- **Why:** Finite initialization does not guarantee that later training updates remain finite.

### V05j — test_predictor_rejects_module_conversion_to_float64

This test aims to verify that StreamFunctionPredictor rejects unsupported parameter precision explicitly.

Method: `PredictorStateAndValidationTests.test_predictor_rejects_module_conversion_to_float64`.

- **Given:** A predictor converted with double() and a valid float32 input.
- **When:** Predict velocities.
- **Expect:** TypeError identifies the float32 model-state requirement.
- **Why:** A low-level convolution dtype error would obscure the model's supported precision contract.

### V05k — test_initial_scale_requires_a_real_number

This test aims to verify that StreamFunctionPredictor rejects ambiguous initial scale types.

Method: `PredictorStateAndValidationTests.test_initial_scale_requires_a_real_number`.

- **Given:** Scale supplied as True, a string, a complex number or None.
- **When:** Construct the predictor.
- **Expect:** TypeError identifies scale.
- **Why:** The learned scalar's initialization must not depend on implicit coercion.

### V05l — test_initial_scale_must_be_finite_and_representable

This test aims to verify that StreamFunctionPredictor rejects nonfinite float32 scale initialization.

Method: `PredictorStateAndValidationTests.test_initial_scale_must_be_finite_and_representable`.

- **Given:** Scale supplied as NaN, infinity or the finite real value 1e100.
- **When:** Construct the predictor's float32 scalar parameter.
- **Expect:** ValueError identifies scale or nonfinite values.
- **Why:** A finite Python number may still overflow when stored in the model's precision.

### V05m — test_default_constructor_uses_the_declared_predictor_profile

This test aims to verify that StreamFunctionPredictor constructs its documented default profile.

Method: `PredictorStateAndValidationTests.test_default_constructor_uses_the_declared_predictor_profile`.

- **Given:** Only in_channels=2 supplied to the constructor.
- **When:** Inspect the native operator and predictor settings.
- **Expect:** Width eight, three Fourier blocks, modes (8,8), two streams, sigma=None and learned scale initialized to 20.
- **Why:** A minimal constructor call must select the declared reproducible architecture and numerical defaults.

### V05n — test_input_and_stream_counts_require_python_integers

This test aims to verify that StreamFunctionPredictor rejects noninteger input and stream counts before augmentation.

Method: `PredictorStateAndValidationTests.test_input_and_stream_counts_require_python_integers`.

- **Given:** in_channels or n_streams supplied as True, 2.0, "2" or None.
- **When:** Construct the predictor.
- **Expect:** TypeError identifies the offending count.
- **Why:** Adding four coordinate channels must not turn a boolean input count into an apparently valid architecture.

### V05o — test_stream_count_must_be_positive

This test aims to verify that StreamFunctionPredictor requires at least one stream function.

Method: `PredictorStateAndValidationTests.test_stream_count_must_be_positive`.

- **Given:** n_streams=0 or n_streams=-1.
- **When:** Construct the predictor.
- **Expect:** ValueError identifies n_streams.
- **Why:** An empty or negative collection cannot define the requested velocity maps.

## test_unet.py

### U01a — test_local_unet_preserves_even_and_odd_spatial_shapes

This test aims to verify that UNet2d returns the input channel count and spatial shape for both even and odd grids.

Method: `PeriodicUNetTests.test_local_unet_preserves_even_and_odd_spatial_shapes`.

- **Given:** Three-channel fields on 8 by 10 and 9 by 11 grids and a two-level U-Net.
- **When:** Evaluate the local network.
- **Expect:** Each finite output has exactly its corresponding input shape.
- **Why:** Pooling and decoder skip connections must not lose the final row or column on odd grids.

### U01b — test_first_convolution_wraps_an_impulse_across_both_periodic_seams

This test aims to verify that UNet2d applies circular boundary conditions in its spatial convolutions.

Method: `PeriodicUNetTests.test_first_convolution_wraps_an_impulse_across_both_periodic_seams`.

- **Given:** A unit impulse at the upper-left corner of a 5 by 7 field and an all-ones first 3 by 3 kernel.
- **When:** Capture the first convolution's output before activation.
- **Expect:** Exactly the nine periodic neighbors at rows (4,0,1) and columns (6,0,1) equal one.
- **Why:** Zero or reflected padding would change information transfer across the periodic boundary.

### U01c — test_odd_grid_pooling_averages_wrapped_two_by_two_cells

This test aims to verify that UNet2d pads odd grid edges periodically before average pooling.

Method: `PeriodicUNetTests.test_odd_grid_pooling_averages_wrapped_two_by_two_cells`.

- **Given:** A 5 by 7 integer-valued field, one level and an identity encoder.
- **When:** Capture the bottleneck input after pooling.
- **Expect:** Each of the 3 by 4 coarse pixels equals the mean of its four source pixels with row and column indices wrapped modulo 5 and 7.
- **Why:** Dropping an odd edge or padding it with zeros would change the coarse field's boundary information.

### U01d — test_decoder_uses_nearest_upsampling_cropped_to_the_odd_skip_grid

This test aims to verify that UNet2d aligns an upsampled coarse field with its odd-shaped skip connection.

Method: `PeriodicUNetTests.test_decoder_uses_nearest_upsampling_cropped_to_the_odd_skip_grid`.

- **Given:** A 5 by 7 field, an identity encoder and two prescribed 3 by 4 bottleneck channels.
- **When:** Capture the first decoder input.
- **Expect:** The coarse channels are repeated twice per axis, cropped to 5 by 7, and followed by the unchanged encoder skip channel.
- **Why:** Interpolation, crop position and concatenation order define which spatial features the decoder receives.

### U01e — test_local_unet_preserves_input_autograd

This test aims to verify that UNet2d remains differentiable through pooling, skip concatenation and upsampling.

Method: `PeriodicUNetTests.test_local_unet_preserves_input_autograd`.

- **Given:** A requires_grad three-channel field on an odd 9 by 11 grid.
- **When:** Backpropagate a spatially varying output loss through a two-level U-Net.
- **Expect:** The input receives a finite nonzero gradient.
- **Why:** The added local branch must connect its scientific input to downstream optimization.

### U01f — test_local_unet_leaves_its_input_unchanged

This test aims to verify that UNet2d does not modify caller-owned field values.

Method: `PeriodicUNetTests.test_local_unet_leaves_its_input_unchanged`.

- **Given:** A saved copy of a nonconstant three-channel 9 by 11 input.
- **When:** Run the local network and then overwrite its returned output.
- **Expect:** The original input still equals its saved copy exactly.
- **Why:** Encoder operations and returned tensors must not alias mutable scientific input storage.

### U01g — test_local_unet_rejects_axes_smaller_than_its_declared_depth

This test aims to verify that UNet2d enforces its minimum input resolution.

Method: `PeriodicUNetTests.test_local_unet_rejects_axes_smaller_than_its_declared_depth`.

- **Given:** A two-level network and inputs with height three or width three.
- **When:** Evaluate the network.
- **Expect:** ValueError identifies the minimum size or level constraint.
- **Why:** Each declared pooling level requires an input axis of at least 2**levels samples.

### U01h — test_local_unet_rejects_nonfinite_input_values

This test aims to verify that UNet2d refuses nonfinite scientific inputs.

Method: `PeriodicUNetTests.test_local_unet_rejects_nonfinite_input_values`.

- **Given:** A field containing one NaN, positive infinity or negative infinity.
- **When:** Evaluate the local network.
- **Expect:** ValueError identifies the required finite values.
- **Why:** Convolutions must not silently spread invalid observations through the multiscale branch.

### U01i — test_local_unet_requires_float32_inputs

This test aims to verify that UNet2d rejects input precision outside its float32 contract.

Method: `PeriodicUNetTests.test_local_unet_requires_float32_inputs`.

- **Given:** Otherwise valid fields converted to float64, float16 or integer dtype.
- **When:** Evaluate the network.
- **Expect:** TypeError identifies the dtype requirement.
- **Why:** The reusable branch must not imply unverified mixed-precision or float64 support.

### U01j — test_local_unet_counts_require_python_integers

This test aims to verify that UNet2d rejects noninteger channel and level counts.

Method: `PeriodicUNetTests.test_local_unet_counts_require_python_integers`.

- **Given:** channels, hidden_channels or levels replaced by True, 2.0 or a string.
- **When:** Construct the network.
- **Expect:** TypeError identifies the offending count.
- **Why:** Architecture dimensions must not depend on implicit numeric conversion.

### U01k — test_local_unet_counts_must_be_positive

This test aims to verify that UNet2d rejects empty channel axes and zero pooling depth.

Method: `PeriodicUNetTests.test_local_unet_counts_must_be_positive`.

- **Given:** channels, hidden_channels or levels replaced by zero or minus one.
- **When:** Construct the network.
- **Expect:** ValueError identifies the offending count.
- **Why:** The public local architecture requires positive widths and at least one encoder-decoder level.

### U01l — test_local_unet_initializes_float32_under_a_float64_default

This test aims to verify that UNet2d explicitly constructs its declared float32 parameters.

Method: `PeriodicUNetTests.test_local_unet_initializes_float32_under_a_float64_default`.

- **Given:** PyTorch's ambient default dtype temporarily changed to float64.
- **When:** Construct a U-Net, restore the default and evaluate a float32 field.
- **Expect:** Every parameter and the prediction have float32 dtype.
- **Why:** A global dtype preference must not silently create an unsupported local branch precision.

### U01m — test_local_unet_stages_use_the_declared_doubling_widths_and_two_convolutions

This test aims to verify that UNet2d constructs its declared encoder, bottleneck and decoder stages.

Method: `PeriodicUNetTests.test_local_unet_stages_use_the_declared_doubling_widths_and_two_convolutions`.

- **Given:** Three scientific channels, hidden_channels=2 and levels=2.
- **When:** Inspect the local stage architecture.
- **Expect:** Two circular 3 by 3 Conv2d-plus-GELU pairs per stage, encoder widths 2 and 4, bottleneck width 8, decoder widths 4 and 2, and a final 2-to-3 channel 1 by 1 projection.
- **Why:** Width scheduling and concatenated skip dimensions determine the advertised local capacity and reusable tensor interface.

### U01n — test_local_unet_final_projection_has_no_output_activation

This test aims to verify that UNet2d returns the signed result of its final linear projection.

Method: `PeriodicUNetTests.test_local_unet_final_projection_has_no_output_activation`.

- **Given:** Final projection weights set to zero and every final bias set to minus two.
- **When:** Evaluate the local network on a nonconstant input.
- **Expect:** Every output value is exactly minus two.
- **Why:** Adding a final GELU or positivity constraint would change the local correction's mathematical range.

### U01o — test_standalone_local_unet_replays_a_weights_only_checkpoint

This test aims to verify that the reusable UNet2d restores its own plain state dictionary.

Method: `PeriodicUNetTests.test_standalone_local_unet_replays_a_weights_only_checkpoint`.

- **Given:** A standalone two-level U-Net with nonzero initialized weights and a 9 by 11 input.
- **When:** Save its state, deserialize with weights_only=True and load into an equivalent fresh U-Net.
- **Expect:** Predictions are exactly equal in the same CPU environment.
- **Why:** Reusing the local branch outside an operator must not require native model metadata or custom deserialization.

### U02a — test_u_update_applies_the_unet_to_the_spectral_residual

This test aims to verify that a U block computes GELU(Wv+Kv+U(v-Kv)).

Method: `UpdateEquationTests.test_u_update_applies_the_unet_to_the_spectral_residual`.

- **Given:** Prescribed maps K(v)=2v, W(v)=3v and U(r)=4r on exactly representable dyadic input values.
- **When:** Apply one enhanced block to a signed nonconstant field.
- **Expect:** The result equals GELU(v), since the preactivation is 3v+2v+4(v-2v)=v.
- **Why:** Applying U to v, changing the residual sign or retaining extra normalization changes this independent algebraic answer.

### U02b — test_u_update_evaluates_the_spectral_layer_once

This test aims to verify that a U block reuses one spectral evaluation in its main and residual branches.

Method: `UpdateEquationTests.test_u_update_evaluates_the_spectral_layer_once`.

- **Given:** A counting spectral map K(v)=2v and prescribed W and U maps.
- **When:** Evaluate one enhanced block.
- **Expect:** The spectral map has been called exactly once.
- **Why:** Recomputing Kv for v-Kv wastes work and can disagree for stateful spectral modules.

### U02c — test_iu_updates_follow_the_shared_residual_recurrence

This test aims to verify that IU repeatedly applies v_next=v+delta*GELU(Wv+Kv+U(v-Kv)).

Method: `UpdateEquationTests.test_iu_updates_follow_the_shared_residual_recurrence`.

- **Given:** Three shared updates, delta=0.2 and prescribed K=2I, W=3I, U=4I.
- **When:** Apply block indices zero, one and two successively.
- **Expect:** The result equals three independent scalar updates v_next=v+0.2*GELU(v), and the operator advertises three forward iterations.
- **Why:** IU uses a residual time-like update with shared weights, not three ordinary U blocks.

### U02d — test_iu_default_delta_is_the_inverse_iteration_count

This test aims to verify that IU defaults to delta=1/iterations.

Method: `UpdateEquationTests.test_iu_default_delta_is_the_inverse_iteration_count`.

- **Given:** Four IU iterations, omitted delta and prescribed K=2I, W=3I, U=4I.
- **When:** Apply the first shared update.
- **Expect:** The result equals v+0.25*GELU(v).
- **Why:** The default update size must track the declared iteration count rather than a fixed hidden constant.

### U02e — test_iu_parameter_count_does_not_grow_with_iteration_count

This test aims to verify that IU shares exactly one spectral, linear and local branch across iterations.

Method: `UpdateEquationTests.test_iu_parameter_count_does_not_grow_with_iteration_count`.

- **Given:** Equivalent one-layer sources enhanced with two and five IU iterations.
- **When:** Count trainable parameters and branch modules.
- **Expect:** Both models have equal parameter counts and exactly one K, W and U module.
- **Why:** Creating one parameter set per iteration would turn the shared iterative architecture into a deeper independent network.

### U02f — test_u_layers_own_independent_branch_parameters

This test aims to verify that ordinary U layers keep independent spectral, linear and local weights.

Method: `UpdateEquationTests.test_u_layers_own_independent_branch_parameters`.

- **Given:** A two-layer source enhanced with variant='u'.
- **When:** Compare parameter storage between the two layers of each branch.
- **Expect:** Both layers exist and no parameter storage is shared between them.
- **Why:** Ordinary U and shared IU are different architectures; accidental aliasing would tie weights in the ordinary variant.

### U02g — test_iu_shared_parameter_gradient_matches_the_analytical_chain_rule

This test aims to verify that IU accumulates one shared parameter's derivative through every recurrent update.

Method: `UpdateEquationTests.test_iu_shared_parameter_gradient_matches_the_analytical_chain_rule`.

- **Given:** K=0, W=0, U(v)=a*v with learned a=0.5, three updates of size 0.25 and constant input v0=0.375.
- **When:** Differentiate the mean final state with respect to a.
- **Expect:** The gradient matches d_next=d+0.25*GELU'(a*v)*(v+a*d), starting at d=0, within 2e-7 absolute tolerance.
- **Why:** A nonzero gradient alone cannot reveal omitted recurrent contributions or unintended parameter detachment between iterations.

### U03a — test_both_variants_run_on_all_four_model_families

This test aims to verify that U and IU preserve each supported model family's prediction interface.

Method: `ModelIntegrationTests.test_both_variants_run_on_all_four_model_families`.

- **Given:** FNO, SNO, LSNO and LFNO sources enhanced with each variant.
- **When:** Evaluate their finite two-channel 8 by 10 inputs.
- **Expect:** Every prediction is finite with shape (2,2,8,10), and every result has its source model's type.
- **Why:** A shared enhancement must integrate with both spectral bases and both transported and direct model assemblies.

### U03b — test_enhancement_does_not_modify_the_source_model

This test aims to verify that with_unet leaves the source model's saved state unchanged.

Method: `ModelIntegrationTests.test_enhancement_does_not_modify_the_source_model`.

- **Given:** A saved state copy for each supported source model family.
- **When:** Create its U enhancement.
- **Expect:** The source still has exactly its original parameters, buffers and checkpoint settings.
- **Why:** A caller must be able to retain the unmodified baseline for an architecture comparison.

### U03c — test_enhanced_parameters_do_not_alias_the_source_model

This test aims to verify that with_unet deep-copies the source model's retained parameters.

Method: `ModelIntegrationTests.test_enhanced_parameters_do_not_alias_the_source_model`.

- **Given:** One source and its enhanced copy for each supported family.
- **When:** Add one to a retained lifting weight in the enhanced model.
- **Expect:** The source lifting weight remains exactly unchanged and uses different storage.
- **Why:** Independent training of an enhanced model must not silently update its baseline.

### U03d — test_new_local_branches_preserve_the_source_evaluation_mode

This test aims to verify that with_unet preserves evaluation mode for newly added modules.

Method: `ModelIntegrationTests.test_new_local_branches_preserve_the_source_evaluation_mode`.

- **Given:** Each supported source model has been switched to eval mode.
- **When:** Add U branches.
- **Expect:** Every module in the copied model, including the new U-Nets, remains in evaluation mode.
- **Why:** Constructing fresh local branches must not leave part of an evaluation model unexpectedly in training mode.

### U03e — test_lagrangian_enhancement_preserves_nonzero_transport_exactly

This test aims to verify that U and IU enhance only the correction core of Lagrangian models.

Method: `ModelIntegrationTests.test_lagrangian_enhancement_preserves_nonzero_transport_exactly`.

- **Given:** LSNO and LFNO with activated nonzero transport predictors.
- **When:** Compare each source with its U or IU enhancement on the same input.
- **Expect:** Velocities are nonzero and velocities, displacement, grid and warped fields are exactly equal before and after enhancement.
- **Why:** Changing the local correction architecture must not modify learned map prediction or field transport.

### U03f — test_active_predictions_train_the_new_local_branch

This test aims to verify that each enhanced model can train its U-Net branch from a prediction loss.

Method: `ModelIntegrationTests.test_active_predictions_train_the_new_local_branch`.

- **Given:** Both variants of all four model families with nonzero final projections.
- **When:** Backpropagate a spatially varying prediction loss.
- **Expect:** The first convolution weight in the first U-Net receives a finite nonzero gradient.
- **Why:** A local branch that is registered but disconnected would change parameter counts without learning from data.

### U03g — test_active_predictions_still_train_the_spectral_branch

This test aims to verify that the U/IU equations preserve learning in their spectral branch.

Method: `ModelIntegrationTests.test_active_predictions_still_train_the_spectral_branch`.

- **Given:** FNO and SNO enhanced with each variant and nonzero final projections.
- **When:** Backpropagate a spatially varying prediction loss.
- **Expect:** The first spectral layer's weight receives a finite nonzero gradient.
- **Why:** Reusing Kv inside the local residual must not accidentally detach or cancel the trainable spectral path.

### U03h — test_saved_enhanced_models_replay_nonzero_predictions

This test aims to verify that U and IU checkpoints restore their complete learned prediction.

Method: `ModelIntegrationTests.test_saved_enhanced_models_replay_nonzero_predictions`.

- **Given:** Both variants of every family with active nonzero projections and state saved to an in-memory stream.
- **When:** Reload into the same enhanced architecture, using weights_only=True for Lagrangian states and trusted native metadata loading for standalone states.
- **Expect:** Restored predictions exactly equal the originals in the same CPU environment.
- **Why:** New local weights and update settings must survive alongside native spectral parameters and transport state.

### U03i — test_converter_adds_float32_branches_under_a_float64_default

This test aims to verify that with_unet preserves a float32 source when the ambient dtype is float64.

Method: `ModelIntegrationTests.test_converter_adds_float32_branches_under_a_float64_default`.

- **Given:** A float32 source constructed before changing PyTorch's default dtype to float64.
- **When:** Enhance the source while that alternate default is active, then restore it.
- **Expect:** Every new U-Net parameter and the resulting prediction retain float32 precision.
- **Why:** Conversion must follow the existing model's verified precision rather than an unrelated global default.

### U03j — test_lagrangian_enhancement_preserves_the_zero_correction_initialization

This test aims to verify that adding U or IU branches leaves an initialized Lagrangian model's residual prediction unchanged.

Method: `ModelIntegrationTests.test_lagrangian_enhancement_preserves_the_zero_correction_initialization`.

- **Given:** Newly initialized LSNO and LFNO sources with residual_channels=(1,0).
- **When:** Enhance each with U or IU and evaluate before training.
- **Expect:** Predictions remain the input channels in order (1,0) within 3e-6 interpolation roundoff.
- **Why:** New random local weights must not overwrite the zero correction projection or introduce an unintended initial correction.

### U04a — test_checkpoint_rejects_a_different_update_variant

This test aims to verify that enhanced checkpoints distinguish ordinary U from shared IU updates.

Method: `CheckpointContractTests.test_checkpoint_rejects_a_different_update_variant`.

- **Given:** A one-layer source enhanced once as U and once as one-iteration IU.
- **When:** Load the U state into the IU model.
- **Expect:** ValueError identifies the enhanced configuration mismatch.
- **Why:** Compatible branch shapes do not make GELU(g(v)) and v+delta*GELU(g(v)) the same update.

### U04b — test_checkpoint_rejects_a_different_iteration_count

This test aims to verify that IU checkpoints retain their iteration count.

Method: `CheckpointContractTests.test_checkpoint_rejects_a_different_iteration_count`.

- **Given:** Shared IU models with two and three iterations and the same explicit delta=0.2.
- **When:** Load the two-iteration state into the three-iteration model.
- **Expect:** ValueError identifies the configuration mismatch despite identical parameter shapes.
- **Why:** Sharing parameters does not make the number of repeated updates irrelevant to prediction.

### U04c — test_checkpoint_rejects_a_different_iu_step

This test aims to verify that IU checkpoints retain their explicit residual step size.

Method: `CheckpointContractTests.test_checkpoint_rejects_a_different_iu_step`.

- **Given:** Equivalent IU models using delta=0.2 and delta=0.4.
- **When:** Load the first model's state into the second.
- **Expect:** ValueError identifies the configuration mismatch.
- **Why:** Delta changes the repeated update even though it is not a learned parameter.

### U04d — test_checkpoint_rejects_a_different_local_width

This test aims to verify that enhanced checkpoints require the saved U-Net width.

Method: `CheckpointContractTests.test_checkpoint_rejects_a_different_local_width`.

- **Given:** Models using unet_channels=2 and unet_channels=3.
- **When:** Load the narrower model's state into the wider one.
- **Expect:** ValueError identifies the enhanced configuration mismatch.
- **Why:** Local branch capacity is part of the declared model architecture.

### U04e — test_checkpoint_rejects_a_different_local_depth

This test aims to verify that enhanced checkpoints require the saved number of U-Net levels.

Method: `CheckpointContractTests.test_checkpoint_rejects_a_different_local_depth`.

- **Given:** Models using one and two local encoder-decoder levels.
- **When:** Load the shallower model's state into the deeper one.
- **Expect:** ValueError identifies the enhanced configuration mismatch.
- **Why:** Changing multiscale depth changes the local computation and its skip structure.

### U04f — test_checkpoint_rejects_different_original_fourier_mode_counts

This test aims to verify that enhanced checkpoints retain the original full-spectrum Fourier mode declaration.

Method: `CheckpointContractTests.test_checkpoint_rejects_different_original_fourier_mode_counts`.

- **Given:** U-FNO models built from n_modes=(4,4) and (4,5), which both retain three final-axis rFFT bins.
- **When:** Load one enhanced model's state into the other.
- **Expect:** ValueError identifies the configuration mismatch despite matching spectral parameter shapes.
- **Why:** Rounded native bin counts must not erase the declared Fourier bandwidth from model replay.

### U04g — test_checkpoint_rejects_a_different_fixed_sno_grid

This test aims to verify that U-SNO checkpoints retain their fixed spectral grid.

Method: `CheckpointContractTests.test_checkpoint_rejects_a_different_fixed_sno_grid`.

- **Given:** Enhanced SNO models on 8 by 10 and 8 by 12 grids with the same directional schedule.
- **When:** Load the first model's state into the second.
- **Expect:** ValueError identifies incompatible grid or configuration settings.
- **Why:** Adding a local branch must not allow fixed shearlet bank state to be reinterpreted on another grid.

### U05a — test_enhancement_rejects_an_unknown_variant

This test aims to verify that with_unet rejects undeclared update variants.

Method: `EnhancementContractTests.test_enhancement_rejects_an_unknown_variant`.

- **Given:** variant='unknown'.
- **When:** Enhance a supported Fourier model.
- **Expect:** ValueError identifies variant.
- **Why:** Misspelled architecture names must not silently select an ordinary or iterative model.

### U05b — test_ordinary_u_rejects_iterative_only_settings

This test aims to verify that ordinary U rejects settings that only have meaning for IU.

Method: `EnhancementContractTests.test_ordinary_u_rejects_iterative_only_settings`.

- **Given:** variant='u' with iterations=2 or delta=0.2 supplied separately.
- **When:** Enhance the source model.
- **Expect:** ValueError identifies the incompatible setting or variant.
- **Why:** Silently ignored iterative options would misrepresent the architecture being trained.

### U05c — test_iu_requires_a_single_source_spectral_layer

This test aims to verify that IU refuses to choose one layer implicitly from a deeper source.

Method: `EnhancementContractTests.test_iu_requires_a_single_source_spectral_layer`.

- **Given:** A two-layer source and variant='iu' with three iterations.
- **When:** Enhance the model.
- **Expect:** ValueError identifies the one-layer requirement.
- **Why:** Selecting or merging independently initialized source layers would make shared IU weights ambiguous.

### U05d — test_iu_iteration_count_requires_an_explicit_integer

This test aims to verify that IU rejects missing or noninteger iteration counts.

Method: `EnhancementContractTests.test_iu_iteration_count_requires_an_explicit_integer`.

- **Given:** iterations equal to None, True, 3.0 or a string.
- **When:** Enhance a one-layer source as IU.
- **Expect:** TypeError identifies iterations.
- **Why:** Repetition count must be explicitly chosen rather than guessed or silently converted.

### U05e — test_iu_iteration_count_must_be_positive

This test aims to verify that IU rejects zero or negative iteration counts.

Method: `EnhancementContractTests.test_iu_iteration_count_must_be_positive`.

- **Given:** iterations equal to zero or minus one.
- **When:** Enhance a one-layer source as IU.
- **Expect:** ValueError identifies iterations.
- **Why:** A shared iterative model must apply at least one declared update.

### U05f — test_iu_delta_must_be_positive_finite_and_representable_in_float32

This test aims to verify that IU rejects step sizes outside its positive finite float32 contract.

Method: `EnhancementContractTests.test_iu_delta_must_be_positive_finite_and_representable_in_float32`.

- **Given:** delta equal to zero, a negative number, NaN, infinity, 1e100, the integer 10**1000 or the underflowing value 1e-50.
- **When:** Enhance a one-layer source as IU.
- **Expect:** ValueError identifies delta.
- **Why:** Invalid update sizes must not silently disable iteration, reverse its sign or overflow its arithmetic.

### U05g — test_iu_delta_requires_a_real_number

This test aims to verify that IU rejects nonnumeric or boolean delta settings.

Method: `EnhancementContractTests.test_iu_delta_requires_a_real_number`.

- **Given:** delta equal to True, a string or a complex number.
- **When:** Enhance a one-layer source as IU.
- **Expect:** TypeError identifies delta.
- **Why:** Implicit conversion would hide a malformed numerical update declaration.

### U05h — test_enhancement_rejects_an_unsupported_module

This test aims to verify that with_unet refuses modules outside its supported operator factories.

Method: `EnhancementContractTests.test_enhancement_rejects_an_unsupported_module`.

- **Given:** An arbitrary Conv2d instead of an FNO, SNO, LSNO or LFNO model.
- **When:** Request enhancement.
- **Expect:** TypeError identifies the model or supported factory contract.
- **Why:** An unrelated module has no defined spectral block interface for this transformation.

### U05i — test_enhancement_rejects_an_already_enhanced_model

This test aims to verify that with_unet refuses to enhance the same architecture twice.

Method: `EnhancementContractTests.test_enhancement_rejects_an_already_enhanced_model`.

- **Given:** A model already enhanced with U.
- **When:** Pass it to with_unet again.
- **Expect:** ValueError identifies the existing enhancement.
- **Why:** Replacing an existing local branch would discard or ambiguously reuse learned architecture state.

### U05j — test_enhancement_rejects_a_base_converted_to_float64

This test aims to verify that with_unet requires the source model's real parameters to remain float32.

Method: `EnhancementContractTests.test_enhancement_rejects_a_base_converted_to_float64`.

- **Given:** A supported Fourier source converted to float64.
- **When:** Add local branches.
- **Expect:** TypeError identifies the float32 requirement.
- **Why:** Combining a float64 source with newly initialized float32 local convolutions would violate the declared model precision.

### U05k — test_converter_rejects_fixed_grids_too_small_for_the_local_depth

This test aims to verify that with_unet validates known fixed grids against the requested pooling depth.

Method: `EnhancementContractTests.test_converter_rejects_fixed_grids_too_small_for_the_local_depth`.

- **Given:** SNO, LSNO and LFNO fixed to 8 by 10 samples and unet_levels=4, which requires at least 16 samples per axis.
- **When:** Request enhancement.
- **Expect:** ValueError identifies the model size or local level requirement during construction.
- **Why:** A known incompatible fixed grid should fail before training or the first forward pass.

## test_visualization.py

### D01a — test_odd_width_mirrors_missing_columns_with_the_opposite_row

This test aims to verify that plot_shearlet_bank completes odd-width frequency planes using simultaneous row and column reversal.

Method: `FrequencyDisplayTests.test_odd_width_mirrors_missing_columns_with_the_opposite_row`.

- **Given:** One stored 3 by 3 window containing rows (1,2,3), (4,5,6), (7,8,9), with original spatial size (3,5).
- **When:** Plot that candidate's squared window on the centered full grid.
- **Expect:** The displayed rows are (6,5,7,8,9), (3,2,1,2,3), (9,8,4,5,6), squared elementwise.
- **Why:** Mirroring columns without reversing ky would display the wrong directional frequencies; this explicit pixel oracle also fixes the odd-grid shift.

### D01b — test_even_width_keeps_the_stored_zero_and_nyquist_columns_verbatim

This test aims to verify that plot_shearlet_bank preserves asymmetric stored boundary columns on even grids.

Method: `FrequencyDisplayTests.test_even_width_keeps_the_stored_zero_and_nyquist_columns_verbatim`.

- **Given:** One stored 3 by 3 window containing rows (1,2,3), (4,5,6), (7,8,9), with original spatial size (3,4).
- **When:** Plot its centered squared window.
- **Expect:** The displayed rows are (9,5,7,8), (3,2,1,2), (6,8,4,5), squared elementwise.
- **Why:** The stored zero and Nyquist columns must not be averaged with their opposite rows or duplicated as missing frequencies.

### D01c — test_sampled_directional_nyquist_asymmetry_is_not_projected_away

This test aims to verify that plot_shearlet_bank displays the actual directional window at the even-grid Nyquist boundary.

Method: `FrequencyDisplayTests.test_sampled_directional_nyquist_asymmetry_is_not_projected_away`.

- **Given:** The 8 by 8 bank with shears=(1,), whose candidate 3 has stored powers approximately 0.5 and zero at (ky,kx)=(2,4) and (-2,4).
- **When:** Display candidate 3 on the centered full grid.
- **Expect:** Its displayed kx=-4 column retains power 0.5 at ky=2 and zero at ky=-2 within 1e-7 absolute tolerance.
- **Why:** An inverse-FFT real projection would symmetrize these values and conceal the raw bank's boundary behavior.

### D01d — test_dominant_colors_store_retained_positions_and_label_original_ids

This test aims to verify that the dominant-band display distinguishes color positions from original candidate IDs.

Method: `FrequencyDisplayTests.test_dominant_colors_store_retained_positions_and_label_original_ids`.

- **Given:** Retained candidates 4 and 19 with alternating larger powers on a stored 2 by 2 half-grid.
- **When:** Inspect the dominant image and its categorical colorbar.
- **Expect:** Centered image values are retained positions (0 or 1), while the colorbar tick labels are 4 and 19.
- **Why:** Pruned or nonconsecutive candidate IDs must not create empty color categories or be mistaken for tensor positions.

### D01e — test_coverage_keeps_raw_float64_squared_sums_without_normalizing_or_clipping

This test aims to verify that the coverage display preserves the supplied windows' actual squared sum.

Method: `FrequencyDisplayTests.test_coverage_keeps_raw_float64_squared_sums_without_normalizing_or_clipping`.

- **Given:** Two constant float32 windows with amplitudes (0.3,0.4) or (2,3).
- **When:** Inspect the total-coverage image and its color limits.
- **Expect:** Every pixel is the float64 sum of the supplied amplitudes squared, and the upper color limit includes that value even when it exceeds one.
- **Why:** Renormalization, float32 accumulation or clipped excess coverage would hide defects in the supplied bank.

### D01f — test_uncovered_frequencies_are_masked_white_in_the_dominant_display

This test aims to verify that the dominant-band plot distinguishes an uncovered frequency from a winning band.

Method: `FrequencyDisplayTests.test_uncovered_frequencies_are_masked_white_in_the_dominant_display`.

- **Given:** Two zero windows except for unit power at the first band's DC pixel.
- **When:** Plot a 2 by 3 frequency grid.
- **Expect:** Only centered DC is unmasked in the dominant image, all other pixels are masked white, and coverage remains zero at those pixels.
- **Why:** Argmax alone would label every uncovered frequency as the first band and conceal a gap in the bank.

### D01g — test_selected_panels_use_candidate_ids_in_the_requested_order

This test aims to verify that selected-band plots resolve original candidate IDs rather than retained positions.

Method: `FrequencyDisplayTests.test_selected_panels_use_candidate_ids_in_the_requested_order`.

- **Given:** Candidate IDs (4,19), constant window amplitudes (1,3), and requested bands [19,4].
- **When:** Construct the figure and inspect its returned axes.
- **Expect:** A flat list contains dominant, coverage, candidate 19 power nine, and candidate 4 power one in that order.
- **Why:** Selection must remain meaningful after pruning and must preserve the caller's comparison order.

### D01h — test_singleton_axes_preserve_the_fullband_display

This test aims to verify that plot_shearlet_bank handles grids with a single stored spatial row or column.

Method: `FrequencyDisplayTests.test_singleton_axes_preserve_the_fullband_display`.

- **Given:** One fullband window on spatial sizes (1,1), (1,5) and (4,1).
- **When:** Plot coverage and the selected candidate zero.
- **Expect:** Dominant positions are zero and both power images are exactly one with the declared full-grid shape.
- **Why:** Empty missing-frequency slices and singleton axes must remain valid rather than dropping dimensions or duplicating frequencies.

### D02a — test_plotting_uses_windows_without_reading_basis_terms

This test aims to verify that plot_shearlet_bank reads stored windows independently of the enriched spectral basis.

Method: `RenderingAndOwnershipTests.test_plotting_uses_windows_without_reading_basis_terms`.

- **Given:** Identical windows and IDs in two banks, with the second bank's basis deliberately replaced by None.
- **When:** Plot both banks with the same candidate selection.
- **Expect:** Corresponding displayed arrays are exactly equal.
- **Why:** Frequency-window inspection must not depend on unused learned-multiplier basis terms or recompute windows from them.

### D02b — test_plot_extents_place_centered_integer_frequencies_at_pixel_centers

This test aims to verify that plot_shearlet_bank uses frequency coordinates rather than array-index coordinates.

Method: `RenderingAndOwnershipTests.test_plot_extents_place_centered_integer_frequencies_at_pixel_centers`.

- **Given:** Original sizes (3,5) and (4,6) with one fullband window.
- **When:** Inspect every image's extent, origin and axis labels.
- **Expect:** Extents are (-2.5,2.5,-1.5,1.5) and (-3.5,2.5,-2.5,1.5), origin is lower, kx labels the horizontal axis and ky the vertical axis.
- **Why:** Odd and even FFT grids have different centered endpoints, and reversing the vertical axis would mislabel directions.

### D02c — test_returned_figure_can_render_to_a_notebook_png_buffer

This test aims to verify that the returned shearlet figure can be rendered without a desktop display.

Method: `RenderingAndOwnershipTests.test_returned_figure_can_render_to_a_notebook_png_buffer`.

- **Given:** An Agg figure returned for a real 8 by 8 bank with one selected directional candidate.
- **When:** Explicitly render its canvas to an in-memory PNG buffer.
- **Expect:** The buffer begins with the PNG signature and contains rendered image bytes.
- **Why:** Notebook and headless workflows need a usable figure object rather than only unrendered numerical arrays.

### D02d — test_plotting_preserves_input_tensors_and_their_gradient_flags

This test aims to verify that plot_shearlet_bank leaves caller-owned bank state unchanged.

Method: `RenderingAndOwnershipTests.test_plotting_preserves_input_tensors_and_their_gradient_flags`.

- **Given:** Windows requiring gradients with preexisting gradient values, their basis tensor, their candidate IDs and saved copies of all values.
- **When:** Plot the bank.
- **Expect:** Every input tensor and the preexisting gradient remain exactly unchanged, and windows still require gradients.
- **Why:** A diagnostic must detach a display copy without mutating model data or its training graph.

### D02e — test_plotting_preserves_torch_and_numpy_random_streams

This test aims to verify that plot_shearlet_bank consumes no random values.

Method: `RenderingAndOwnershipTests.test_plotting_preserves_torch_and_numpy_random_streams`.

- **Given:** Saved PyTorch and NumPy RNG states before plotting a fixed bank.
- **When:** Construct its coverage figure.
- **Expect:** Both RNG states remain exactly unchanged.
- **Why:** Viewing diagnostics must not alter subsequent model initialization or experiment sampling.

### D02f — test_plotting_does_not_show_save_or_change_the_backend_implicitly

This test aims to verify that plot_shearlet_bank only constructs a figure until its caller chooses a display or save action.

Method: `RenderingAndOwnershipTests.test_plotting_does_not_show_save_or_change_the_backend_implicitly`.

- **Given:** Deliberately failing pyplot.show, pyplot.savefig, Figure.savefig and matplotlib.use functions.
- **When:** Request a shearlet figure.
- **Expect:** Construction succeeds without calling any of those side-effect functions.
- **Why:** A reusable notebook diagnostic must not open windows, write files or replace the caller's rendering backend unexpectedly.

### D02g — test_importing_visualization_does_not_load_matplotlib

This test aims to verify that importing spectralop.visualization leaves its optional plotting dependency unloaded.

Method: `RenderingAndOwnershipTests.test_importing_visualization_does_not_load_matplotlib`.

- **Given:** A fresh isolated Python process with the package source directory on its import path.
- **When:** Import spectralop.visualization without requesting a plot.
- **Expect:** No matplotlib module has been imported.
- **Why:** Model and window utilities must remain importable without activating an optional plotting stack.

### D03a — test_bank_requires_the_explicit_shearlet_bank_container

This test aims to verify that plot_shearlet_bank rejects objects without the declared bank interface.

Method: `PlotContractTests.test_bank_requires_the_explicit_shearlet_bank_container`.

- **Given:** None, a tensor or a mapping instead of a ShearletBank.
- **When:** Request a plot.
- **Expect:** TypeError identifies bank.
- **Why:** Plotting must not guess which unrelated object fields contain windows and candidate identities.

### D03b — test_windows_require_float32_or_float64_tensors

This test aims to verify that plot_shearlet_bank rejects window values outside its floating tensor contract.

Method: `PlotContractTests.test_windows_require_float32_or_float64_tensors`.

- **Given:** Windows replaced by a list or by int64, float16 or complex64 tensors.
- **When:** Plot the bank.
- **Expect:** TypeError identifies windows.
- **Why:** Implicit conversions could discard phase, lose precision or reinterpret malformed scientific data.

### D03c — test_windows_shape_must_match_the_nonempty_stored_half_grid

This test aims to verify that plot_shearlet_bank requires a nonempty band axis and the declared rFFT spatial shape.

Method: `PlotContractTests.test_windows_shape_must_match_the_nonempty_stored_half_grid`.

- **Given:** A 2 by 3 spatial size and windows with missing rank, zero bands, the wrong height or the wrong stored width.
- **When:** Plot each malformed bank.
- **Expect:** ValueError identifies the windows shape.
- **Why:** The original spatial size determines exactly which columns are stored and which frequencies must be mirrored.

### D03d — test_nonfinite_windows_are_rejected

This test aims to verify that plot_shearlet_bank refuses nonfinite stored window amplitudes.

Method: `PlotContractTests.test_nonfinite_windows_are_rejected`.

- **Given:** One window entry changed to NaN, positive infinity or negative infinity.
- **When:** Plot the bank.
- **Expect:** ValueError identifies finite windows as required.
- **Why:** A plot must not hide nonfinite numerical failures behind a color mapping.

### D03e — test_negative_window_amplitudes_are_rejected

This test aims to verify that plot_shearlet_bank enforces nonnegative window amplitudes before squaring.

Method: `PlotContractTests.test_negative_window_amplitudes_are_rejected`.

- **Given:** One stored window amplitude changed to minus one.
- **When:** Plot the bank.
- **Expect:** ValueError identifies nonnegative windows as required.
- **Why:** Squaring would otherwise conceal a sign error in the declared shearlet windows.

### D03f — test_squared_coverage_overflow_is_rejected_before_creating_a_figure

This test aims to verify that plot_shearlet_bank rejects float64 overflow in squared coverage.

Method: `PlotContractTests.test_squared_coverage_overflow_is_rejected_before_creating_a_figure`.

- **Given:** Finite float64 window amplitudes of 1e200 and a saved list of open figures.
- **When:** Request a plot.
- **Expect:** ValueError identifies nonfinite squared coverage and no new figure is created.
- **Why:** Finite amplitudes can still overflow when squared, so validation must precede rendering.

### D03g — test_candidate_ids_require_an_int64_tensor

This test aims to verify that plot_shearlet_bank requires explicit int64 candidate identities.

Method: `PlotContractTests.test_candidate_ids_require_an_int64_tensor`.

- **Given:** band_indices replaced by a list, int32 tensor or float32 tensor.
- **When:** Plot the bank.
- **Expect:** TypeError identifies band_indices.
- **Why:** Candidate identities must not be rounded or inferred from a loosely typed container.

### D03h — test_candidate_ids_align_one_to_one_with_windows

This test aims to verify that plot_shearlet_bank requires one one-dimensional candidate ID per stored window.

Method: `PlotContractTests.test_candidate_ids_align_one_to_one_with_windows`.

- **Given:** Two windows with zero, one, three or two-dimensional candidate IDs.
- **When:** Plot the bank.
- **Expect:** ValueError identifies band_indices.
- **Why:** A missing, surplus or misranked ID list would attach misleading names to displayed bands.

### D03i — test_duplicate_candidate_ids_are_rejected

This test aims to verify that plot_shearlet_bank refuses ambiguous repeated candidate identities.

Method: `PlotContractTests.test_duplicate_candidate_ids_are_rejected`.

- **Given:** Two stored windows both labeled candidate 4.
- **When:** Plot the bank.
- **Expect:** ValueError identifies the uniqueness requirement.
- **Why:** Selecting candidate 4 must resolve to exactly one retained window.

### D03j — test_negative_candidate_ids_are_rejected

This test aims to verify that plot_shearlet_bank refuses negative stored candidate identities.

Method: `PlotContractTests.test_negative_candidate_ids_are_rejected`.

- **Given:** A bank whose first retained candidate ID is minus one.
- **When:** Plot the bank.
- **Expect:** ValueError identifies the nonnegative ID requirement.
- **Why:** Candidate IDs refer to original nonnegative construction positions, not Python reverse indexing.

### D03k — test_selected_bands_require_an_ordered_tuple_or_list

This test aims to verify that plot_shearlet_bank rejects ambiguous selected-band containers.

Method: `PlotContractTests.test_selected_bands_require_an_ordered_tuple_or_list`.

- **Given:** bands supplied as a scalar, string, set or iterator.
- **When:** Request selected panels.
- **Expect:** TypeError identifies bands.
- **Why:** The order of comparison panels must be explicit and reproducible.

### D03l — test_selected_band_ids_require_python_integers

This test aims to verify that plot_shearlet_bank rejects noninteger selected candidate IDs.

Method: `PlotContractTests.test_selected_band_ids_require_python_integers`.

- **Given:** A requested band ID equal to True, 4.0, a string or None.
- **When:** Request its panel.
- **Expect:** TypeError identifies bands.
- **Why:** Implicit conversion could select an unintended retained candidate.

### D03m — test_selected_ids_must_exist_in_the_retained_candidate_catalog

This test aims to verify that plot_shearlet_bank rejects requested IDs absent from the retained bank.

Method: `PlotContractTests.test_selected_ids_must_exist_in_the_retained_candidate_catalog`.

- **Given:** Retained IDs (4,19) and a requested ID of minus one, zero or 25.
- **When:** Request the selected panel.
- **Expect:** ValueError identifies the missing band.
- **Why:** Neither negative indexing nor retained position zero may stand in for a missing original candidate ID.

### D03n — test_original_spatial_size_is_required_explicitly

This test aims to verify that plot_shearlet_bank never infers the original spatial width from an rFFT half-grid.

Method: `PlotContractTests.test_original_spatial_size_is_required_explicitly`.

- **Given:** A valid bank but no size keyword.
- **When:** Request a figure.
- **Expect:** TypeError identifies the missing size argument.
- **Why:** The same stored width can represent an odd or even original grid with different Nyquist behavior.
