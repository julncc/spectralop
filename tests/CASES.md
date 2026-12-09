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

- **Given:** Extra keyword arguments for padding or resolution scaling.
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

- **Given:** The wrapper and an explicitly configured native FNO with one biased affine lifting layer, both seeded with 17.
- **When:** Compare their named parameters.
- **Expect:** Parameter names, shapes and numerical values are exactly equal.
- **Why:** The wrapper must preserve the backend's trainable architecture and initialization.

### B02b — test_forward_equals_an_explicitly_configured_native_fno

This test aims to verify that model forward preserves native FNO computation.

Method: `BackboneTests.test_forward_equals_an_explicitly_configured_native_fno`.

- **Given:** Equally seeded wrapper/native models with one affine lift and a shared float32 input on an 8 by 6 grid.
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

- **Given:** The checked-in example names fifteen cases, four models, one ten-frame history and four group folds.
- **When:** Expand its configurations without executing a fit.
- **Expect:** All 240 case/model/history/fold combinations have distinct output directories.
- **Why:** Missing or duplicate runs would make the benchmark comparison incomplete or repeated.

### BM01b — test_example_preserves_common_simulation_budget

This test aims to verify that expand_benchmark applies the same configured generation budget to every case.

Method: `BenchmarkExpansionTests.test_example_preserves_common_simulation_budget`.

- **Given:** The checked-in example requests 1,024 trajectories, T=50 and dt=0.01.
- **When:** Inspect the generated source configuration for every expanded run.
- **Expect:** Every source retains those three exact settings.
- **Why:** Model comparisons must not silently use different population sizes or observation schedules.

### BM01c — test_example_requests_seeded_group_folds

This test aims to verify that expand_benchmark preserves the same four-fold scientific split request for each fit.

Method: `BenchmarkExpansionTests.test_example_requests_seeded_group_folds`.

- **Given:** The checked-in benchmark uses 1,024 trajectories per case and group_kfold with four partitions and seed 43.
- **When:** Inspect each expanded split declaration.
- **Expect:** Every run retains group_kfold, n_splits=4 and seed 43, defining 256 validation, 256 test and 512 training trajectories per fold.
- **Why:** The intended evaluation population must be determined before any trajectory is sliced.

### BM01d — test_models_and_histories_share_the_same_case_source_and_split

This test aims to verify that expand_benchmark gives all comparisons within a case identical scientific requests.

Method: `BenchmarkExpansionTests.test_models_and_histories_share_the_same_case_source_and_split`.

- **Given:** Four model/history combinations on each of four folds per checked-in case.
- **When:** Compare their generated sources and split declarations within each case.
- **Expect:** Every comparison uses the same source parameters, generation seed and split seed.
- **Why:** Changing scientific populations between models would confound the intended model comparison.

### BM01e — test_scalar_cases_pack_one_channel_per_history_frame

This test aims to verify that expand_benchmark derives scalar model channel counts from history length.

Method: `BenchmarkExpansionTests.test_scalar_cases_pack_one_channel_per_history_frame`.

- **Given:** Every checked-in case except the two wave cases has one scientific channel.
- **When:** Inspect the derived parameters for history ten across all models.
- **Expect:** in_channels is ten, and out_channels is always one.
- **Why:** A scalar history must not be mistaken for simultaneous target channels.

### BM01f — test_wave_cases_keep_both_state_channels

This test aims to verify that expand_benchmark derives two-channel wave inputs and targets.

Method: `BenchmarkExpansionTests.test_wave_cases_keep_both_state_channels`.

- **Given:** Isotropic and anisotropic wave cases declare two state channels and ten-frame histories.
- **When:** Inspect all four model families' expanded channel parameters.
- **Expect:** Inputs contain twenty channels, while each next-frame target retains two.
- **Why:** Dropping the second wave state would change the physical prediction task.

### BM01g — test_lagrangian_residuals_select_the_latest_history_frame

This test aims to verify that expand_benchmark selects the newest frame for LSNO and LFNO residuals.

Method: `BenchmarkExpansionTests.test_lagrangian_residuals_select_the_latest_history_frame`.

- **Given:** Scalar and two-channel wave histories packed oldest frame first.
- **When:** Inspect the derived residual_channels for ten-frame histories.
- **Expect:** Scalar residual indices are [9]; wave residual indices are [18,19].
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
- **Expect:** Thirty-two runs cover those two cases with every model, history and fold.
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
- **Expect:** Each index reproduces exactly the sixteen fits for its named case in the full campaign.
- **Why:** An off-by-one index could run a different problem or duplicate a neighbouring array task.

### BM01ah — test_invalid_array_indices_are_rejected

This test aims to verify that expand_benchmark refuses invalid numeric case selections.

Method: `BenchmarkExpansionTests.test_invalid_array_indices_are_rejected`.

- **Given:** Negative, out-of-range, boolean or fractional indices, or both a name and an index.
- **When:** Expand the checked-in benchmark with each selection.
- **Expect:** Every invalid selection raises an error before preparing cases.
- **Why:** A malformed array assignment must not silently train a different case.

### BM01ai — test_example_assigns_patience_to_every_fit

This test aims to verify that expand_benchmark preserves patience 150 for every fit.

Method: `BenchmarkExpansionTests.test_example_assigns_patience_to_every_fit`.

- **Given:** The example requests early-stopping patience 150.
- **When:** Inspect the stopping settings for all expanded models and cases.
- **Expect:** Every fit retains patience 150.
- **Why:** A model comparison must not stop one family earlier because expansion lost its stopping budget.

### BM01aj — test_example_uses_relative_l2_for_every_fit

This test aims to verify that expand_benchmark assigns the checked-in relative-L2 objective to every model and fold.

Method: `BenchmarkExpansionTests.test_example_uses_relative_l2_for_every_fit`.

- **Given:** Fifteen cases, four model families, four folds and a shared relative_l2 training loss.
- **When:** Inspect the training objective of every expanded fit.
- **Expect:** All 240 fits use relative_l2 without falling back to the package's default loss.
- **Why:** A model comparison must use the same declared task objective across cases, architectures and folds.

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

- **Given:** A case repeats T or dt already present in the common data parameters.
- **When:** Expand each request, even when the repeated value is equal.
- **Expect:** ValueError identifies a common-parameter override.
- **Why:** The shared observation schedule must have one unambiguous declaration.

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

### BM01y — test_eight_ranks_allow_validation_sampler_padding

This test aims to verify that expand_benchmark accepts eight-rank validation with sampler padding.

Method: `BenchmarkExpansionTests.test_eight_ranks_allow_validation_sampler_padding`.

- **Given:** A single repeated holdout reserves ten validation trajectories, producing ten recursive validation samples.
- **When:** Expand the request with eight GPU workers per node.
- **Expect:** All 60 runs retain eight devices even though ten is not divisible by eight.
- **Why:** The supported padded validation policy must not block the configured distributed run.

### BM01z — test_two_explicit_devices_are_accepted_for_all_example_histories

This test aims to verify that expand_benchmark accepts two explicitly selected devices without hardware probing.

Method: `BenchmarkExpansionTests.test_two_explicit_devices_are_accepted_for_all_example_histories`.

- **Given:** The checked-in example uses GPU indices [0,2], producing world size two.
- **When:** Expand the benchmark with hardware resolution patched to fail if called.
- **Expect:** All 240 runs retain [0,2], with sixteen validation trajectories in each fold.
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

- **Given:** The fifteen expanded source recipes at N=128 (N=256 for narrow ridges) and T=50, with numerical execution replaced by a first-job inspector.
- **When:** Dispatch each source through Datum and consume its first sampled initial-condition job without calling its solver.
- **Expect:** Every recipe supplies one initial-condition job, 50 times spaced by 0.01 and its declared one or two channels.
- **Why:** Structural benchmark parsing alone cannot detect unsupported numerical keywords or invalid sampler settings; this check does not attest solver accuracy.

### BM01ad — test_checked_in_models_construct_at_the_requested_grid

This test aims to verify that every distinct checked-in model configuration constructs at its requested spatial scale.

Method: `BenchmarkExpansionTests.test_checked_in_models_construct_at_the_requested_grid`.

- **Given:** The example's four model families, one- or two-channel fields, ten-frame histories, and 64-by-64 training reference grids.
- **When:** Construct each of the eight distinct models on CPU, releasing it before constructing the next without evaluating any fields.
- **Expect:** Every constructor returns a PyTorch module with the requested input and output channel counts.
- **Why:** Signature validation cannot establish that numerical builder settings and declared shearlet banks work at the actual requested scale; this checks construction, not forward accuracy or training capacity.

### BM01ae — test_example_pins_the_same_shear_schedule_for_sno_and_lsno

This test aims to verify that the benchmark explicitly fixes the same shearlet schedule for SNO and LSNO.

Method: `BenchmarkExpansionTests.test_example_pins_the_same_shear_schedule_for_sno_and_lsno`.

- **Given:** The checked-in 256-by-256 benchmark with both SNO and LSNO across fifteen cases with ten-frame histories.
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

### EV01i — test_other_completed_histories_do_not_change_a_fixed_forecast

This test aims to verify that evaluating a fit alone or alongside other histories gives identical predictions.

Method: `RolloutEvaluationTests.test_other_completed_histories_do_not_change_a_fixed_forecast`.

- **Given:** A saved history-one FNO and a campaign also containing history-two fits.
- **When:** Evaluate the FNO alone and the full campaign from frame two for three predictions.
- **Expect:** The FNO's predicted arrays and every held-out metrics row are identical.
- **Why:** Completion of another training run must not change an existing model's measured forecast.

### EV01j — test_forecast_origin_before_history_fails_before_loading_models

This test aims to verify that evaluation rejects an origin that cannot supply every fit's history.

Method: `RolloutEvaluationTests.test_forecast_origin_before_history_fails_before_loading_models`.

- **Given:** Completed history-one and history-two fits and first forecast frame one.
- **When:** Request a two-step evaluation with model loading mocked.
- **Expect:** An insufficient-history error and no model loading.
- **Why:** Negative history slicing would silently read the wrong observations.

### EV01k — test_forecast_beyond_test_record_fails_before_loading_models

This test aims to verify that evaluation rejects a forecast ending beyond a held-out trajectory.

Method: `RolloutEvaluationTests.test_forecast_beyond_test_record_fails_before_loading_models`.

- **Given:** Six-frame test records and a forecast beginning at frame two for five steps.
- **When:** Request evaluation with model loading mocked.
- **Expect:** An out-of-bounds error and no model loading.
- **Why:** Missing future observations must not shorten the measured horizon silently.

### EV01l — test_forecast_beyond_comparison_record_fails_before_loading_models

This test aims to verify that evaluation checks the independent comparison interval before loading models.

Method: `RolloutEvaluationTests.test_forecast_beyond_comparison_record_fails_before_loading_models`.

- **Given:** Six-frame test records and a supplied comparison reference containing only three frames.
- **When:** Request two predictions beginning at frame two.
- **Expect:** An error naming the short comparison record and no model loading.
- **Why:** A valid test population does not guarantee that a separately generated comparison covers the same interval.

### EV02a — test_forecast_metrics_preserve_physical_observation_times

This test aims to verify that evaluation writes saved physical times rather than frame indices multiplied by dt.

Method: `EvaluationTimeTests.test_forecast_metrics_preserve_physical_observation_times`.

- **Given:** A constant four-frame field observed at times 5.0, 5.25, 5.5 and 5.75.
- **When:** Forecast frames two and three with an identity model.
- **Expect:** The metrics rows identify physical times 5.5 and 5.75.
- **Why:** Scientific trajectories may begin at a nonzero physical time.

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
- **Expect:** One-step MSE, no horizon, checkpointing enabled, zero transport weights, AdamW settings, batch size four, CPU, one device and no early stop.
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

### EX01af — test_history_defaults_to_ten_input_frames

This test aims to verify that load_experiment_config defaults history to ten frames.

Method: `ExperimentConfigurationTests.test_history_defaults_to_ten_input_frames`.

- **Given:** A data request with path, fold and field, omitting history.
- **When:** Resolve its JSON configuration.
- **Expect:** data.history equals ten.
- **Why:** The default request must explicitly record its temporal context for replay.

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

### ED01d — test_nondivisible_validation_mean_includes_sampler_padding

This test aims to verify that the distributed CLI includes padded validation visits in its mean.

Method: `DistributedExperimentTests.test_nondivisible_validation_mean_includes_sampler_padding`.

- **Given:** Nine four-frame records split into three folds leave nine adjacent validation pairs for two ranks.
- **When:** Run the actual two-rank experiment CLI.
- **Expect:** Training completes and the saved score matches the ten visits: nine distinct pairs plus the first pair repeated, within 3e-6 tolerance.
- **Why:** Permitted sampler padding must be documented and measured as repeated visits rather than an exact unique-pair mean.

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

- **Given:** Public and native models seeded with 17, three input channels, two output channels, width six, modes (5, 7), one biased affine lift, three blocks and a shared 8 by 9 input.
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

### L04i — test_forward_rejects_coarser_than_reference_grids

This test aims to verify that LSNO rejects inputs coarser than its reference grid.

Method: `ContractTests.test_forward_rejects_coarser_than_reference_grids`.

- **Given:** A model built for 8 by 10 and inputs sized 6 by 10 or 8 by 8.
- **When:** Evaluate the model.
- **Expect:** ValueError identifies size or spatial shape.
- **Why:** Finer-grid transfer does not define how to discard learned frequencies on a coarser grid.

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

- **Given:** Nonzero transport and correction projections and an independently constructed native FNO with one biased affine lift and the declared blocks, skips and projection.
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

### A03f — test_fourier_transport_model_rejects_coarser_than_reference_grids

This test aims to verify that LFNO rejects an input coarser than its reference grid.

Method: `FourierFactoryContractTests.test_fourier_transport_model_rejects_coarser_than_reference_grids`.

- **Given:** A model built for 8 by 10 and inputs with shape (2,3,8,8).
- **When:** Evaluate the complete model.
- **Expect:** ValueError identifies the spatial shape or size mismatch.
- **Why:** LFNO and LSNO share an explicit reference-or-finer resolution contract.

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
- **Expect:** ValueError identifies mse, mae and relative_l2 as the supported labels.
- **Why:** An incorrect objective label would misstate the saved values' meaning.

### LC01u — test_module_import_does_not_import_matplotlib

This test aims to verify that importing loss_curves does not import Matplotlib before plotting.

Method: `LossCurveTests.test_module_import_does_not_import_matplotlib`.

- **Given:** A fresh Python process importing the visualization implementation from the package source.
- **When:** Inspect its imported module names without constructing a plot.
- **Expect:** No matplotlib module is loaded.
- **Why:** Optional plotting must not initialize a rendering backend during ordinary package imports.

### LC02a — test_train_only_plot_preserves_observations_without_validation

This test aims to verify that plot_training_losses renders the observed training curve without requiring validation data.

Method: `LossCurveTests.test_train_only_plot_preserves_observations_without_validation`.

- **Given:** A CSV contains only epoch and train_loss with observations (2,0.5) and (0,4).
- **When:** Plot with validation=False.
- **Expect:** One line named Train has points (0,4) and (2,0.5), and the title names only training loss.
- **Why:** A training-only warmup must produce an inspection artifact without fabricated held-out measurements.

### LC02b — test_validation_setting_requires_a_boolean

This test aims to verify that plot_training_losses rejects nonboolean validation selectors.

Method: `LossCurveTests.test_validation_setting_requires_a_boolean`.

- **Given:** A valid CSV and validation equal to zero, one, null, a string or a list.
- **When:** Request each plot.
- **Expect:** TypeError names validation and requires a boolean.
- **Why:** A mistyped setting must not silently hide or demand held-out metrics.

### LC02c — test_train_only_plot_still_requires_training_column

This test aims to verify that plot_training_losses requires a named train_loss column in training-only mode.

Method: `LossCurveTests.test_train_only_plot_still_requires_training_column`.

- **Given:** A CSV has epoch and val_loss but no train_loss column.
- **When:** Plot with validation=False.
- **Expect:** ValueError requires epoch and train_loss columns.
- **Why:** A held-out curve must not be relabeled as a training observation.

### LC02d — test_train_only_plot_still_requires_a_training_observation

This test aims to verify that plot_training_losses rejects an absent training series in training-only mode.

Method: `LossCurveTests.test_train_only_plot_still_requires_a_training_observation`.

- **Given:** A CSV contains the required epoch and train_loss columns but no recorded loss.
- **When:** Plot with validation=False.
- **Expect:** ValueError requires at least one train_loss observation.
- **Why:** An empty warmup log must not be presented as a completed training curve.

### LC02e — test_train_only_plot_rejects_duplicate_columns

This test aims to verify that plot_training_losses retains unique-column validation in training-only mode.

Method: `LossCurveTests.test_train_only_plot_rejects_duplicate_columns`.

- **Given:** A CSV repeats train_loss in its header with conflicting values.
- **When:** Plot with validation=False.
- **Expect:** ValueError requires unique column names.
- **Why:** Dropping validation must not permit the CSV parser to discard a conflicting training value.

### LC02f — test_train_only_plot_rejects_duplicate_epoch_observations

This test aims to verify that plot_training_losses rejects repeated training observations in training-only mode.

Method: `LossCurveTests.test_train_only_plot_rejects_duplicate_epoch_observations`.

- **Given:** A CSV records training losses one and two at the same epoch zero.
- **When:** Plot with validation=False.
- **Expect:** ValueError identifies duplicate train_loss at epoch zero.
- **Why:** A plotting helper must not invent an averaging or selection policy for repeated warmup rows.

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

## test_objective.py

### OB01a — test_per_example_ratios_are_averaged

This test aims to verify that Objective averages unsquared relative norms per example.

Method: `RelativeL2Tests.test_per_example_ratios_are_averaged`.

- **Given:** Two two-channel fields with target norms 5 and 12 and error norms 5 and 24.
- **When:** Evaluate relative_l2 over the two examples.
- **Expect:** A scalar float32 value (5/5 + 24/12)/2 = 1.5 exactly.
- **Why:** A batch-global ratio, squared ratio or per-channel normalization gives a different objective.

### OB01b — test_prediction_gradient_matches_manual_derivative

This test aims to verify that Objective differentiates each relative norm with its batch weight.

Method: `RelativeL2Tests.test_prediction_gradient_matches_manual_derivative`.

- **Given:** Target vectors (3,0,0,4) and (0,0,0,12), with errors (3,0,0,4) and (0,0,0,24).
- **When:** Backpropagate relative_l2 to predictions.
- **Expect:** Gradients (3/50,0,0,4/50) and (0,0,0,1/24), within float32 rounding.
- **Why:** The loss must retain its analytical derivative through norm reduction and precision conversion.

### OB01c — test_joint_rescaling_preserves_relative_error

This test aims to verify that Objective does not impose an amplitude floor on nonzero targets.

Method: `RelativeL2Tests.test_joint_rescaling_preserves_relative_error`.

- **Given:** The same two-example problem scaled jointly by 1e-30, 1e-10, -2 or 1e30.
- **When:** Compute relative_l2 for each scaled prediction and target.
- **Expect:** Loss 1.5 within 2e-6 relative tolerance for input float32 rounding.
- **Why:** Implicit epsilon floors, underflowed norms or overflowed norms would change relative weighting.

### OB01d — test_exact_nonzero_prediction_has_zero_loss

This test aims to verify that Objective returns zero at exact agreement with nonzero fields.

Method: `RelativeL2Tests.test_exact_nonzero_prediction_has_zero_loss`.

- **Given:** Two nonzero target fields and identical predictions.
- **When:** Calculate relative_l2.
- **Expect:** Exactly zero loss.
- **Why:** A stabilizer must not introduce an error floor at a correct prediction.

### OB01e — test_exact_nonzero_prediction_has_zero_subgradient

This test aims to verify that Objective uses a finite zero subgradient at exact agreement.

Method: `RelativeL2Tests.test_exact_nonzero_prediction_has_zero_subgradient`.

- **Given:** Trainable predictions exactly equal to nonzero targets.
- **When:** Backpropagate relative_l2.
- **Expect:** Every prediction gradient is exactly zero.
- **Why:** Differentiating a manual square-root-of-squares can produce NaN at zero residual.

### OB01f — test_one_zero_target_rejects_the_batch

This test aims to verify that Objective refuses an undefined ratio in any batch example.

Method: `RelativeL2Tests.test_one_zero_target_rejects_the_batch`.

- **Given:** One valid target field and one zero target with a nonzero prediction.
- **When:** Calculate relative_l2 over both examples.
- **Expect:** ValueError identifies the nonzero target norm requirement.
- **Why:** Skipping the example or inventing a denominator would silently change the optimization problem.

### OB01g — test_matching_zero_target_is_still_rejected

This test aims to verify that Objective rejects zero-over-zero even at exact agreement.

Method: `RelativeL2Tests.test_matching_zero_target_is_still_rejected`.

- **Given:** A zero prediction and zero target of shape (1,1,2,2).
- **When:** Calculate relative_l2.
- **Expect:** ValueError identifies the nonzero target norm requirement.
- **Why:** The training objective must not acquire a discontinuous special definition for zero targets.

### OB01h — test_large_opposite_fields_do_not_overflow_before_the_ratio

This test aims to verify that Objective subtracts large finite fields in sufficient precision.

Method: `RelativeL2Tests.test_large_opposite_fields_do_not_overflow_before_the_ratio`.

- **Given:** A target filled with 3e38 and a prediction filled with -3e38.
- **When:** Calculate relative_l2.
- **Expect:** Exactly 2 rather than an intermediate overflow.
- **Why:** Float32 subtraction can overflow even though the dimensionless relative error is small.

### OB01i — test_small_nonzero_target_preserves_the_finite_gradient

This test aims to verify that Objective retains the analytical gradient for small nonzero fields.

Method: `RelativeL2Tests.test_small_nonzero_target_preserves_the_finite_gradient`.

- **Given:** A one-element target of 1e-30 and prediction twice that target.
- **When:** Backpropagate relative_l2 to the prediction.
- **Expect:** Gradient approximately 1e30, within 2e-6 relative float32 tolerance.
- **Why:** Squaring in float32 would erase the target norm and invalidate this representable gradient.

### OB01j — test_ratio_not_representable_in_float32_is_rejected

This test aims to verify that Objective rejects a relative loss beyond its output precision.

Method: `RelativeL2Tests.test_ratio_not_representable_in_float32_is_rejected`.

- **Given:** A prediction of 3e38 and a nonzero target of 1e-10.
- **When:** Calculate relative_l2.
- **Expect:** ValueError states that loss must be finite in float32.
- **Why:** Finite double-precision intermediate values must not return an infinite training scalar.

### OB01k — test_noncontiguous_fields_have_the_same_loss

This test aims to verify that Objective accepts valid fields without requiring contiguous storage.

Method: `RelativeL2Tests.test_noncontiguous_fields_have_the_same_loss`.

- **Given:** The two-example fields with channel and width dimensions transposed.
- **When:** Compute relative_l2 on the noncontiguous views.
- **Expect:** Exactly 1.5, as for the original fields.
- **Why:** Tensor layout must not alter which physical entries participate in the norm.

### OB01l — test_relative_loss_does_not_modify_supplied_fields

This test aims to verify that Objective leaves caller-owned field values unchanged.

Method: `RelativeL2Tests.test_relative_loss_does_not_modify_supplied_fields`.

- **Given:** Prediction and target fields with saved copies of their values.
- **When:** Compute relative_l2 and backpropagate to predictions.
- **Expect:** Both supplied fields retain their original values exactly.
- **Why:** Loss normalization must not modify data reused by another objective or iteration.

## test_optimizer_settings.py

### OP01a — test_default_optimizer_settings

This test aims to verify that optimizer_config selects AdamW with explicit numerical defaults.

Method: `OptimizerConfigurationTests.test_default_optimizer_settings`.

- **Given:** No optimizer settings.
- **When:** Resolve the configuration.
- **Expect:** name='adamw', lr=0.001, weight_decay=0.0 and decay_policy='selective', without a scheduler.
- **Why:** Omitted settings must have a documented and reproducible meaning.

### OP01b — test_adam_defaults_disable_decay_with_all_parameter_policy

This test aims to verify that optimizer_config resolves Adam without introducing weight decay.

Method: `OptimizerConfigurationTests.test_adam_defaults_disable_decay_with_all_parameter_policy`.

- **Given:** name='adam' and no other settings.
- **When:** Resolve the configuration.
- **Expect:** name='adam', lr=0.001, weight_decay=0.0 and decay_policy='all'.
- **Why:** Omitted decay must remain zero while recording which parameters a positive value would affect.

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

### OP01f — test_adam_accepts_weight_decay

This test aims to verify that optimizer_config retains explicitly requested Adam weight decay.

Method: `OptimizerConfigurationTests.test_adam_accepts_weight_decay`.

- **Given:** name='adam' with weight_decay=0 or 0.2.
- **When:** Resolve the configuration.
- **Expect:** The resolved Adam settings retain that weight_decay value.
- **Why:** A coupled L2 training recipe needs its requested regularization strength preserved.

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

### OP01j — test_scheduler_requires_known_name

This test aims to verify that optimizer_config requires an explicit supported scheduler name.

Method: `OptimizerConfigurationTests.test_scheduler_requires_known_name`.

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
- **When:** Construct spectralop.models.backbone.build_operator and native FNO with one affine lift and no normalization, using seed 17 and identical dimensions.
- **Expect:** Their outputs are exactly equal when importing only the installed package.
- **Why:** Source-tree tests cannot detect a wheel missing the public implementation or packaging stale code.

### P01b — test_source_archive_rebuild_preserves_native_fno_output

This test aims to verify that a wheel rebuilt from the source archive preserves the public operator's numerical result.

Method: `PackageTests.test_source_archive_rebuild_preserves_native_fno_output`.

- **Given:** The source archive unpacked outside the checkout and rebuilt into an installed wheel.
- **When:** Compare spectralop.models.backbone.build_operator and native FNO with one affine lift and no normalization, using identical seed, dimensions and an 8x9 input.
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
- **When:** Construct build_fno and native FNO with one affine lift and no normalization, using seed 17 and identical dimensions.
- **Expect:** Their outputs are exactly equal using spectralop.models.fno from the installation.
- **Why:** The model module must be included in the wheel and retain its numerical behavior.

### P02b — test_source_archive_rebuild_preserves_build_fno_output

This test aims to verify that build_fno works after rebuilding the source archive.

Method: `PackageTests.test_source_archive_rebuild_preserves_build_fno_output`.

- **Given:** The source archive rebuilt into a wheel and installed outside the checkout.
- **When:** Compare build_fno and native FNO with one affine lift and no normalization, using seed 17 and an index-coded 8x9 input.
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
- **When:** Compare build_sno with native FNO configured with the same SNO factory, one affine lift and no normalization.
- **Expect:** Predictions are exactly equal using the installed package.
- **Why:** Packaging must preserve the complete public SNO model construction, not just the standalone layer.

### P04d — test_source_archive_rebuild_preserves_sno_model_output

This test aims to verify that build_sno matches neuralop after rebuilding its source archive.

Method: `PackageTests.test_source_archive_rebuild_preserves_sno_model_output`.

- **Given:** A source-rebuilt installation, two equally seeded SNO models and an 8x9 input.
- **When:** Compare build_sno with native FNO configured with the same SNO factory, one affine lift and no normalization.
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
- **Expect:** Each installation resolves 240 relative-L2 runs sharing fifteen problem preparations, four folds and ten-frame histories.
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

### C01w — test_input_grid_must_not_be_coarser_than_the_bank

This test aims to verify that SNOConv2d refuses a coarser spatial grid.

Method: `LayerValidationTests.test_input_grid_must_not_be_coarser_than_the_bank`.

- **Given:** A 12 by 10 layer and inputs shaped 10 by 10 or 12 by 8.
- **When:** Evaluate the layer.
- **Expect:** ValueError identifies the grid or spatial size mismatch.
- **Why:** The defined transfer extends reference frequencies to finer grids only.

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

- **Given:** The public builder and an independent native FNO declaration both use one biased affine lift and each start from seed 31.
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

### TR02i — test_relative_l2_is_used_by_the_training_step

This test aims to verify that OperatorModule delegates training to the selected relative-L2 objective.

Method: `TrainingOwnershipAndLossTests.test_relative_l2_is_used_by_the_training_step`.

- **Given:** Inputs [1,2,3,4], identical targets and a learned multiplier of two.
- **When:** Call training_step with loss='relative_l2'.
- **Expect:** Exactly 1, the norm of the error divided by the target norm.
- **Why:** Exposing a standalone loss is insufficient if the training adapter uses a different objective.

### TR02g — test_train_and_validation_logs_request_sample_weighted_distributed_epoch_means

This test aims to verify that OperatorModule logs each stage with explicit epoch aggregation settings.

Method: `TrainingOwnershipAndLossTests.test_train_and_validation_logs_request_sample_weighted_distributed_epoch_means`.

- **Given:** A batch containing two examples.
- **When:** Run a training step and a validation step while capturing log calls.
- **Expect:** Each stage logs total, task, alignment and velocity with on_step=False, on_epoch=True, sync_dist=True and batch_size=2.
- **Why:** Correct distributed and final-short-batch aggregation requires an explicit example count.

### TR02h — test_saved_hyperparameters_exclude_model_objects

This test aims to verify that OperatorModule saves explicit training settings without model objects.

Method: `TrainingOwnershipAndLossTests.test_saved_hyperparameters_exclude_model_objects`.

- **Given:** An operator with loss="mae" and AdamW options lr=0.03 and weight_decay=0.2.
- **When:** Inspect the adapter's saved hyperparameters.
- **Expect:** Loss, resolved optimizer settings, zero transport coefficients and one-step training settings are present, with no model or architecture factory.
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

### TR04m — test_real_trainer_reduces_relative_l2

This test aims to verify that relative-L2 gradients drive learning through a real Lightning fit.

Method: `TrainingIntegrationTests.test_real_trainer_reduces_relative_l2`.

- **Given:** Four nonzero examples of y=2*x and a learned scalar initialized at zero with learning rate 0.1.
- **When:** Fit twenty full-batch CPU epochs using relative_l2.
- **Expect:** The independently calculated error abs(weight/2 - 1) falls below 0.1 from its initial value 1.
- **Why:** The norm and precision conversions must remain connected to automatic backward and optimizer updates.

### TR04n — test_checkpoint_restores_relative_l2_selection

This test aims to verify that loading a Lightning checkpoint retains relative-L2 loss selection.

Method: `TrainingIntegrationTests.test_checkpoint_restores_relative_l2_selection`.

- **Given:** A one-epoch relative_l2 fit of a scalar on nonzero targets, saved to a checkpoint.
- **When:** Load that checkpoint with a fresh scalar model and evaluate its objective.
- **Expect:** The restored loss name is relative_l2 and predictions twice their targets give loss 1.
- **Why:** Evaluation or continued training must not silently revert the saved objective to default MSE.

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

- **Given:** A version-one checkpoint with a changed loss, optimizer setting or transport coefficient, or missing loss/optimizer settings.
- **When:** Invoke the checkpoint-load hook on the requested adapter.
- **Expect:** ValueError for every inconsistent declaration.
- **Why:** Resuming under a different objective or optimizer configuration must not happen silently.

### TR04i — test_saved_checkpoint_training_configuration_is_an_independent_snapshot

This test aims to verify that on_save_checkpoint preserves an independent training configuration.

Method: `TrainingIntegrationTests.test_saved_checkpoint_training_configuration_is_an_independent_snapshot`.

- **Given:** An adapter using MAE, learning rate 0.03 and weight decay 0.2.
- **When:** Save checkpoint metadata, then change the live loss and Lightning's hyperparameter dictionary.
- **Expect:** The saved version-one configuration retains the original loss, optimizer, zero transport coefficients and default one-step training settings.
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

- **Given:** Eight examples, local validation batches of sizes three and one, and Lagrangian penalty weights 0.2 and 0.001.
- **When:** Compare logged val_loss with the direct task MSE plus weighted alignment MSE and summed stream velocity means over all examples.
- **Expect:** Both ranks agree with the direct calculation within 3e-6 relative and absolute tolerance.
- **Why:** Averaging batch means equally would overweight each rank's shorter final batch.

### TD01g — test_short_distributed_fits_keep_parameters_finite

This test aims to verify that the tested distributed fits retain finite model parameters.

Method: `DistributedTrainingTests.test_short_distributed_fits_keep_parameters_finite`.

- **Given:** Four AdamW updates at learning rate 0.005 on the fixed eight-example fixture.
- **When:** Check every parameter after fitting each model family on two CPU ranks.
- **Expect:** All real and complex parameters remain finite.
- **Why:** Agreement between replicas would also hold if both replicas had identical invalid values.

### TD01h — test_distributed_validation_components_match_global_example_means

This test aims to verify that OperatorModule reduces raw validation components by sample count across ranks.

Method: `DistributedTrainingTests.test_distributed_validation_components_match_global_example_means`.

- **Given:** Eight examples, two ranks with validation batches of sizes three and one, and both penalties enabled for LSNO, LFNO and IU-LSNO.
- **When:** Compare logged raw components with task MSE, residual-channel alignment MSE and summed stream velocity means computed over all eight examples.
- **Expect:** Both ranks match each direct component mean within 3e-6 relative and absolute tolerance, including zero disabled penalties.
- **Why:** Unweighted batch averaging or logging coefficient-scaled components would misreport the global objective diagnostics.

## test_trajectory_pairs.py

### TP01ad — test_default_history_uses_ten_input_frames

This test aims to verify that trajectory_pairs defaults to ten-frame input histories.

Method: `TrajectoryPairTests.test_default_history_uses_ten_input_frames`.

- **Given:** Four twelve-frame trajectories with two physical channels per frame.
- **When:** Construct datasets without supplying history and inspect the first training pair.
- **Expect:** Four training pairs; the first packs frames zero through nine into twenty channels and targets frame ten.
- **Why:** The public slicer and experiment configuration must use the same default temporal context.

### TP01a — test_single_frame_values_follow_saved_record_and_time_order

This test aims to verify that trajectory_pairs returns every adjacent frame in saved role order.

Method: `TrajectoryPairTests.test_single_frame_values_follow_saved_record_and_time_order`.

- **Given:** Four-frame trajectories in catalog order c,a,d,b and training order b,a.
- **When:** Explicitly build history-one datasets.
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

## test_transport_configuration.py

### TC01a — test_lagrangian_families_receive_transport_defaults

This test aims to verify that load_experiment_config enables the declared transport defaults for LSNO and LFNO.

Method: `TransportConfigurationTests.test_lagrangian_families_receive_transport_defaults`.

- **Given:** Either family has explicit residual channels and omits both coefficients.
- **When:** Resolve its JSON training section.
- **Expect:** alignment_weight is 0.2 and velocity_weight is 0.001.
- **Why:** Every saved transport run must record the actual default penalties used in optimization.

### TC01b — test_nonlagrangian_families_receive_zero_defaults

This test aims to verify that load_experiment_config disables transport penalties for FNO and SNO.

Method: `TransportConfigurationTests.test_nonlagrangian_families_receive_zero_defaults`.

- **Given:** Either ordinary spectral family omits both coefficients.
- **When:** Resolve its JSON training section.
- **Expect:** Both saved coefficients are exactly zero.
- **Why:** Models without transport outputs must remain valid in a mixed benchmark.

### TC01c — test_unet_wrappers_preserve_transport_defaults

This test aims to verify that load_experiment_config retains transport defaults when LSNO or LFNO uses a U-Net enhancement.

Method: `TransportConfigurationTests.test_unet_wrappers_preserve_transport_defaults`.

- **Given:** Each transport family requests either the u or iu wrapper.
- **When:** Resolve each JSON request without constructing its network.
- **Expect:** Every wrapper retains alignment 0.2 and velocity 0.001.
- **Why:** A core enhancement does not remove the outer transport map or its penalties.

### TC01d — test_alignment_override_keeps_velocity_default

This test aims to verify that load_experiment_config honors an alignment override independently of velocity.

Method: `TransportConfigurationTests.test_alignment_override_keeps_velocity_default`.

- **Given:** An LSNO request sets alignment_weight to 0.7 and omits velocity_weight.
- **When:** Resolve the JSON training section.
- **Expect:** Alignment is 0.7 and velocity remains 0.001.
- **Why:** Changing one coefficient must not silently disable or alter the other penalty.

### TC01e — test_velocity_override_keeps_alignment_default

This test aims to verify that load_experiment_config honors a velocity override independently of alignment.

Method: `TransportConfigurationTests.test_velocity_override_keeps_alignment_default`.

- **Given:** An LFNO request sets velocity_weight to 0.03 and omits alignment_weight.
- **When:** Resolve the JSON training section.
- **Expect:** Velocity is 0.03 and alignment remains 0.2.
- **Why:** A kinetic-penalty experiment must retain its separately configured alignment term.

### TC01f — test_explicit_zero_disables_only_the_selected_penalty

This test aims to verify that load_experiment_config preserves explicit zero coefficients instead of replacing them with defaults.

Method: `TransportConfigurationTests.test_explicit_zero_disables_only_the_selected_penalty`.

- **Given:** An LSNO request sets either alignment_weight or velocity_weight to zero.
- **When:** Resolve the JSON training section.
- **Expect:** That coefficient stays zero and the other keeps its documented default.
- **Why:** Setting zero must provide an unambiguous ablation of one auxiliary term.

### TC01g — test_negative_coefficients_fail

This test aims to verify that load_experiment_config refuses negative transport weights.

Method: `TransportConfigurationTests.test_negative_coefficients_fail`.

- **Given:** An LSNO request sets either coefficient to -0.1.
- **When:** Resolve its JSON configuration.
- **Expect:** ValueError names the negative coefficient.
- **Why:** A negative weight would reward alignment error or larger transport velocities.

### TC01h — test_nonreal_coefficients_fail

This test aims to verify that load_experiment_config refuses coefficients that are not real numbers.

Method: `TransportConfigurationTests.test_nonreal_coefficients_fail`.

- **Given:** Either coefficient is true, false, a numeric string, null or a list.
- **When:** Resolve each otherwise valid LSNO JSON request.
- **Expect:** TypeError names the offending coefficient.
- **Why:** Boolean flags and coercible text must not silently become optimization weights.

### TC01i — test_nonfinite_coefficients_fail_during_training_resolution

This test aims to verify that _training_settings independently rejects nonfinite transport coefficients.

Method: `TransportConfigurationTests.test_nonfinite_coefficients_fail_during_training_resolution`.

- **Given:** A resolved LSNO model and either coefficient equal to NaN or positive or negative infinity.
- **When:** Resolve the training section directly, without a JSON parser rejecting the number first.
- **Expect:** ValueError names the nonfinite coefficient.
- **Why:** The shared section resolver must enforce finite weights for every caller.

### TC01j — test_positive_weights_require_a_lagrangian_family

This test aims to verify that load_experiment_config refuses enabled transport penalties on FNO or SNO.

Method: `TransportConfigurationTests.test_positive_weights_require_a_lagrangian_family`.

- **Given:** Either ordinary family explicitly sets one coefficient to 0.1.
- **When:** Resolve its JSON configuration.
- **Expect:** ValueError reports that transport penalties require LSNO or LFNO.
- **Why:** An unsupported auxiliary output must fail before data generation or a training batch.

### TC01k — test_enabled_alignment_requires_residual_channel_mapping

This test aims to verify that load_experiment_config refuses alignment without an explicit warped-channel selection.

Method: `TransportConfigurationTests.test_enabled_alignment_requires_residual_channel_mapping`.

- **Given:** An LSNO or LFNO request sets residual_channels to null and retains default alignment.
- **When:** Resolve its JSON configuration.
- **Expect:** ValueError names residual_channels.
- **Why:** The parser must not guess which input history channels correspond to the target.

### TC01l — test_velocity_only_allows_no_residual_channel_mapping

This test aims to verify that load_experiment_config allows velocity regularization without a residual-field mapping.

Method: `TransportConfigurationTests.test_velocity_only_allows_no_residual_channel_mapping`.

- **Given:** Either transport family disables pretraining and sets residual_channels to null and alignment_weight to zero.
- **When:** Resolve its JSON configuration.
- **Expect:** The mapping remains None and velocity_weight remains 0.001.
- **Why:** Penalizing the velocity field does not require selecting an input channel to compare with the target.

### TC01m — test_portable_config_reloads_resolved_transport_weights

This test aims to verify that saved_experiment_config preserves explicit transport coefficients when reloaded.

Method: `TransportConfigurationTests.test_portable_config_reloads_resolved_transport_weights`.

- **Given:** An LFNO request resolves alignment zero and velocity 0.03.
- **When:** Save its portable configuration and load that JSON from a new directory.
- **Expect:** The complete training section remains equal to the original resolved section.
- **Why:** Moving a saved experiment must not replace an ablation with current default penalties.

### TC01n — test_resolving_defaults_does_not_mutate_shared_training_settings

This test aims to verify that _training_settings leaves a shared caller-owned section unchanged.

Method: `TransportConfigurationTests.test_resolving_defaults_does_not_mutate_shared_training_settings`.

- **Given:** One training dictionary is reused first for LSNO and then for FNO.
- **When:** Resolve the dictionary against both already resolved model descriptions.
- **Expect:** The original dictionary equals its independent copy and FNO receives two zero weights.
- **Why:** Inserting transport defaults into shared state would contaminate later benchmark models.

### TC01o — test_checked_in_benchmark_resolves_weights_for_each_model

This test aims to verify that expand_benchmark assigns transport weights by model family in the checked-in matrix.

Method: `TransportConfigurationTests.test_checked_in_benchmark_resolves_weights_for_each_model`.

- **Given:** The all-problems benchmark mixes FNO, SNO, LSNO and LFNO with ten-frame histories.
- **When:** Expand every configured run without generating data or constructing models.
- **Expect:** Every LSNO/LFNO run records 0.2 and 0.001; every FNO/SNO run records two zeros.
- **Why:** The shared benchmark training section must produce executable and explicit settings for all families.

### TC01p — test_benchmark_expansion_does_not_mutate_its_shared_request

This test aims to verify that expand_benchmark leaves a caller-owned benchmark request unchanged while resolving model-specific defaults.

Method: `TransportConfigurationTests.test_benchmark_expansion_does_not_mutate_its_shared_request`.

- **Given:** read_json returns the same checked-in request dictionary whose training section is shared across all runs.
- **When:** Expand only its first case with this controlled reader.
- **Expect:** The original nested request still equals its independent deep copy.
- **Why:** Expanding one model must not rewrite weights or model parameters used by another model.

### TC02a — test_real_checkpoint_records_resolved_coefficients

This test aims to verify that run_training carries configured transport coefficients into real Lightning checkpoints.

Method: `ConfiguredTransportRunTests.test_real_checkpoint_records_resolved_coefficients`.

- **Given:** LSNO and LFNO each train one CPU epoch with default penalties and again with both weights zero.
- **When:** Read hyper_parameters and training_configuration from each last checkpoint.
- **Expect:** Both checkpoint sections contain 0.2/0.001 for defaults and 0/0 for the disabled runs.
- **Why:** Reloaded models must recover the actual objective that produced their learned parameters.

### TC02b — test_real_csv_total_uses_configured_coefficients

This test aims to verify that run_training logs the configured weighted objective during real optimization and validation.

Method: `ConfiguredTransportRunTests.test_real_csv_total_uses_configured_coefficients`.

- **Given:** Completed LSNO/LFNO runs with default or disabled transport weights and separate raw CSV components.
- **When:** Compare each observed train_loss and val_loss with task plus the two weighted auxiliary terms.
- **Expect:** All totals agree within 2e-6 relative tolerance and 1e-7 absolute tolerance for float32 epoch reductions.
- **Why:** Correct parser output alone would not prove that JSON coefficients reach the actual loss calculation.

### TC02c — test_real_default_runs_evaluate_transport_terms

This test aims to verify that default LSNO/LFNO configuration actually evaluates both auxiliary penalties.

Method: `ConfiguredTransportRunTests.test_real_default_runs_evaluate_transport_terms`.

- **Given:** Each default-weight model completes two training batches before validation on changing diffusion fields.
- **When:** Read its validation alignment_loss and velocity_penalty from CSV.
- **Expect:** Both raw terms are strictly positive for both model families.
- **Why:** Recording nonzero coefficients must not leave an auxiliary computation disconnected from the real training path.

### TC02d — test_real_zero_weight_runs_log_zero_auxiliary_terms

This test aims to verify that explicit zero JSON coefficients disable the auxiliary terms in real LSNO/LFNO runs.

Method: `ConfiguredTransportRunTests.test_real_zero_weight_runs_log_zero_auxiliary_terms`.

- **Given:** Each transport family completes a CPU epoch with both configured weights zero.
- **When:** Read observed train and validation component columns from CSV.
- **Expect:** All alignment_loss and velocity_penalty entries are exactly zero.
- **Why:** A requested transport-loss ablation must not compute or report enabled auxiliary penalties.

### TC02e — test_real_run_metadata_preserves_resolved_weights

This test aims to verify that run_training records resolved transport weights in its portable experiment artifacts.

Method: `ConfiguredTransportRunTests.test_real_run_metadata_preserves_resolved_weights`.

- **Given:** Completed default and disabled LSNO/LFNO experiments.
- **When:** Read config.json, request.json and run.json from each output directory.
- **Expect:** Every artifact's training section records the same requested coefficient pair.
- **Why:** Reproducibility requires the objective settings alongside the data and model rather than only inside a checkpoint.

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

## test_transport_training.py

### TT01a — test_coefficients_reject_nonreal_declarations

This test aims to verify that OperatorModule requires real transport coefficients.

Method: `TransportTrainingTests.test_coefficients_reject_nonreal_declarations`.

- **Given:** Either coefficient is a boolean, string, complex number or None.
- **When:** Construct the adapter around a real LSNO.
- **Expect:** TypeError names the offending coefficient.
- **Why:** Booleans and coercible strings must not silently configure optimization.

### TT01b — test_coefficients_reject_nonfinite_values

This test aims to verify that OperatorModule rejects nonfinite transport coefficients.

Method: `TransportTrainingTests.test_coefficients_reject_nonfinite_values`.

- **Given:** Either coefficient is NaN or either infinity.
- **When:** Construct the adapter.
- **Expect:** ValueError names the coefficient and its finite requirement.
- **Why:** A nonfinite coefficient invalidates every weighted loss and saved setting.

### TT01c — test_coefficients_reject_negative_values

This test aims to verify that OperatorModule rejects negative transport coefficients.

Method: `TransportTrainingTests.test_coefficients_reject_negative_values`.

- **Given:** Either coefficient is -0.1.
- **When:** Construct the adapter.
- **Expect:** ValueError names the nonnegative coefficient requirement.
- **Why:** A negative penalty would reward the error or velocity magnitude it describes.

### TT01d — test_enabled_penalties_reject_plain_spectral_models

This test aims to verify that OperatorModule requires transport diagnostics for enabled penalties.

Method: `TransportTrainingTests.test_enabled_penalties_reject_plain_spectral_models`.

- **Given:** Plain FNO and SNO models with either transport coefficient positive.
- **When:** Construct the adapter.
- **Expect:** ValueError requires LSNO or LFNO.
- **Why:** Spectral prediction alone does not define warped fields or map velocities.

### TT01e — test_alignment_requires_explicit_residual_channels

This test aims to verify that OperatorModule refuses alignment without an output-to-input mapping.

Method: `TransportTrainingTests.test_alignment_requires_explicit_residual_channels`.

- **Given:** LSNO or LFNO constructed with residual_channels=None.
- **When:** Enable alignment_weight=0.2.
- **Expect:** ValueError identifies residual_channels.
- **Why:** Choosing the final history channels would guess an undeclared scientific layout.

### TT01f — test_velocity_penalty_does_not_require_a_residual

This test aims to verify that OperatorModule permits velocity regularization without residual channels.

Method: `TransportTrainingTests.test_velocity_penalty_does_not_require_a_residual`.

- **Given:** LSNO and LFNO with residual_channels=None and positive velocity_weight.
- **When:** Evaluate the real initialized model on nonzero input and unit targets.
- **Expect:** Finite total loss and a zero initial velocity penalty.
- **Why:** Kinetic regularization depends on predicted maps, not an output-to-input skip.

### TT01g — test_velocity_values_must_be_tensors

This test aims to verify that _velocity_penalty rejects nontensor diagnostics.

Method: `TransportTrainingTests.test_velocity_values_must_be_tensors`.

- **Given:** None, a scalar or a nested list as velocities.
- **When:** Evaluate the velocity reduction against a valid target.
- **Expect:** TypeError identifies velocities as a PyTorch tensor requirement.
- **Why:** Converting caller diagnostics would hide a broken differentiable model contract.

### TT01h — test_velocity_axes_require_nonempty_streams_and_two_components

This test aims to verify that _velocity_penalty requires the declared BK2HW axes.

Method: `TransportTrainingTests.test_velocity_axes_require_nonempty_streams_and_two_components`.

- **Given:** A rank-four tensor, zero streams or three vector components.
- **When:** Evaluate the velocity reduction.
- **Expect:** ValueError identifies the velocity shape contract.
- **Why:** Misinterpreting streams as components changes the mathematical reduction.

### TT01i — test_velocity_batch_and_spatial_axes_must_match_targets

This test aims to verify that _velocity_penalty rejects diagnostics for another batch or grid.

Method: `TransportTrainingTests.test_velocity_batch_and_spatial_axes_must_match_targets`.

- **Given:** Velocities with a different batch count, height or width from targets.
- **When:** Evaluate the reduction.
- **Expect:** ValueError requires matching batch and spatial shapes.
- **Why:** A valid scalar reduction alone cannot establish correspondence to this supervised batch.

### TT01j — test_velocity_dtype_must_be_float32

This test aims to verify that _velocity_penalty requires float32 model diagnostics.

Method: `TransportTrainingTests.test_velocity_dtype_must_be_float32`.

- **Given:** Float64, float16, integer or complex velocities of valid shape.
- **When:** Evaluate the reduction.
- **Expect:** TypeError identifies the float32 requirement.
- **Why:** Silent precision conversion would conceal an unsupported model execution mode.

### TT01k — test_velocity_device_is_checked_before_reading_values

This test aims to verify that _velocity_penalty rejects device mismatch before reducing diagnostics.

Method: `TransportTrainingTests.test_velocity_device_is_checked_before_reading_values`.

- **Given:** Metadata-only velocities on meta and ordinary CPU targets.
- **When:** Evaluate the reduction.
- **Expect:** ValueError explicitly identifies the same-device requirement.
- **Why:** Reading values from meta would raise an unrelated error instead of the contract failure.

### TT01l — test_velocity_values_must_be_finite

This test aims to verify that _velocity_penalty rejects nonfinite individual velocities.

Method: `TransportTrainingTests.test_velocity_values_must_be_finite`.

- **Given:** One velocity component replaced by NaN or either infinity.
- **When:** Evaluate the reduction.
- **Expect:** ValueError names finite velocities.
- **Why:** A nonfinite map value must not silently propagate into optimization or logging.

### TT01m — test_velocity_penalty_must_fit_float32

This test aims to verify that _velocity_penalty rejects an unrepresentable training scalar.

Method: `TransportTrainingTests.test_velocity_penalty_must_fit_float32`.

- **Given:** Finite velocities uniformly equal to 1e20.
- **When:** Reduce their squares and return float32.
- **Expect:** ValueError names a nonfinite velocity penalty.
- **Why:** Finite inputs can still produce a squared objective outside output precision.

### TT01n — test_weighted_total_must_fit_float32

This test aims to verify that OperatorModule rejects overflow introduced by penalty weighting.

Method: `TransportTrainingTests.test_weighted_total_must_fit_float32`.

- **Given:** Finite unit velocities and a finite velocity coefficient of 1e39.
- **When:** Combine their finite raw penalty with a finite task loss.
- **Expect:** ValueError identifies a nonfinite total loss.
- **Why:** Checking each raw component does not establish that its weighted sum is representable.

### TT02a — test_weighted_total_and_raw_logs_match_independent_arithmetic

This test aims to verify that OperatorModule logs raw components and their weighted total separately.

Method: `TransportTrainingTests.test_weighted_total_and_raw_logs_match_independent_arithmetic`.

- **Given:** Task MSE=4, alignment MSE=5, stream penalty=51, and coefficients 0.5 and 0.2.
- **When:** Execute training and validation steps while capturing log calls.
- **Expect:** Total 16.7 and raw logs 4, 5 and 51, with epoch/sample/distributed aggregation flags.
- **Why:** Raw diagnostics and weighted optimization must remain distinguishable in both stages.

### TT02b — test_alignment_uses_the_selected_supervised_loss

This test aims to verify that OperatorModule applies the chosen field objective to alignment.

Method: `TransportTrainingTests.test_alignment_uses_the_selected_supervised_loss`.

- **Given:** Unit targets, prediction 3, and selected warped values 2 and 4.
- **When:** Evaluate MSE, MAE and relative L2 with alignment coefficient 0.5.
- **Expect:** Task/alignment pairs (4,5), (2,2) and (2,sqrt(5)), within float32 rounding.
- **Why:** Alignment must not silently remain MSE when task training selects another norm.

### TT02c — test_alignment_respects_ordered_nonlast_channel_mapping

This test aims to verify that OperatorModule selects ordered explicit channels for alignment.

Method: `TransportTrainingTests.test_alignment_respects_ordered_nonlast_channel_mapping`.

- **Given:** Mapping (1,0), warped channels (2,4,99), and targets (4,2).
- **When:** Evaluate the alignment term.
- **Expect:** Exactly zero alignment loss for either Lagrangian family.
- **Why:** Selecting final channels or discarding mapping order would produce a nonzero error.

### TT02d — test_repeated_alignment_channels_accumulate_their_gradients

This test aims to verify that OperatorModule retains repeated explicit channel contributions.

Method: `TransportTrainingTests.test_repeated_alignment_channels_accumulate_their_gradients`.

- **Given:** Mapping (0,0), warped channel zero=2, targets (0,1), and alignment weight 0.5.
- **When:** Backpropagate the total with an exact task prediction.
- **Expect:** Warped gradient (1.5,0,0) exactly.
- **Why:** Selecting the same scientific channel twice must accumulate both analytical MSE derivatives.

### TT02e — test_velocity_sum_and_weighted_gradient_match_manual_derivative

This test aims to verify that OperatorModule sums stream means without averaging the stream count.

Method: `TransportTrainingTests.test_velocity_sum_and_weighted_gradient_match_manual_derivative`.

- **Given:** BK2HW velocities 1 through 8 with B=K=2, H=W=1 and velocity weight 0.2.
- **When:** Evaluate and differentiate the total with an exact task prediction.
- **Expect:** Raw penalty 16.5+34.5=51 and gradient v/10 within float32 rounding.
- **Why:** A global tensor mean divides value and derivative by an unintended extra factor of two.

### TT02f — test_zero_weights_preserve_the_exact_supervised_path

This test aims to verify that OperatorModule leaves prediction loss and gradients unchanged at zero weights.

Method: `TransportTrainingTests.test_zero_weights_preserve_the_exact_supervised_path`.

- **Given:** Both default coefficients zero and a trainable prediction filled with three against unit targets.
- **When:** Evaluate and differentiate with an ordinary tensor-only model forward.
- **Expect:** Exact MSE=4, gradient=1 per entry, and both disabled terms exactly zero.
- **Why:** Opting out must preserve supervised optimization without requesting unavailable auxiliaries.

### TT02g — test_each_enabled_term_requires_only_its_own_diagnostic

This test aims to verify that OperatorModule skips diagnostics belonging to disabled penalties.

Method: `TransportTrainingTests.test_each_enabled_term_requires_only_its_own_diagnostic`.

- **Given:** An alignment-only aux dictionary or a velocity-only aux dictionary.
- **When:** Evaluate with only the corresponding coefficient enabled.
- **Expect:** Finite total and exactly zero for the absent disabled component.
- **Why:** A zero coefficient must disable computation rather than multiply a potentially invalid result by zero.

### TT02h — test_velocity_mean_avoids_intermediate_square_overflow

This test aims to verify that _velocity_penalty reduces large finite values before its float32 result.

Method: `TransportTrainingTests.test_velocity_mean_avoids_intermediate_square_overflow`.

- **Given:** One component of 1e20 among 100 entries, with all remaining velocities zero.
- **When:** Compute the single-stream mean square.
- **Expect:** A finite penalty near 1e38 within 2e-6 relative input-rounding tolerance.
- **Why:** Squaring directly in float32 overflows although the final mean is representable.

### TT02i — test_enabled_penalties_share_one_model_forward

This test aims to verify that OperatorModule obtains all active terms from one diagnostic forward.

Method: `TransportTrainingTests.test_enabled_penalties_share_one_model_forward`.

- **Given:** Both transport coefficients positive and a prescribed prediction with both auxiliaries.
- **When:** Evaluate all loss terms.
- **Expect:** Exactly one model call with the original input and return_aux=True.
- **Why:** Repeated forwards waste transport computation and could optimize inconsistent predictions.

### TT03a — test_alignment_trains_real_lsno_and_lfno_predictors

This test aims to verify that alignment retains the real transport predictor's gradient path.

Method: `TransportTrainingTests.test_alignment_trains_real_lsno_and_lfno_predictors`.

- **Given:** Initialized LSNO and LFNO, nonconstant input, and spatially shifted selected-channel targets.
- **When:** Backpropagate each raw alignment loss.
- **Expect:** Finite nonzero gradient on the predictor's final projection weight.
- **Why:** Correct scalar arithmetic is insufficient if sampling or diagnostics detach the learned map.

### TT03b — test_velocity_penalty_trains_real_lsno_and_lfno_predictors

This test aims to verify that the kinetic penalty retains the real velocity predictor's learning path.

Method: `TransportTrainingTests.test_velocity_penalty_trains_real_lsno_and_lfno_predictors`.

- **Given:** LSNO and LFNO with activated predictor output projections and nonconstant input.
- **When:** Backpropagate the raw velocity penalty.
- **Expect:** Finite nonzero gradient on each predictor's final projection weight.
- **Why:** Zero-initialized velocities have zero quadratic gradient, so an activated map is needed to test connectivity.

### TT03c — test_transport_terms_do_not_train_correction_parameters

This test aims to verify that auxiliary transport objectives exclude the correction network.

Method: `TransportTrainingTests.test_transport_terms_do_not_train_correction_parameters`.

- **Given:** Real LSNO and LFNO with both transport penalties enabled and an activated predictor.
- **When:** Backpropagate the sum of raw alignment and velocity terms alone.
- **Expect:** Every correction parameter has no gradient.
- **Why:** Transport diagnostics must not accidentally include the final corrected prediction.

### TT03d — test_inference_keeps_the_ordinary_tensor_forward

This test aims to verify that configured transport penalties do not alter inference.

Method: `TransportTrainingTests.test_inference_keeps_the_ordinary_tensor_forward`.

- **Given:** Real LSNO and LFNO adapters with both coefficients positive.
- **When:** Call module(inputs) while observing the real model forward.
- **Expect:** One ordinary input-only call and exactly the model's tensor prediction.
- **Why:** Training configuration must not change the public inference return type or request diagnostics.

### TT03e — test_checkpoint_restores_coefficients_and_loss_terms

This test aims to verify that Lightning checkpoint loading restores the configured transport objective.

Method: `TransportTrainingTests.test_checkpoint_restores_coefficients_and_loss_terms`.

- **Given:** An activated LFNO with MAE, alignment weight 0.3 and velocity weight 0.02.
- **When:** Serialize its checkpoint and load it with a freshly constructed matching model.
- **Expect:** Both coefficients and every computed loss term match exactly on CPU.
- **Why:** Restored weights alone do not reproduce training when auxiliary coefficients are lost.

### TT03f — test_checkpoint_rejects_changed_transport_coefficients

This test aims to verify that Lightning load-time overrides cannot change transport coefficients silently.

Method: `TransportTrainingTests.test_checkpoint_rejects_changed_transport_coefficients`.

- **Given:** A checkpoint with alignment weight 0.3 and velocity weight 0.02.
- **When:** Load it while overriding either coefficient with 0.4.
- **Expect:** ValueError names the mismatching coefficient.
- **Why:** Lightning merges hyperparameter overrides before the hook, so the independent saved configuration must protect the objective.

### TT03g — test_checkpoint_rejects_missing_transport_coefficients

This test aims to verify that OperatorModule does not infer missing saved transport coefficients.

Method: `TransportTrainingTests.test_checkpoint_rejects_missing_transport_coefficients`.

- **Given:** A saved zero-weight training configuration with either coefficient removed.
- **When:** Invoke the checkpoint-load validation hook.
- **Expect:** ValueError names the missing coefficient.
- **Why:** Missing provenance must not silently become an assumed zero penalty during resume.

### TT03h — test_lightning_csv_persists_separate_transport_components

This test aims to verify that Lightning writes each configured objective component to its CSV log.

Method: `TransportTrainingTests.test_lightning_csv_persists_separate_transport_components`.

- **Given:** Real LSNO and LFNO with active predictors, both coefficients positive and one train/validation batch.
- **When:** Fit one CPU epoch using CSVLogger and read its persisted metrics.
- **Expect:** Nonzero raw task, alignment and velocity columns for both stages, with total equal to their weighted sum within float32 rounding.
- **Why:** Mock log calls alone do not establish that Lightning aggregates and persists separately inspectable losses.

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

## test_pretraining_configuration.py

### PC01a — test_lagrangian_default_is_one_tenth_of_joint_epochs

This test aims to verify that load_experiment_config assigns additional transport epochs from the joint budget.

Method: `PretrainingConfigurationTests.test_lagrangian_default_is_one_tenth_of_joint_epochs`.

- **Given:** LSNO and LFNO each request 100 joint epochs without a pretraining section.
- **When:** Resolve each experiment configuration.
- **Expect:** pretraining.epochs is ten and trainer.max_epochs remains 100.
- **Why:** The warmup must add training time instead of silently consuming the joint-training budget.

### PC01b — test_default_epoch_count_rounds_down_with_minimum_one

This test aims to verify that load_experiment_config rounds the default warmup budget down with a minimum of one.

Method: `PretrainingConfigurationTests.test_default_epoch_count_rounds_down_with_minimum_one`.

- **Given:** LFNO joint budgets of one, nine, nineteen and twenty epochs.
- **When:** Resolve each request without an explicit pretraining budget.
- **Expect:** Pretraining budgets are one, one, one and two respectively.
- **Why:** Small experiments still need a warmup while fractional epochs cannot be executed.

### PC01c — test_nonlagrangian_default_disables_pretraining

This test aims to verify that load_experiment_config skips transport warmup for ordinary spectral models.

Method: `PretrainingConfigurationTests.test_nonlagrangian_default_disables_pretraining`.

- **Given:** FNO and SNO requests omit the pretraining section.
- **When:** Resolve each experiment.
- **Expect:** pretraining.epochs is zero.
- **Why:** Networks without a transport predictor cannot execute a transport-only stage.

### PC01d — test_explicit_epoch_count_overrides_default

This test aims to verify that load_experiment_config preserves a requested warmup length including zero.

Method: `PretrainingConfigurationTests.test_explicit_epoch_count_overrides_default`.

- **Given:** LSNO requests pretraining.epochs equal to zero or seven with 100 joint epochs.
- **When:** Resolve both configurations.
- **Expect:** Each explicit value remains unchanged.
- **Why:** Zero is an intentional ablation and a positive override must not be replaced by a default.

### PC01e — test_epoch_count_requires_a_python_integer

This test aims to verify that _pretraining_settings rejects noninteger warmup lengths.

Method: `PretrainingConfigurationTests.test_epoch_count_requires_a_python_integer`.

- **Given:** A resolved LFNO model and epochs true, false, 1.0, a numeric string, null or a NumPy integer.
- **When:** Resolve each pretraining section directly.
- **Expect:** TypeError names pretraining.epochs.
- **Why:** Coercion must not turn flags, fractions or external scalar types into training duration.

### PC01f — test_negative_epoch_count_is_rejected

This test aims to verify that load_experiment_config refuses a negative warmup duration.

Method: `PretrainingConfigurationTests.test_negative_epoch_count_is_rejected`.

- **Given:** An LFNO request declares pretraining.epochs=-1.
- **When:** Resolve the JSON request.
- **Expect:** ValueError names pretraining.epochs.
- **Why:** A negative duration must not silently disable a requested training stage.

### PC01g — test_positive_budget_requires_a_lagrangian_model

This test aims to verify that load_experiment_config refuses enabled transport warmup on FNO or SNO.

Method: `PretrainingConfigurationTests.test_positive_budget_requires_a_lagrangian_model`.

- **Given:** Either ordinary spectral family explicitly requests one pretraining epoch.
- **When:** Resolve its configuration.
- **Expect:** ValueError states that pretraining.epochs requires lsno or lfno.
- **Why:** Unsupported stages must fail before expensive generation or model allocation.

### PC01h — test_enabled_pretraining_requires_residual_mapping

This test aims to verify that load_experiment_config requires an explicit target-channel mapping for transport warmup.

Method: `PretrainingConfigurationTests.test_enabled_pretraining_requires_residual_mapping`.

- **Given:** LSNO or LFNO disables joint alignment and sets residual_channels to null.
- **When:** Resolve its default enabled pretraining stage.
- **Expect:** ValueError identifies pretraining.epochs and residual_channels.
- **Why:** The transport-only target cannot be inferred safely from history channel counts.

### PC01i — test_unknown_pretraining_keys_are_rejected

This test aims to verify that load_experiment_config rejects undeclared warmup settings.

Method: `PretrainingConfigurationTests.test_unknown_pretraining_keys_are_rejected`.

- **Given:** The pretraining object adds lr, loss, velocity_weight, optimizer or a misspelled epohs key.
- **When:** Resolve each otherwise valid LSNO request.
- **Expect:** ValueError names the unknown pretraining setting.
- **Why:** Learning rate, task loss and velocity weight must have one authoritative training declaration.

### PC01j — test_pretraining_section_requires_an_object

This test aims to verify that load_experiment_config rejects nonobject pretraining declarations.

Method: `PretrainingConfigurationTests.test_pretraining_section_requires_an_object`.

- **Given:** The pretraining section is null, a list, a number or a boolean.
- **When:** Resolve each JSON request.
- **Expect:** TypeError names the pretraining object contract.
- **Why:** A malformed section must not be silently interpreted as disabled or default pretraining.

### PC01k — test_pretraining_resolution_does_not_mutate_caller

This test aims to verify that _pretraining_settings owns its resolved epoch declaration.

Method: `PretrainingConfigurationTests.test_pretraining_resolution_does_not_mutate_caller`.

- **Given:** A caller-owned empty pretraining dictionary and a resolved LSNO request.
- **When:** Resolve the dictionary and then change the returned epoch count.
- **Expect:** The original caller dictionary remains empty.
- **Why:** Defaults for one benchmark model must not leak through shared configuration containers.

### PC01l — test_saved_config_preserves_explicit_pretraining_budget

This test aims to verify that saved_experiment_config retains the resolved warmup budget after relocation.

Method: `PretrainingConfigurationTests.test_saved_config_preserves_explicit_pretraining_budget`.

- **Given:** An LFNO request resolves seven pretraining epochs.
- **When:** Save its portable configuration into another directory and reload it.
- **Expect:** The pretraining section still contains exactly epochs seven.
- **Why:** Replaying an artifact must not substitute a future default training duration.

### PC01m — test_diffusion_example_has_a_complete_ten_frame_pair

This test aims to verify that the checked-in diffusion example consistently requests a ten-frame history.

Method: `PretrainingConfigurationTests.test_diffusion_example_has_a_complete_ten_frame_pair`.

- **Given:** The example declares a scalar generated trajectory and an FNO input shape.
- **When:** Resolve the example configuration and inspect its generation and model dimensions.
- **Expect:** History and input channels are ten, the target has one channel, and twelve frames leave two complete pairs per trajectory.
- **Why:** Changing a history default must not leave the runnable example with incompatible channels or no target frame.

### PC01n — test_unet_enhancements_keep_transport_pretraining_enabled

This test aims to verify that load_experiment_config retains transport warmup for U-Net enhanced Lagrangian models.

Method: `PretrainingConfigurationTests.test_unet_enhancements_keep_transport_pretraining_enabled`.

- **Given:** LSNO and LFNO each request either a u or iu enhancement and 100 joint epochs.
- **When:** Resolve each model request without an explicit pretraining section.
- **Expect:** All four models receive ten pretraining epochs.
- **Why:** Enhancing the correction core must not remove the separate transport predictor's warmup.

### PC01o — test_benchmark_resolves_pretraining_by_model_family

This test aims to verify that expand_benchmark resolves the declared warmup defaults for each model family.

Method: `PretrainingConfigurationTests.test_benchmark_resolves_pretraining_by_model_family`.

- **Given:** The checked-in benchmark has an empty pretraining section, four model families and 500 joint epochs.
- **When:** Expand its first scientific case without constructing models or data.
- **Expect:** Every LSNO/LFNO run has fifty pretraining epochs and every FNO/SNO run has zero.
- **Why:** A shared campaign setting must not apply an unsupported transport stage to ordinary spectral models.

## test_pretraining_module.py

### PTP01a — test_defaults_save_the_explicit_pretraining_recipe

This test aims to verify that TransportPretrainingModule records its default recipe.

Method: `PretrainingModuleTests.test_defaults_save_the_explicit_pretraining_recipe`.

- **Given:** A valid LSNO without optional adapter arguments.
- **When:** Construct TransportPretrainingModule and inspect its saved hyperparameters.
- **Expect:** loss='mse', lr=0.001 and velocity_weight=0.001, without a joint alignment coefficient.
- **Why:** A recorded default must unambiguously describe the stage that produced the predictor.

### PTP01b — test_pretraining_rejects_a_model_without_transport

This test aims to verify that transport pretraining requires a Lagrangian model.

Method: `PretrainingModuleTests.test_pretraining_rejects_a_model_without_transport`.

- **Given:** A plain FNO with trainable float32 parameters.
- **When:** Construct TransportPretrainingModule.
- **Expect:** ValueError requires LSNO or LFNO.
- **Why:** A correction-only model has no transport predictor to pretrain.

### PTP01c — test_pretraining_requires_explicit_selected_channels

This test aims to verify that pretraining requires a declared supervised input frame.

Method: `PretrainingModuleTests.test_pretraining_requires_explicit_selected_channels`.

- **Given:** LSNO or LFNO configured with residual_channels=None.
- **When:** Construct TransportPretrainingModule, even with zero velocity weight.
- **Expect:** ValueError identifies explicit residual_channels.
- **Why:** The stage must not guess which packed channels represent the latest field.

### PTP01d — test_pretraining_requires_a_trainable_predictor

This test aims to verify that pretraining rejects an entirely frozen predictor.

Method: `PretrainingModuleTests.test_pretraining_requires_a_trainable_predictor`.

- **Given:** An LSNO whose predictor parameters are frozen while its core remains trainable.
- **When:** Construct TransportPretrainingModule.
- **Expect:** ValueError names the trainable predictor requirement.
- **Why:** Trainable correction parameters cannot supply a learning path for this stage.

### PTP01e — test_construction_preserves_model_modes_and_gradient_flags

This test aims to verify that constructing the adapter preserves model training state.

Method: `PretrainingModuleTests.test_construction_preserves_model_modes_and_gradient_flags`.

- **Given:** An evaluation-mode model with one predictor parameter and its entire core frozen.
- **When:** Retain that model in TransportPretrainingModule.
- **Expect:** The same object, each module mode and every parameter requires_grad flag are unchanged.
- **Why:** The orchestration layer owns temporary stage freezing and must be able to restore the caller's state.

### PTP01f — test_numeric_settings_reject_nonreal_values

This test aims to verify that pretraining settings reject nonreal declarations.

Method: `PretrainingModuleTests.test_numeric_settings_reject_nonreal_values`.

- **Given:** Either lr or velocity_weight set to True, a string, None or a complex value.
- **When:** Construct the adapter.
- **Expect:** TypeError names the offending setting.
- **Why:** Numeric-looking values must not silently configure optimization through coercion.

### PTP01g — test_numeric_settings_reject_nonfinite_values

This test aims to verify that pretraining settings require finite numbers.

Method: `PretrainingModuleTests.test_numeric_settings_reject_nonfinite_values`.

- **Given:** Either lr or velocity_weight set to NaN or either infinity.
- **When:** Construct the adapter.
- **Expect:** ValueError names the setting and its finite requirement.
- **Why:** A nonfinite recipe cannot produce a valid optimizer step or weighted objective.

### PTP01h — test_learning_rate_must_be_positive

This test aims to verify that pretraining rejects nonpositive learning rates.

Method: `PretrainingModuleTests.test_learning_rate_must_be_positive`.

- **Given:** lr equal to zero or -0.001.
- **When:** Construct the adapter.
- **Expect:** ValueError requires positive lr.
- **Why:** A configured training stage must not silently perform no updates or reverse the optimizer direction.

### PTP01i — test_velocity_weight_cannot_be_negative

This test aims to verify that pretraining rejects a negative velocity coefficient.

Method: `PretrainingModuleTests.test_velocity_weight_cannot_be_negative`.

- **Given:** velocity_weight=-0.001.
- **When:** Construct the adapter.
- **Expect:** ValueError requires a nonnegative velocity_weight.
- **Why:** A negative value would reward larger transport velocities.

### PTP02a — test_field_coefficient_is_one_and_velocity_streams_are_summed

This test aims to verify that pretraining uses its explicit weighted objective.

Method: `PretrainingModuleTests.test_field_coefficient_is_one_and_velocity_streams_are_summed`.

- **Given:** Two scalar predictions equal to three, unit targets and two velocity streams containing values one through eight.
- **When:** Compute losses with velocity_weight=0.001.
- **Expect:** Alignment loss four, raw velocity penalty 51 and total 4.051 within 1e-6 float32 rounding.
- **Why:** Pretraining uses a field coefficient of one, not joint training's 0.2, and sums rather than averages stream penalties.

### PTP02b — test_pretraining_uses_the_selected_field_objective

This test aims to verify that pretraining honors the selected field-loss reduction.

Method: `PretrainingModuleTests.test_pretraining_uses_the_selected_field_objective`.

- **Given:** Predictions three and targets one with velocity regularization disabled.
- **When:** Select MSE, MAE or relative L2.
- **Expect:** Total losses four, two and two respectively.
- **Why:** Transport initialization must use the configured supervised objective instead of a hard-coded MSE.

### PTP02c — test_loss_gradients_include_both_enabled_terms

This test aims to verify that both pretraining terms retain the declared gradients.

Method: `PretrainingModuleTests.test_loss_gradients_include_both_enabled_terms`.

- **Given:** Leaf predictions three, unit targets and leaf velocities one through eight with coefficient 0.001.
- **When:** Backpropagate the total objective.
- **Expect:** Each prediction derivative is two; each velocity derivative equals 0.0005 times its value within float32 rounding.
- **Why:** Correct scalar logs alone would not reveal accidentally detached penalties or wrong stream normalization during learning.

### PTP02d — test_zero_weight_skips_velocity_diagnostics

This test aims to verify that zero velocity weight avoids reading velocity diagnostics.

Method: `PretrainingModuleTests.test_zero_weight_skips_velocity_diagnostics`.

- **Given:** A transport response with no velocities entry and velocity_weight=0.
- **When:** Compute the pretraining losses.
- **Expect:** The total is the exact alignment tensor and the raw velocity penalty is zero.
- **Why:** Disabled terms must not create unnecessary numerical failures or suggest a measured diagnostic.

### PTP02e — test_pretraining_never_calls_the_complete_model_forward

This test aims to verify that pretraining bypasses joint prediction and correction.

Method: `PretrainingModuleTests.test_pretraining_never_calls_the_complete_model_forward`.

- **Given:** LSNO and LFNO whose complete forward and correction forward deliberately raise AssertionError.
- **When:** Evaluate _loss_terms on real ten-frame histories.
- **Expect:** A finite loss without either poisoned method being called.
- **Why:** Pretraining must not spend work on a discarded correction or update that network's buffers.

### PTP02f — test_training_step_evaluates_transport_once

This test aims to verify that each pretraining step computes one transport prediction.

Method: `PretrainingModuleTests.test_training_step_evaluates_transport_once`.

- **Given:** A counted transport method returning controlled predictions and velocities.
- **When:** Run training_step with logging replaced by a recorder.
- **Expect:** Exactly one transport call with the batch inputs.
- **Why:** Separate component logging must not duplicate the expensive flow computation.

### PTP02g — test_training_logs_raw_components_and_weighted_total_separately

This test aims to verify that pretraining logs separate sample-weighted loss components.

Method: `PretrainingModuleTests.test_training_logs_raw_components_and_weighted_total_separately`.

- **Given:** Two examples with alignment four, raw velocity 51 and coefficient 0.001.
- **When:** Capture calls to log during training_step.
- **Expect:** Only train_loss=4.051, train_alignment_loss=4 and train_velocity_penalty=51, all epoch-only, synchronized and weighted by batch_size=2.
- **Why:** Auditing coefficients and unequal final batches requires raw terms and an explicitly weighted total.

### PTP02h — test_total_rejects_float32_overflow

This test aims to verify that pretraining rejects an unrepresentable total loss.

Method: `PretrainingModuleTests.test_total_rejects_float32_overflow`.

- **Given:** Finite predictions and velocities with velocity_weight=1e38.
- **When:** Combine the field loss with raw velocity penalty 51.
- **Expect:** ValueError identifies nonfinite pretraining loss.
- **Why:** A finite configuration and finite components do not guarantee a finite float32 weighted sum.

### PTP02i — test_forward_returns_the_transport_prediction

This test aims to verify that pretraining forward returns only selected transported fields.

Method: `PretrainingModuleTests.test_forward_returns_the_transport_prediction`.

- **Given:** A transport method returning a known prediction and auxiliary dictionary.
- **When:** Call the adapter directly on input fields.
- **Expect:** The exact prediction tensor, with one transport call and no auxiliary tuple.
- **Why:** Forward inference for this stage must expose the trained transport output rather than joint correction.

### PTP02j — test_training_rejects_malformed_batch_pairs_before_transport

This test aims to verify that pretraining validates the explicit batch-pair structure.

Method: `PretrainingModuleTests.test_training_rejects_malformed_batch_pairs_before_transport`.

- **Given:** A bare tensor, a one-item tuple or a three-item tuple instead of an input/target pair.
- **When:** Call training_step with the transport method deliberately poisoned.
- **Expect:** ValueError identifies the batch pair before any model computation.
- **Why:** The pretraining path must retain supervised training's data-contract guard.

### PTP03a — test_optimizer_contains_only_predictor_parameters

This test aims to verify that pretraining Adam owns only transport predictor parameters.

Method: `PretrainingModuleTests.test_optimizer_contains_only_predictor_parameters`.

- **Given:** LSNO and LFNO with trainable predictor and correction parameters.
- **When:** Call configure_optimizers.
- **Expect:** Optimizer parameter identities exactly equal predictor parameter identities and exclude every core parameter.
- **Why:** Parameter selection must protect the correction core even before distributed orchestration freezes it.

### PTP03b — test_optimizer_uses_fixed_rate_adam_without_weight_decay

This test aims to verify that pretraining follows its fixed-rate Adam recipe.

Method: `PretrainingModuleTests.test_optimizer_uses_fixed_rate_adam_without_weight_decay`.

- **Given:** lr=0.004 and a valid transport model.
- **When:** Call configure_optimizers.
- **Expect:** An Adam optimizer directly, with lr=0.004, weight_decay=0 and no returned scheduler.
- **Why:** Joint AdamW or scheduling settings must not silently change the transport initialization recipe.

### PTP03c — test_setup_rejects_non_float32_trainer_precision

This test aims to verify that pretraining requires true float32 Lightning precision.

Method: `PretrainingModuleTests.test_setup_rejects_non_float32_trainer_precision`.

- **Given:** Attached trainer declarations for mixed float16 or true float64.
- **When:** Run setup('fit').
- **Expect:** ValueError requires precision='32-true'.
- **Why:** The model's FFT and transport contracts have not authorized mixed or float64 execution.

### PTP03d — test_epoch_start_logs_the_actual_optimizer_rate

This test aims to verify that pretraining records the optimizer's current learning rate.

Method: `PretrainingModuleTests.test_epoch_start_logs_the_actual_optimizer_rate`.

- **Given:** An attached optimizer whose actual learning rate is 0.004.
- **When:** Run on_train_epoch_start with log captured.
- **Expect:** lr=0.004 logged per epoch with distributed synchronization.
- **Why:** Saved metrics must show the optimization rate actually used by the stage.

### PTP04a — test_checkpoint_records_the_pretraining_stage_and_recipe

This test aims to verify that pretraining checkpoints identify their stage and recipe.

Method: `PretrainingModuleTests.test_checkpoint_records_the_pretraining_stage_and_recipe`.

- **Given:** Relative-L2 pretraining with lr=0.004 and velocity_weight=0.002.
- **When:** Run on_save_checkpoint on an empty dictionary.
- **Expect:** stage='transport_pretraining' and version-one loss, lr and velocity_weight metadata.
- **Why:** A transport initialization checkpoint must not be mistaken for a completed joint-training model.

### PTP04b — test_checkpoint_rejects_another_or_missing_stage

This test aims to verify that pretraining resume rejects other checkpoint stages.

Method: `PretrainingModuleTests.test_checkpoint_rejects_another_or_missing_stage`.

- **Given:** Checkpoints with matching recipe but stage='joint' or no stage.
- **When:** Run on_load_checkpoint.
- **Expect:** ValueError requires stage='transport_pretraining'.
- **Why:** Optimizer state from joint training cannot resume a predictor-only stage.

### PTP04c — test_checkpoint_rejects_missing_configuration

This test aims to verify that pretraining resume requires explicit recipe metadata.

Method: `PretrainingModuleTests.test_checkpoint_rejects_missing_configuration`.

- **Given:** A transport-pretraining checkpoint whose configuration is absent or a list.
- **When:** Run on_load_checkpoint.
- **Expect:** ValueError requires a pretraining_configuration dictionary.
- **Why:** Resume must not infer an unknown loss or optimizer recipe from defaults.

### PTP04d — test_checkpoint_rejects_unsupported_configuration_versions

This test aims to verify that pretraining resume requires integer schema version one.

Method: `PretrainingModuleTests.test_checkpoint_rejects_unsupported_configuration_versions`.

- **Given:** Matching checkpoints with version missing, True, 1.0 or two.
- **When:** Run on_load_checkpoint.
- **Expect:** ValueError names version one.
- **Why:** Similar-looking values must not bypass the explicit checkpoint schema contract.

### PTP04e — test_checkpoint_rejects_changed_or_missing_recipe_settings

This test aims to verify that pretraining resume rejects a changed recipe.

Method: `PretrainingModuleTests.test_checkpoint_rejects_changed_or_missing_recipe_settings`.

- **Given:** A checkpoint with loss, lr or velocity_weight changed or removed.
- **When:** Run on_load_checkpoint on the original configured adapter.
- **Expect:** ValueError names the mismatched setting.
- **Why:** Continuing Adam state under a different objective or rate must be an explicit new stage.

### PTP04f — test_matching_checkpoint_recipe_can_be_loaded

This test aims to verify that an identical pretraining recipe is accepted on resume.

Method: `PretrainingModuleTests.test_matching_checkpoint_recipe_can_be_loaded`.

- **Given:** A checkpoint produced by an adapter and a new adapter with identical settings.
- **When:** Run the replacement adapter's on_load_checkpoint hook.
- **Expect:** No error and no mutation of checkpoint metadata.
- **Why:** Strict mismatch checks must still permit an intentional continuation of the same stage.

### PTP05a — test_real_cpu_training_saves_separate_loss_columns

This test aims to verify that actual Lightning pretraining writes separate component metrics.

Method: `PretrainingModuleTests.test_real_cpu_training_saves_separate_loss_columns`.

- **Given:** A real LFNO, two ten-frame training histories, and a CPU Trainer with CSVLogger and no validation loader.
- **When:** Fit one epoch over the supplied training loader.
- **Expect:** CSV contains lr and the three finite train loss columns, with total equal to alignment plus 0.001 times velocity within 1e-6.
- **Why:** Mocked log calls alone do not establish that saved experiment metrics expose the intended objective.

## test_pretraining_run.py

### PR01a — test_pretraining_pairs_only_use_saved_training_memberships

This test aims to verify that pretraining slices only the selected fold's training trajectories.

Method: `PretrainingRunTests.test_pretraining_pairs_only_use_saved_training_memberships`.

- **Given:** Six twelve-frame trajectories split into two train, two validation and two test records.
- **When:** Run LSNO and LFNO with ten-frame histories and inspect the first stage's actual pair construction.
- **Expect:** Only the train role exists, all pair identities belong to its saved records, and none belongs to validation or test.
- **Why:** Transport warm-up must not give the learned predictor access to held-out training windows.

### PR01b — test_pretraining_visits_every_valid_history_window

This test aims to verify that pretraining includes every consecutive ten-frame input and next-frame target.

Method: `PretrainingRunTests.test_pretraining_visits_every_valid_history_window`.

- **Given:** Two training trajectories each contain twelve saved frames.
- **When:** Inspect the pretraining dataset's source-frame manifest.
- **Expect:** Each trajectory supplies inputs zero through nine targeting ten and inputs one through ten targeting eleven.
- **Why:** A fixed history length must not become one fixed window position or omit later valid observations.

### PR01c — test_two_stages_generate_the_scientific_preparation_once

This test aims to verify that a two-stage run creates the Datum preparation only once.

Method: `PretrainingRunTests.test_two_stages_generate_the_scientific_preparation_once`.

- **Given:** Missing source and output directories for an LSNO or LFNO experiment.
- **When:** Complete two transport epochs followed by one joint epoch.
- **Expect:** The real prepare_generated function is called exactly once per experiment.
- **Why:** Starting a second Trainer must not reserve or regenerate an already prepared experiment.

### PR01d — test_pretraining_leaves_all_correction_parameters_unchanged

This test aims to verify that transport pretraining leaves the correction core's parameter values untouched.

Method: `PretrainingRunTests.test_pretraining_leaves_all_correction_parameters_unchanged`.

- **Given:** Independently initialized LSNO and LFNO models with the same configured seed as their runs.
- **When:** Compare every core parameter to the saved checkpoint after two pretraining epochs.
- **Expect:** All core parameter tensors are exactly equal to their initial values.
- **Why:** A transport-only objective must not silently optimize or regularize the correction network.

### PR01e — test_pretraining_updates_the_transport_predictor

This test aims to verify that transport pretraining performs a real predictor update.

Method: `PretrainingRunTests.test_pretraining_updates_the_transport_predictor`.

- **Given:** LSNO and LFNO predictors initialized independently using the run's seed.
- **When:** Compare predictor parameters with their two-epoch pretraining checkpoints.
- **Expect:** At least one predictor parameter changes in each family.
- **Why:** Saved stage artifacts alone would not establish that the alignment objective trains transport.

### PR01f — test_joint_training_reenables_correction_updates

This test aims to verify that the joint stage trains the correction core after transport warm-up.

Method: `PretrainingRunTests.test_joint_training_reenables_correction_updates`.

- **Given:** Completed LSNO and LFNO transport checkpoints with untouched core parameters.
- **When:** Compare those parameters with the subsequent joint-stage checkpoints.
- **Expect:** At least one correction parameter changes during joint training.
- **Why:** A pretraining freeze must not accidentally disable the correction network for the full experiment.

### PR01g — test_joint_optimizer_has_fresh_step_counters

This test aims to verify that joint training starts a fresh optimizer after pretraining.

Method: `PretrainingRunTests.test_joint_optimizer_has_fresh_step_counters`.

- **Given:** Four training windows, batch size two, two pretraining epochs and one joint epoch.
- **When:** Read Adam-family step counters from the stage checkpoints.
- **Expect:** All pretraining states count four updates while all joint states count two updates.
- **Why:** Reusing transport optimizer moments or counters would change the requested joint-training recipe.

### PR01h — test_pretraining_metrics_contain_no_validation_scores

This test aims to verify that transport pretraining records training metrics without validation selection.

Method: `PretrainingRunTests.test_pretraining_metrics_contain_no_validation_scores`.

- **Given:** A completed two-epoch transport stage with its own CSVLogger output.
- **When:** Read the stage's actual CSV rows.
- **Expect:** Two finite training losses and no column whose name begins with val_.
- **Why:** The warm-up stage must not inspect validation losses to select its checkpoint or stop early.

### PR01i — test_joint_setup_adds_validation_without_test_pairs

This test aims to verify that joint training loads validation pairs only after transport pretraining finishes.

Method: `PretrainingRunTests.test_joint_setup_adds_validation_without_test_pairs`.

- **Given:** A two-stage run whose pair-construction calls are recorded.
- **When:** Inspect the role sets produced by pretraining and joint setup.
- **Expect:** Pretraining requests train alone; joint setup requests train then val separately, with no test dataset.
- **Why:** Both stage boundaries and final held-out exclusion must remain explicit in the data pipeline.

### PR01j — test_completed_staged_run_cannot_be_overwritten

This test aims to verify that run_training refuses a new launch into a completed two-stage experiment.

Method: `PretrainingRunTests.test_completed_staged_run_cannot_be_overwritten`.

- **Given:** A completed LSNO experiment and snapshots of every saved artifact.
- **When:** Invoke its original input configuration again.
- **Expect:** FileExistsError and exactly unchanged artifact bytes.
- **Why:** Reentrant data preparation inside one fit must not permit an unrelated rerun to overwrite prior stages.

### PR01k — test_zero_pretraining_epochs_skip_stage_artifacts

This test aims to verify that epochs zero disables transport pretraining for a Lagrangian model.

Method: `PretrainingRunTests.test_zero_pretraining_epochs_skip_stage_artifacts`.

- **Given:** An LSNO experiment with pretraining.epochs set explicitly to zero.
- **When:** Run its one-epoch joint fit.
- **Expect:** The joint result completes with two updates and no pretraining directory is created.
- **Why:** The no-pretraining ablation must avoid hidden warm-up work while retaining ordinary joint training.

### PR01l — test_completed_result_links_the_separate_pretraining_result

This test aims to verify that the final experiment result identifies its completed transport stage.

Method: `PretrainingRunTests.test_completed_result_links_the_separate_pretraining_result`.

- **Given:** LSNO and LFNO runs with two pretraining epochs followed by joint training.
- **When:** Resolve the pretraining result named by each final result.json.
- **Expect:** The relative path is pretraining/result.json and its result records completed status, two epochs and four updates.
- **Why:** Evaluation consumers must be able to distinguish a warm-started model from a joint-only experiment.

### PR02a — test_benchmark_pretraining_uses_the_shared_saved_train_role

This test aims to verify that a benchmark worker pretrains from its shared preparation's training role.

Method: `SharedPretrainingRunTests.test_benchmark_pretraining_uses_the_shared_saved_train_role`.

- **Given:** One LFNO benchmark run with ten-frame histories, twelve-frame trajectories and two pretraining epochs.
- **When:** Prepare the case once and fit its published worker configuration.
- **Expect:** Pretraining lineage contains only saved training records from the shared preparation.
- **Why:** The benchmark's separate reservation path must preserve the same training-only boundary as standalone experiments.

### PR02b — test_benchmark_stages_preserve_shared_scientific_files

This test aims to verify that benchmark pretraining and joint fitting do not modify shared scientific artifacts.

Method: `SharedPretrainingRunTests.test_benchmark_stages_preserve_shared_scientific_files`.

- **Given:** Saved NumPy trajectories, split memberships and preparation metadata before a two-stage worker fit.
- **When:** Compare the scientific artifacts' bytes after fitting completes.
- **Expect:** Every recorded scientific file has exactly its original bytes.
- **Why:** Model stages sharing one problem must not rewrite data or generate different memberships.

### PR02c — test_benchmark_worker_completes_both_stages

This test aims to verify that a published benchmark worker completes transport and joint stages.

Method: `SharedPretrainingRunTests.test_benchmark_worker_completes_both_stages`.

- **Given:** One LFNO worker with four training windows, two warm-up epochs and one joint epoch.
- **When:** Read its separately published stage results.
- **Expect:** Both results have completed status, with four pretraining updates and two joint updates.
- **Why:** Benchmark execution must run the configured warm-up rather than merely preserve its settings.

### PR04a — test_failed_pretraining_restores_each_core_trainability_flag

This test aims to verify that a failed transport fit restores every correction parameter's original trainability.

Method: `PretrainingFailureTests.test_failed_pretraining_restores_each_core_trainability_flag`.

- **Given:** A core with alternating frozen and trainable parameters and a Trainer deliberately failing in fit.
- **When:** Call _fit_pretraining and allow the intentional RuntimeError to propagate.
- **Expect:** All original requires_grad flags are restored exactly.
- **Why:** Failed warm-up must not leave the caller's model silently frozen or unfreeze parameters it had deliberately disabled.

### PR04b — test_failed_pretraining_restores_requested_data_roles

This test aims to verify that a failed transport fit restores the data module's original role selection.

Method: `PretrainingFailureTests.test_failed_pretraining_restores_requested_data_roles`.

- **Given:** A data module configured for train and validation roles and a Trainer deliberately failing in fit.
- **When:** Call _fit_pretraining and allow the intentional RuntimeError to propagate.
- **Expect:** The data roles return to train and val.
- **Why:** A temporary train-only stage must not leave later use of the data module missing validation.

### PR03a — test_distributed_stages_prepare_data_once_on_global_rank_zero

This test aims to verify that both distributed stages share one rank-zero preparation.

Method: `DistributedPretrainingRunTests.test_distributed_stages_prepare_data_once_on_global_rank_zero`.

- **Given:** Two CPU ranks started either by Lightning's explicit launcher or by torchrun.
- **When:** Complete LFNO transport pretraining and joint training through the actual experiment CLI.
- **Expect:** Each launch records exactly one preparation call from distributed global rank zero.
- **Why:** Reentering the CLI for workers or starting a second Trainer must not regenerate shared data.

### PR03b — test_distributed_pretraining_and_joint_stages_complete_separately

This test aims to verify that both launcher paths finish two independent distributed training stages.

Method: `DistributedPretrainingRunTests.test_distributed_pretraining_and_joint_stages_complete_separately`.

- **Given:** Four global training pairs, batch size two per rank, two pretraining epochs and one joint epoch.
- **When:** Read both stage results after the CLI exits.
- **Expect:** Both stages complete, pretraining uses world size two and two updates, and joint training uses one fresh update.
- **Why:** A second Trainer must retain distributed execution without repeating warm-up or inheriting its step count.

### PR03c — test_distributed_joint_updates_keep_model_replicas_equal

This test aims to verify that model replicas remain synchronized after pretraining and joint optimization.

Method: `DistributedPretrainingRunTests.test_distributed_joint_updates_keep_model_replicas_equal`.

- **Given:** Two CPU ranks process different training shards under either supported launcher.
- **When:** Compare digests of every final model parameter recorded by actual joint-training callbacks.
- **Expect:** Rank zero and rank one report equal parameter digests and world size two.
- **Why:** A successful second-stage launch would not alone establish that all predictor and core updates remain synchronized.

## test_transport_model.py

### PTM01a — test_transport_equals_the_complete_models_transport_branch

This test aims to verify that transport uses the same maps as the full model.

Method: `TransportModelTests.test_transport_equals_the_complete_models_transport_branch`.

- **Given:** LSNO and LFNO with activated predictors and channel mapping (2,0).
- **When:** Compare transport(x) with diagnostics from model(x, return_aux=True).
- **Expect:** Exact equality of velocities, displacement, grid and warped fields; the prediction equals warped channels (2,0).
- **Why:** Pretraining must optimize the same transport operation later used during joint training.

### PTM01b — test_transport_does_not_evaluate_the_correction_core

This test aims to verify that transport bypasses correction computation.

Method: `TransportModelTests.test_transport_does_not_evaluate_the_correction_core`.

- **Given:** LSNO and LFNO whose core.forward raises an intentional AssertionError.
- **When:** Call transport on finite fields.
- **Expect:** A finite prediction without invoking the poisoned core.
- **Why:** Discarding a computed correction would waste work and could update core buffers during pretraining.

### PTM01c — test_transport_prediction_backpropagates_into_the_predictor

This test aims to verify that transport predictions can train the predictor.

Method: `TransportModelTests.test_transport_prediction_backpropagates_into_the_predictor`.

- **Given:** Fresh LSNO and LFNO models with nonconstant fields and nonzero scale.
- **When:** Backpropagate a spatially weighted mean of transport(x)'s prediction.
- **Expect:** Finite, nonzero gradients on the predictor's final projection weights.
- **Why:** A detached transport prediction would prevent the proposed pretraining stage from learning.

### PTM01d — test_transport_step_leaves_correction_parameters_and_buffers_unchanged

This test aims to verify that a transport-only optimizer step leaves the core unchanged.

Method: `TransportModelTests.test_transport_step_leaves_correction_parameters_and_buffers_unchanged`.

- **Given:** Training-mode LSNO and LFNO with a copied core state and Adam over predictor parameters only.
- **When:** Backpropagate transport prediction error and update the predictor.
- **Expect:** Every core parameter and buffer retains its exact saved value, and core gradients remain absent.
- **Why:** Pretraining must not accidentally initialize or update the correction network through optimization or forward side effects.

### PTM01e — test_ten_frame_history_selects_only_the_declared_latest_frame

This test aims to verify that transport returns the declared frame from a ten-frame history.

Method: `TransportModelTests.test_ten_frame_history_selects_only_the_declared_latest_frame`.

- **Given:** LSNO and LFNO with ten distinct scalar history channels and residual_channels=(9,).
- **When:** Transport the fields using each model's zero-initialized predictor.
- **Expect:** One output channel equal to input channel nine within 3e-6 interpolation roundoff.
- **Why:** History provides context for velocity prediction, but pretraining compares the latest warped frame with the next target.

### PTM01f — test_transport_predictor_receives_every_history_channel

This test aims to verify that transport passes the complete history into its predictor.

Method: `TransportModelTests.test_transport_predictor_receives_every_history_channel`.

- **Given:** Ten-channel LSNO and LFNO models that return only residual channel nine.
- **When:** Capture the predictor input during transport(x).
- **Expect:** The captured field exactly equals all ten original channels.
- **Why:** Selecting the supervised frame must not discard older frames before estimating motion.

### PTM01g — test_transport_requires_an_explicit_output_channel_mapping

This test aims to verify that transport rejects an absent residual-channel mapping.

Method: `TransportModelTests.test_transport_requires_an_explicit_output_channel_mapping`.

- **Given:** LSNO and LFNO with residual_channels=None.
- **When:** Call transport on valid input fields.
- **Expect:** ValueError names the required explicit residual_channels.
- **Why:** Guessing the latest channels would hide an undeclared history or variable layout.

### PTM01h — test_transport_rejects_incorrect_input_channel_counts

This test aims to verify that transport preserves the model's input-channel guard.

Method: `TransportModelTests.test_transport_rejects_incorrect_input_channel_counts`.

- **Given:** Models configured for three channels and fields with two or four.
- **When:** Call transport.
- **Expect:** ValueError requires exactly three input channels.
- **Why:** A wrong history length must fail before the predictor interprets the data.

### PTM01i — test_transport_rejects_a_coarser_spatial_grid

This test aims to verify that transport rejects input grids coarser than its reference.

Method: `TransportModelTests.test_transport_rejects_a_coarser_spatial_grid`.

- **Given:** Models configured for an 8 by 10 grid and an 8 by 8 input.
- **When:** Call transport.
- **Expect:** ValueError identifies a grid coarser than the reference size.
- **Why:** The supported transfer rule permits the reference or finer grids, not missing reference frequencies.

### PTM01j — test_transport_rejects_float64_model_inputs

This test aims to verify that transport preserves the model's float32 contract.

Method: `TransportModelTests.test_transport_rejects_float64_model_inputs`.

- **Given:** LSNO and LFNO with a correctly shaped float64 field.
- **When:** Call transport.
- **Expect:** TypeError requires float32 input.
- **Why:** The shared float32 neural operator must not silently convert precision during pretraining.

### PTM01k — test_transport_rejects_nonfinite_inputs

This test aims to verify that transport rejects nonfinite input fields before prediction.

Method: `TransportModelTests.test_transport_rejects_nonfinite_inputs`.

- **Given:** Correctly shaped fields containing NaN or either infinity.
- **When:** Call LSNO.transport or LFNO.transport.
- **Expect:** ValueError states that x values must be finite.
- **Why:** A malformed training history must not propagate through flow integration.

### PTM01l — test_transport_does_not_mutate_input_values

This test aims to verify that transport leaves the caller's input values unchanged.

Method: `TransportModelTests.test_transport_does_not_mutate_input_values`.

- **Given:** Activated LSNO and LFNO predictors and a saved copy of each input.
- **When:** Compute transport and backpropagate its squared output mean.
- **Expect:** Input values exactly equal the saved copy.
- **Why:** Reused trajectory windows must not be changed by a previous training step.

### PTM01m — test_transport_does_not_consume_random_numbers

This test aims to verify that transport does not advance the PyTorch random stream.

Method: `TransportModelTests.test_transport_does_not_consume_random_numbers`.

- **Given:** Constructed LSNO and LFNO models and saved CPU RNG state.
- **When:** Call transport on deterministic input fields.
- **Expect:** The CPU RNG state remains exactly unchanged.
- **Why:** Adding pretraining inference must not perturb later reproducible shuffling through hidden sampling.

## test_step_scheduler.py

### ST01a — test_step_gamma_default_is_explicit

This test aims to verify that optimizer_config records gamma=0.5 when omitted.

Method: `StepConfigurationTests.test_step_gamma_default_is_explicit`.

- **Given:** A step scheduler with step_size=20 and no gamma.
- **When:** Resolve the optimizer settings.
- **Expect:** The scheduler contains name='step', step_size=20 and gamma=0.5.
- **Why:** Saved runs must record the multiplier even when callers use its default.

### ST01b — test_step_period_must_be_explicit

This test aims to verify that optimizer_config rejects a missing step_size.

Method: `StepConfigurationTests.test_step_period_must_be_explicit`.

- **Given:** A step scheduler without a period.
- **When:** Resolve the optimizer settings.
- **Expect:** ValueError naming step_size.
- **Why:** The optimizer API has no epoch budget from which to infer a period.

### ST01c — test_step_period_requires_integer

This test aims to verify that optimizer_config rejects noninteger step periods.

Method: `StepConfigurationTests.test_step_period_requires_integer`.

- **Given:** step_size is True, 2.0, '2' or None.
- **When:** Resolve each step scheduler.
- **Expect:** TypeError naming step_size.
- **Why:** Epoch counts must not depend on implicit type conversion.

### ST01d — test_step_period_requires_positive_value

This test aims to verify that optimizer_config rejects zero or negative periods.

Method: `StepConfigurationTests.test_step_period_requires_positive_value`.

- **Given:** step_size is zero or minus one.
- **When:** Resolve each step scheduler.
- **Expect:** ValueError naming step_size.
- **Why:** A reduction interval must count at least one completed epoch.

### ST01e — test_step_gamma_requires_real_number

This test aims to verify that optimizer_config rejects ambiguous gamma types.

Method: `StepConfigurationTests.test_step_gamma_requires_real_number`.

- **Given:** gamma is True, '0.5', None or a complex number.
- **When:** Resolve each step scheduler.
- **Expect:** TypeError naming gamma.
- **Why:** The learning-rate multiplier must be an explicit real number.

### ST01f — test_step_gamma_requires_finite_reduction

This test aims to verify that optimizer_config limits gamma to finite values between zero and one.

Method: `StepConfigurationTests.test_step_gamma_requires_finite_reduction`.

- **Given:** gamma is zero, negative, one, above one, NaN or infinity.
- **When:** Resolve each step scheduler.
- **Expect:** ValueError naming gamma.
- **Why:** This scheduler is a decay policy and must not zero or increase the rate.

### ST01g — test_step_rejects_plateau_options

This test aims to verify that optimizer_config rejects plateau keys in a step policy.

Method: `StepConfigurationTests.test_step_rejects_plateau_options`.

- **Given:** A step scheduler also declares patience=3, factor=0.5 or min_lr=0.
- **When:** Resolve each declaration.
- **Expect:** ValueError naming the unsupported key.
- **Why:** A mixed policy must not silently ignore settings belonging to another scheduler.

### ST01h — test_resolved_step_settings_own_caller_data

This test aims to verify that optimizer_config owns the nested step settings.

Method: `StepConfigurationTests.test_resolved_step_settings_own_caller_data`.

- **Given:** A caller dictionary containing step_size=2 and gamma=0.5.
- **When:** Resolve it, then change the caller's nested step_size to nine.
- **Expect:** Resolution leaves the caller unchanged and the result retains period two.
- **Why:** Reusing configuration dictionaries must not alter a previously configured run.

### ST01i — test_configure_optimizer_builds_epoch_step_scheduler

This test aims to verify that configure_optimizer selects PyTorch StepLR at epoch frequency.

Method: `StepConfigurationTests.test_configure_optimizer_builds_epoch_step_scheduler`.

- **Given:** A linear model and an explicit step scheduler with period two.
- **When:** Build its Lightning optimizer declaration.
- **Expect:** StepLR is selected with interval='epoch', frequency=1 and no monitored metric.
- **Why:** The same period interpreted as batches or validation observations changes the training recipe.

### ST01j — test_json_loading_preserves_explicit_step_settings

This test aims to verify that load_experiment_config retains the requested step policy.

Method: `StepConfigurationTests.test_json_loading_preserves_explicit_step_settings`.

- **Given:** An FNO JSON request with step_size=7 and gamma=0.25.
- **When:** Load and resolve the experiment configuration.
- **Expect:** The training optimizer contains those exact scheduler settings.
- **Why:** The file-based workflow must configure the same numerical policy as the Python API.

### ST01k — test_benchmark_expansion_preserves_step_policy

This test aims to verify that benchmark expansion copies the step policy to every run.

Method: `StepConfigurationTests.test_benchmark_expansion_preserves_step_policy`.

- **Given:** One diffusion case with two input-history lengths and a period-seven scheduler.
- **When:** Expand its JSON benchmark without generating data.
- **Expect:** Both resolved run configurations retain step_size=7 and gamma=0.25.
- **Why:** Campaign expansion must not drop the common learning-rate recipe.

### ST01l — test_all_problems_example_preserves_five_learning_rate_intervals

This test aims to verify that the campaign retains five learning-rate intervals across its epoch budget.

Method: `StepConfigurationTests.test_all_problems_example_preserves_five_learning_rate_intervals`.

- **Given:** The checked-in all_problems.json configuration.
- **When:** Read its joint epoch budget and optimizer policy.
- **Expect:** Five hundred joint epochs and a step scheduler with step_size=100 and gamma=0.5.
- **Why:** The runnable campaign must select the documented five-interval decay recipe explicitly.

### ST02a — test_step_rate_changes_after_completed_epoch_period

This test aims to verify that OperatorModule uses the initial rate for the first complete period.

Method: `StepTrainingTests.test_step_rate_changes_after_completed_epoch_period`.

- **Given:** Initial learning rate 0.1, step_size=2 and gamma=0.5.
- **When:** Fit five epochs with a real CPU Lightning Trainer.
- **Expect:** Epoch-start rates are exactly [0.1, 0.1, 0.05, 0.05, 0.025].
- **Why:** Advancing before epoch zero or after individual batches introduces an off-by-one decay.

### ST02b — test_step_schedule_does_not_require_validation_loss

This test aims to verify that OperatorModule runs StepLR without a validation loader.

Method: `StepTrainingTests.test_step_schedule_does_not_require_validation_loss`.

- **Given:** A train-only fit with period two and no val_loss observation.
- **When:** Complete five epochs.
- **Expect:** The fit succeeds with rates [0.1, 0.1, 0.05, 0.05, 0.025].
- **Why:** An epoch-count policy must not inherit the validation dependency of plateau scheduling.

### ST02c — test_accumulation_does_not_change_epoch_decay_period

This test aims to verify that gradient accumulation does not change StepLR's epoch clock.

Method: `StepTrainingTests.test_accumulation_does_not_change_epoch_decay_period`.

- **Given:** Four batches per epoch accumulated in groups of two, with period two.
- **When:** Complete five CPU training epochs.
- **Expect:** Rates are [0.1, 0.1, 0.05, 0.05, 0.025] despite two updates per epoch.
- **Why:** The decay period counts completed epochs rather than optimizer updates or batches.

### ST02d — test_resume_from_validation_checkpoint_matches_full_fit

This test aims to verify that StepLR resumes exactly from validation-end checkpoints.

Method: `StepTrainingTests.test_resume_from_validation_checkpoint_matches_full_fit`.

- **Given:** A period-two fit checkpointed at validation end after two epochs.
- **When:** Resume through epoch five and compare with five uninterrupted epochs.
- **Expect:** Rates, final model weights, optimizer state, scheduler state and global step match exactly.
- **Why:** Replaying a validation metric into StepLR would corrupt its completed-epoch count.

### ST02e — test_resume_from_train_epoch_checkpoint_matches_full_fit

This test aims to verify that StepLR resumes exactly from train-epoch-end checkpoints.

Method: `StepTrainingTests.test_resume_from_train_epoch_checkpoint_matches_full_fit`.

- **Given:** A period-two fit checkpointed after its second training epoch.
- **When:** Resume through epoch five and compare with five uninterrupted epochs.
- **Expect:** Rates, final model weights, optimizer state, scheduler state and global step match exactly.
- **Why:** A completed scheduler update must neither be lost nor repeated during continuation.

### ST02f — test_train_only_resume_matches_full_fit

This test aims to verify that train-only StepLR checkpoint continuation needs no validation metric.

Method: `StepTrainingTests.test_train_only_resume_matches_full_fit`.

- **Given:** A train-only period-two run saved after two epochs.
- **When:** Resume through epoch five and compare with five uninterrupted train-only epochs.
- **Expect:** Rates, model weights, optimizer state, scheduler state and global step match exactly.
- **Why:** Scheduler restoration must remain independent of a val_loss key that was never produced.

### ST02g — test_checkpoint_rejects_changed_step_period

This test aims to verify that checkpoint loading rejects a changed StepLR period.

Method: `StepTrainingTests.test_checkpoint_rejects_changed_step_period`.

- **Given:** A saved training configuration using step_size=2 and a module requesting three.
- **When:** Load the saved configuration into that module.
- **Expect:** ValueError naming optimizer configuration.
- **Why:** Continuing under a different decay timetable must not be mistaken for exact resume.

### ST02h — test_pretraining_does_not_advance_joint_step_schedule

This test aims to verify that transport epochs do not consume joint StepLR epochs.

Method: `StepTrainingTests.test_pretraining_does_not_advance_joint_step_schedule`.

- **Given:** A generated LFNO run with two transport epochs, three joint epochs and step_size=2.
- **When:** Run the complete file-based training workflow and read each stage's logged rates.
- **Expect:** Transport rates stay [0.005, 0.005] and joint rates are [0.005, 0.005, 0.0025].
- **Why:** Transport uses a fixed-rate Adam optimizer; the joint decay clock must start at zero afterward.

## test_trajectory_rollout.py

### TQ01a — test_default_history_contains_ten_observed_frames

This test aims to verify that trajectory_rollout defaults to ten input frames.

Method: `TrajectoryRolloutTests.test_default_history_contains_ten_observed_frames`.

- **Given:** Twelve-frame trajectories, two channels and a two-frame horizon.
- **When:** Construct rollout datasets without supplying history.
- **Expect:** The first input packs frames zero through nine and the targets are frames ten and eleven.
- **Why:** The default context must mean ten observations, independently of the forecast horizon.

### TQ01b — test_each_selected_record_produces_one_prefix_sample

This test aims to verify that trajectory_rollout creates exactly one sample per selected record.

Method: `TrajectoryRolloutTests.test_each_selected_record_produces_one_prefix_sample`.

- **Given:** Training b has six frames and training a has four, with history two and horizon two.
- **When:** Construct the training dataset.
- **Expect:** Two samples whose targets are frames two and three, with no later sliding windows.
- **Why:** A trajectory sample must not silently become several overlapping training examples.

### TQ01c — test_saved_record_order_controls_sequence_order

This test aims to verify that trajectory_rollout follows saved role order rather than catalog order.

Method: `TrajectoryRolloutTests.test_saved_record_order_controls_sequence_order`.

- **Given:** Saved training order b,a and a reversed single-use catalog iterator.
- **When:** Construct and read both training sequences.
- **Expect:** Sequence identities b,a and first values 100,0 in that order.
- **Why:** Filesystem enumeration must not change which trajectory occupies a dataset index.

### TQ01d — test_input_packing_preserves_time_then_channel_order

This test aims to verify that trajectory_rollout packs observed frames in oldest-first channel order.

Method: `TrajectoryRolloutTests.test_input_packing_preserves_time_then_channel_order`.

- **Given:** A two-frame history with two named channels on a rectangular 2-by-3 grid.
- **When:** Read the first training input.
- **Expect:** Channels b.frame0.u, b.frame0.v, b.frame1.u and b.frame1.v without spatial transposition.
- **Why:** History packing must preserve the physical meaning of each model input channel.

### TQ01e — test_targets_keep_time_and_channels_as_separate_axes

This test aims to verify that trajectory_rollout retains an explicit future-time axis in targets.

Method: `TrajectoryRolloutTests.test_targets_keep_time_and_channels_as_separate_axes`.

- **Given:** History two and horizon two for training b's two-channel trajectory.
- **When:** Read its target sequence.
- **Expect:** Shape (2,2,2,3), with frame two before frame three and physical channel order unchanged.
- **Why:** A rollout loss needs to distinguish forecast steps from physical channels.

### TQ01f — test_horizon_one_matches_each_records_first_next_frame_pair

This test aims to verify that a one-step trajectory_rollout agrees with the corresponding first trajectory pair.

Method: `TrajectoryRolloutTests.test_horizon_one_matches_each_records_first_next_frame_pair`.

- **Given:** Four-frame training trajectories, history two and rollout horizon one.
- **When:** Compare each rollout with its record's first next-frame pair.
- **Expect:** Equal packed inputs and equal targets after removing the rollout's length-one time axis.
- **Why:** Switching sequence APIs must not change the scientific sample when only one frame is predicted.

### TQ01g — test_exact_history_plus_horizon_length_keeps_the_final_frame

This test aims to verify that trajectory_rollout accepts exactly enough observations for its requested sequence.

Method: `TrajectoryRolloutTests.test_exact_history_plus_horizon_length_keeps_the_final_frame`.

- **Given:** Four frames with history one and horizon three.
- **When:** Read the first complete rollout.
- **Expect:** Target indices [1,2,3] and the final target's first value 136.
- **Why:** An off-by-one boundary must not discard the final available forecast target.

### TQ01h — test_default_train_selection_never_reads_held_out_fields

This test aims to verify that trajectory_rollout reads training payloads only by default.

Method: `TrajectoryRolloutTests.test_default_train_selection_never_reads_held_out_fields`.

- **Given:** Validation c and test d expose their identities but raise on any field access.
- **When:** Construct default rollout datasets.
- **Expect:** Only the training dataset is returned, containing b and a, without accessing held-out fields.
- **Why:** Held-out values must not enter training sequence construction or preprocessing.

### TQ01i — test_explicit_test_selection_does_not_read_development_fields

This test aims to verify that trajectory_rollout reads test payloads only when test is explicitly selected.

Method: `TrajectoryRolloutTests.test_explicit_test_selection_does_not_read_development_fields`.

- **Given:** Training and validation fields raise on access while test d is readable.
- **When:** Request roles containing only test.
- **Expect:** One test sequence from d with first input value 300 and no development datasets.
- **Why:** Test evaluation must select saved membership without consulting training values.

### TQ01j — test_roles_keep_saved_record_and_group_membership

This test aims to verify that every rollout remains in its record's saved role.

Method: `TrajectoryRolloutTests.test_roles_keep_saved_record_and_group_membership`.

- **Given:** Training b,a, validation c and test d have disjoint scientific groups.
- **When:** Explicitly request all three roles.
- **Expect:** Every sequence reports its saved record, group and role with no cross-role identity overlap.
- **Why:** Sequence splitting must preserve whole-trajectory separation rather than splitting future frames.

### TQ01k — test_related_fragments_are_not_joined_into_one_sequence

This test aims to verify that trajectory_rollout keeps related same-role records as separate sequences.

Method: `TrajectoryRolloutTests.test_related_fragments_are_not_joined_into_one_sequence`.

- **Given:** Training a and b share group related but contain constant values -100 and 100.
- **When:** Build rollouts from their shared training role.
- **Expect:** Separate b and a samples, each containing only its own sentinel and retaining the related group.
- **Why:** Group membership prevents fold leakage but does not authorize joining fragments into invented trajectories.

### TQ01l — test_future_target_changes_cannot_change_initial_history

This test aims to verify that trajectory_rollout excludes all future targets from the initial input.

Method: `TrajectoryRolloutTests.test_future_target_changes_cannot_change_initial_history`.

- **Given:** Training b's frames two and three change to -700 while its first two frames remain unchanged.
- **When:** Compare its rollout before and after the future-value change.
- **Expect:** Exactly equal input histories and changed targets containing only -700.
- **Why:** The answer sequence must never be included in the model's observed context.

### TQ01m — test_held_out_value_changes_do_not_change_training_sequences

This test aims to verify that validation and test values do not influence training rollouts.

Method: `TrajectoryRolloutTests.test_held_out_value_changes_do_not_change_training_sequences`.

- **Given:** Validation c or test d is replaced by a trajectory containing 1e10 everywhere.
- **When:** Construct all three roles before and after each replacement.
- **Expect:** Every training input and target remains exactly equal to its original value.
- **Why:** Cross-role fitting or concatenation could leak held-out content despite disjoint saved IDs.

### TQ01n — test_returned_input_mutation_cannot_change_another_read

This test aims to verify that trajectory_rollout returns independently writable input tensors.

Method: `TrajectoryRolloutTests.test_returned_input_mutation_cannot_change_another_read`.

- **Given:** The first packed input from training b.
- **When:** Replace the returned tensor's values with -999.
- **Expect:** A repeated input read and the original scientific field retain first value 100.
- **Why:** In-place augmentation must not mutate the dataset or source trajectory.

### TQ01o — test_returned_target_mutation_cannot_change_another_read

This test aims to verify that trajectory_rollout returns independently writable future targets.

Method: `TrajectoryRolloutTests.test_returned_target_mutation_cannot_change_another_read`.

- **Given:** The two-frame target tensor from training b.
- **When:** Replace its values with -999.
- **Expect:** A repeated target read and the original field retain first target value 124.
- **Why:** Target transforms must not corrupt the future observations used by later training epochs.

### TQ01p — test_sample_info_reports_all_input_and_target_observations

This test aims to verify that rollout sample_info records exact identities, indices and physical times.

Method: `TrajectoryRolloutTests.test_sample_info_reports_all_input_and_target_observations`.

- **Given:** Training b has four quarter-second observations with history two and horizon two.
- **When:** Read metadata for its rollout.
- **Expect:** Inputs [0,1] at [0,.25] and targets [2,3] at [.5,.75], with record b and group-b.
- **Why:** Multi-frame training examples need a complete audit trail for every observed and predicted frame.

### TQ01q — test_sample_info_lists_are_independent_of_later_reads

This test aims to verify that rollout sample_info returns fresh index and time lists.

Method: `TrajectoryRolloutTests.test_sample_info_lists_are_independent_of_later_reads`.

- **Given:** A metadata result for training b's rollout.
- **When:** Overwrite each returned input/target index and time list.
- **Expect:** A second call still returns the original frame indices and physical times.
- **Why:** Editing bookkeeping must not change the dataset's authoritative sample lineage.

### TQ01r — test_description_distinguishes_physical_channels_and_forecast_time

This test aims to verify that trajectory_rollout describes input packing and target-time shape explicitly.

Method: `TrajectoryRolloutTests.test_description_distinguishes_physical_channels_and_forecast_time`.

- **Given:** Two physical channels, a 2-by-3 grid, history two and horizon two.
- **When:** Inspect the returned description and dataset history/horizon attributes.
- **Expect:** Physical shape [2,2,3], packed shape [4,2,3], target shape [2,2,2,3] and preserved units/grid metadata.
- **Why:** Model setup must not confuse forecast steps with either physical or history-packed channels.

### TQ01s — test_dataloader_collates_float32_sequences_with_a_forecast_axis

This test aims to verify that ordinary DataLoader collation preserves the rollout batch contract.

Method: `TrajectoryRolloutTests.test_dataloader_collates_float32_sequences_with_a_forecast_axis`.

- **Given:** Two float64 training trajectories with history two, horizon two and two physical channels.
- **When:** Read a batch of both rollout samples.
- **Expect:** Float32 input shape (2,4,2,3) and target shape (2,2,2,2,3).
- **Why:** Sequence batches must expose a separate future-time dimension without leaking float64 source precision.

### TQ01t — test_different_absolute_time_origins_preserve_each_sequences_times

This test aims to verify that trajectory_rollout allows equal observation intervals with different time origins.

Method: `TrajectoryRolloutTests.test_different_absolute_time_origins_preserve_each_sequences_times`.

- **Given:** Validation c begins at time ten while training begins at zero, both with quarter-second intervals.
- **When:** Construct training and validation rollouts together.
- **Expect:** Shared interval .25 and validation input times [10,10.25], target times [10.5,10.75].
- **Why:** Autonomous dynamics share a prediction interval without requiring matching absolute start times.

### TQ01u — test_negative_index_selects_the_same_sequence_and_metadata

This test aims to verify that rollout tensor and metadata access share Python negative indexing.

Method: `TrajectoryRolloutTests.test_negative_index_selects_the_same_sequence_and_metadata`.

- **Given:** Two training sequences ordered b,a.
- **When:** Read index minus one and index one.
- **Expect:** Exactly equal tensors and metadata for record a.
- **Why:** A lineage audit must identify the same sequence as the tensor retrieval operation.

### TQ02a — test_horizon_requires_an_explicit_argument

This test aims to verify that trajectory_rollout does not guess a forecast horizon.

Method: `TrajectoryRolloutValidationTests.test_horizon_requires_an_explicit_argument`.

- **Given:** Valid records and a saved fold, but no horizon argument.
- **When:** Call trajectory_rollout with only a field and history.
- **Expect:** TypeError identifying the missing horizon argument.
- **Why:** Changing record durations must not silently change the number of forecast steps being trained.

### TQ02b — test_horizon_requires_an_exact_python_integer

This test aims to verify that trajectory_rollout rejects non-integer horizon values.

Method: `TrajectoryRolloutValidationTests.test_horizon_requires_an_exact_python_integer`.

- **Given:** Horizon True, 2.0, '2', None or NumPy integer two.
- **When:** Construct rollout datasets.
- **Expect:** TypeError naming horizon.
- **Why:** A forecast-frame count must not depend on implicit coercion or boolean interpretation.

### TQ02c — test_horizon_must_be_positive

This test aims to verify that trajectory_rollout rejects empty or negative forecasts.

Method: `TrajectoryRolloutValidationTests.test_horizon_must_be_positive`.

- **Given:** Horizon zero or minus one.
- **When:** Construct rollout datasets.
- **Expect:** ValueError naming horizon.
- **Why:** Every training sequence needs at least one future target.

### TQ02d — test_history_requires_an_exact_python_integer

This test aims to verify that trajectory_rollout rejects non-integer history lengths.

Method: `TrajectoryRolloutValidationTests.test_history_requires_an_exact_python_integer`.

- **Given:** History True, 2.0, '2', None or NumPy integer two.
- **When:** Construct rollout datasets.
- **Expect:** TypeError naming history.
- **Why:** Input-frame count must be explicit before time is packed into channels.

### TQ02e — test_history_must_be_positive

This test aims to verify that trajectory_rollout rejects empty or negative observed histories.

Method: `TrajectoryRolloutValidationTests.test_history_must_be_positive`.

- **Given:** History zero or minus one.
- **When:** Construct rollout datasets.
- **Expect:** ValueError naming history.
- **Why:** Forecasting must start from at least one observed frame.

### TQ02f — test_field_name_must_be_nonblank

This test aims to verify that trajectory_rollout requires an explicit field name.

Method: `TrajectoryRolloutValidationTests.test_field_name_must_be_nonblank`.

- **Given:** A blank, whitespace, None or integer field name.
- **When:** Construct rollout datasets.
- **Expect:** ValueError naming field.
- **Why:** Selecting an arbitrary field could confuse evolving state with coefficients.

### TQ02g — test_role_selection_must_not_be_empty

This test aims to verify that trajectory_rollout rejects an empty role selection.

Method: `TrajectoryRolloutValidationTests.test_role_selection_must_not_be_empty`.

- **Given:** An empty tuple of requested roles.
- **When:** Construct rollout datasets.
- **Expect:** ValueError explaining that roles must not be empty.
- **Why:** An empty selection cannot supply the scientific description required for training.

### TQ02h — test_role_names_must_be_known

This test aims to verify that trajectory_rollout rejects unknown role names.

Method: `TrajectoryRolloutValidationTests.test_role_names_must_be_known`.

- **Given:** A requested role validation, tst, None or integer one.
- **When:** Construct rollout datasets.
- **Expect:** ValueError listing train, val and test.
- **Why:** A misspelled role must not silently change which scientific records are selected.

### TQ02i — test_roles_cannot_be_a_bare_string

This test aims to verify that trajectory_rollout rejects a string in place of role names.

Method: `TrajectoryRolloutValidationTests.test_roles_cannot_be_a_bare_string`.

- **Given:** roles='train'.
- **When:** Construct rollout datasets.
- **Expect:** TypeError naming roles.
- **Why:** Iterating over characters must not be accepted as scientific role selection.

### TQ02j — test_requested_roles_must_be_unique

This test aims to verify that trajectory_rollout rejects duplicate requested roles.

Method: `TrajectoryRolloutValidationTests.test_requested_roles_must_be_unique`.

- **Given:** Requested roles train,train.
- **When:** Construct rollout datasets.
- **Expect:** ValueError naming duplicates.
- **Why:** A later dictionary assignment must not silently overwrite a previously built role.

### TQ02k — test_short_record_is_rejected_without_cross_record_padding

This test aims to verify that trajectory_rollout rejects records shorter than history plus horizon.

Method: `TrajectoryRolloutValidationTests.test_short_record_is_rejected_without_cross_record_padding`.

- **Given:** Training b has three frames, a has four, and history two plus horizon two requires four.
- **When:** Construct rollout datasets.
- **Expect:** ValueError naming b and the required frame count.
- **Why:** The missing target must not be padded, silently dropped or borrowed from another trajectory.

### TQ02l — test_fold_requires_membership_type

This test aims to verify that trajectory_rollout requires an explicit FoldMembership object.

Method: `TrajectoryRolloutValidationTests.test_fold_requires_membership_type`.

- **Given:** A plain dictionary in place of the saved fold.
- **When:** Construct rollout datasets.
- **Expect:** TypeError naming FoldMembership.
- **Why:** Ambiguous containers must not bypass authoritative role separation.

### TQ02m — test_duplicate_catalog_ids_fail_before_field_access

This test aims to verify that trajectory_rollout rejects duplicate catalog identities before reading fields.

Method: `TrajectoryRolloutValidationTests.test_duplicate_catalog_ids_fail_before_field_access`.

- **Given:** Catalog b appears twice and every record raises on field access.
- **When:** Construct default training rollouts.
- **Expect:** ValueError identifying duplicate record b before any payload access.
- **Why:** Dictionary replacement must not hide ambiguous trajectories or alter sample weighting.

### TQ02n — test_missing_held_out_reference_fails_before_field_access

This test aims to verify that trajectory_rollout checks held-out membership references even for train-only selection.

Method: `TrajectoryRolloutValidationTests.test_missing_held_out_reference_fails_before_field_access`.

- **Given:** Test d is absent and all remaining records raise on field access.
- **When:** Construct default training rollouts.
- **Expect:** ValueError naming missing test record d before reading any fields.
- **Why:** Selecting training alone must not conceal a broken saved partition catalog.

### TQ02o — test_changed_held_out_group_fails_before_field_access

This test aims to verify that trajectory_rollout checks catalog group identities before field access.

Method: `TrajectoryRolloutValidationTests.test_changed_held_out_group_fails_before_field_access`.

- **Given:** Validation c now declares group-b instead of saved group-c and all payloads are unreadable.
- **When:** Construct default training rollouts.
- **Expect:** ValueError naming c's changed group_id before reading a field.
- **Why:** Changing lineage must not make related validation data appear independent of training.

### TQ02p — test_record_overlap_between_any_roles_fails_before_field_access

This test aims to verify that trajectory_rollout rejects repeated record identities across every role pair.

Method: `TrajectoryRolloutValidationTests.test_record_overlap_between_any_roles_fails_before_field_access`.

- **Given:** A forged fold shares one record across train/val, train/test or val/test; every payload is unreadable.
- **When:** Construct train-only rollouts.
- **Expect:** ValueError reporting the shared record before reading any field, including for val/test overlap.
- **Why:** Cross-role leakage must be rejected globally even when only one role supplies the current sequences.

### TQ02q — test_group_overlap_between_any_roles_fails_before_field_access

This test aims to verify that trajectory_rollout rejects related groups across every role pair.

Method: `TrajectoryRolloutValidationTests.test_group_overlap_between_any_roles_fails_before_field_access`.

- **Given:** A forged fold assigns distinct records in train/val, train/test or val/test to one group; fields are unreadable.
- **When:** Construct train-only rollouts.
- **Expect:** ValueError identifying a crossing scientific group before any payload access.
- **Why:** Distinct record IDs do not make related trajectory fragments independent evaluation examples.

### TQ02r — test_repeated_references_in_any_role_fail_before_field_access

This test aims to verify that trajectory_rollout rechecks duplicate references inside every saved role.

Method: `TrajectoryRolloutValidationTests.test_repeated_references_in_any_role_fail_before_field_access`.

- **Given:** A forged fold repeats its first train, val or test reference and every payload is unreadable.
- **When:** Construct train-only rollouts.
- **Expect:** ValueError naming the record occurring twice before any field access.
- **Why:** Duplicates must not change trajectory weighting or hide errors in held-out memberships.

### TQ02s — test_missing_selected_field_names_the_record

This test aims to verify that trajectory_rollout reports a missing selected field explicitly.

Method: `TrajectoryRolloutValidationTests.test_missing_selected_field_names_the_record`.

- **Given:** Training b contains coefficient but no state field.
- **When:** Request state rollouts.
- **Expect:** ValueError naming record b and field state.
- **Why:** Automatic field substitution could train on a different scientific quantity.

### TQ02t — test_axis_order_must_declare_time_channel_x_y

This test aims to verify that trajectory_rollout rejects a spatial-axis permutation.

Method: `TrajectoryRolloutValidationTests.test_axis_order_must_declare_time_channel_x_y`.

- **Given:** Training b declares time,channel,y,x with matching coordinate-vector lengths.
- **When:** Construct rollout datasets.
- **Expect:** ValueError naming b and the required time/channel/x/y declaration.
- **Why:** Silently reinterpreting the final dimensions would rotate the model's physical input geometry.

### TQ02u — test_observation_intervals_must_be_uniform_within_a_sequence

This test aims to verify that trajectory_rollout rejects unequal physical steps within a selected trajectory.

Method: `TrajectoryRolloutValidationTests.test_observation_intervals_must_be_uniform_within_a_sequence`.

- **Given:** Training b has increasing times [0,.25,.5,1.0].
- **When:** Construct a two-step rollout.
- **Expect:** ValueError naming b's nonuniform time step.
- **Why:** Every recursive prediction must represent the same physical interval when time is not an input feature.

### TQ02v — test_observation_intervals_must_agree_across_selected_roles

This test aims to verify that trajectory_rollout rejects different prediction intervals in selected roles.

Method: `TrajectoryRolloutValidationTests.test_observation_intervals_must_agree_across_selected_roles`.

- **Given:** Validation c has half-second observations while training has quarter-second observations.
- **When:** Construct training and validation rollout datasets.
- **Expect:** ValueError naming c's different time step.
- **Why:** Evaluation targets must represent the same physical advance as the training targets.

### TQ02w — test_channel_names_must_agree_between_selected_records

This test aims to verify that trajectory_rollout rejects different physical channel ordering.

Method: `TrajectoryRolloutValidationTests.test_channel_names_must_agree_between_selected_records`.

- **Given:** Training a names channels v,u while training b uses u,v.
- **When:** Construct training rollouts.
- **Expect:** ValueError naming a's channel disagreement.
- **Why:** Equal array shapes must not hide that one record stores different component meanings.

### TQ02x — test_float32_overflow_is_rejected_in_inputs_or_future_targets

This test aims to verify that trajectory_rollout rejects observations outside float32 range.

Method: `TrajectoryRolloutValidationTests.test_float32_overflow_is_rejected_in_inputs_or_future_targets`.

- **Given:** Training b contains finite float64 value 1e100 in either an input frame or the final target frame.
- **When:** Construct rollout datasets.
- **Expect:** ValueError naming b and float32 representability.
- **Why:** Precision conversion must not silently create infinite model inputs or future targets.

### TQ02y — test_out_of_range_indices_do_not_wrap_to_another_record

This test aims to verify that rollout tensor and metadata access reject unavailable sample indices.

Method: `TrajectoryRolloutValidationTests.test_out_of_range_indices_do_not_wrap_to_another_record`.

- **Given:** Two training rollout samples.
- **When:** Request index two or minus three through tensor and metadata access.
- **Expect:** IndexError for each unavailable index.
- **Why:** An invalid sample index must not silently select another scientific trajectory.

## test_rollout_objective.py

### RLO01a — test_inputs_must_be_tensors

This test aims to verify that rollout_objective rejects nontensor histories.

Method: `RolloutValidationTests.test_inputs_must_be_tensors`.

- **Given:** A list, scalar or None instead of the initial history tensor.
- **When:** Evaluate a rollout with valid targets.
- **Expect:** TypeError names inputs before the model runs.
- **Why:** Implicit conversions would hide unsupported data preparation.

### RLO01b — test_targets_must_be_tensors

This test aims to verify that rollout_objective rejects nontensor future frames.

Method: `RolloutValidationTests.test_targets_must_be_tensors`.

- **Given:** A list, scalar or None instead of the target sequence tensor.
- **When:** Evaluate a rollout with a valid history.
- **Expect:** TypeError names targets before the model runs.
- **Why:** Future-frame axes must be declared explicitly by the caller.

### RLO01c — test_input_shape_requires_nonempty_bchw

This test aims to verify that rollout_objective requires nonempty BCHW histories.

Method: `RolloutValidationTests.test_input_shape_requires_nonempty_bchw`.

- **Given:** Rank-three or rank-five inputs, or a zero-length BCHW axis.
- **When:** Evaluate each rollout.
- **Expect:** ValueError names inputs before the model runs.
- **Why:** A misread history axis changes which frames are fed back.

### RLO01d — test_target_shape_requires_nonempty_btchw

This test aims to verify that rollout_objective requires nonempty BTCHW targets.

Method: `RolloutValidationTests.test_target_shape_requires_nonempty_btchw`.

- **Given:** Rank-four or rank-six targets, or a zero-length BTCHW axis.
- **When:** Evaluate each rollout.
- **Expect:** ValueError names targets before the model runs.
- **Why:** An empty horizon or ambiguous frame axis cannot define a rollout objective.

### RLO01e — test_input_dtype_must_be_float32

This test aims to verify that rollout_objective refuses unsupported history precision.

Method: `RolloutValidationTests.test_input_dtype_must_be_float32`.

- **Given:** Float64, float16, integer or complex initial histories.
- **When:** Evaluate the rollout.
- **Expect:** TypeError names the inputs float32 requirement before model execution.
- **Why:** Silent casts would conceal a mismatch with the training precision contract.

### RLO01f — test_target_dtype_must_be_float32

This test aims to verify that rollout_objective refuses unsupported target precision.

Method: `RolloutValidationTests.test_target_dtype_must_be_float32`.

- **Given:** Float64, float16, integer or complex future frames.
- **When:** Evaluate the rollout.
- **Expect:** TypeError names the targets float32 requirement before model execution.
- **Why:** The objective must not silently reinterpret saved target values.

### RLO01g — test_batch_sizes_must_agree

This test aims to verify that rollout_objective rejects mismatched example counts.

Method: `RolloutValidationTests.test_batch_sizes_must_agree`.

- **Given:** One history and targets for two examples.
- **When:** Evaluate the rollout.
- **Expect:** ValueError names the batch mismatch before the model runs.
- **Why:** Broadcasting cannot establish which trajectory a future frame belongs to.

### RLO01h — test_spatial_grids_must_agree

This test aims to verify that rollout_objective rejects mismatched spatial grids.

Method: `RolloutValidationTests.test_spatial_grids_must_agree`.

- **Given:** A one-by-one history and targets with height or width two.
- **When:** Evaluate the rollout.
- **Expect:** ValueError identifies spatial shape before model execution.
- **Why:** A prediction must fit the existing history without implicit resampling.

### RLO01i — test_input_channels_must_hold_complete_frames

This test aims to verify that rollout_objective rejects incomplete packed frames.

Method: `RolloutValidationTests.test_input_channels_must_hold_complete_frames`.

- **Given:** Three packed input channels and two target channels per frame.
- **When:** Evaluate the rollout.
- **Expect:** ValueError identifies the incompatible channel counts before model execution.
- **Why:** Dropping one frame must remove exactly its complete physical-channel block.

### RLO01j — test_devices_must_agree_before_values_are_read

This test aims to verify that rollout_objective rejects targets on another device.

Method: `RolloutValidationTests.test_devices_must_agree_before_values_are_read`.

- **Given:** A CPU history and a shape-valid meta target tensor.
- **When:** Evaluate the rollout.
- **Expect:** ValueError identifies the device mismatch before attempting tensor arithmetic.
- **Why:** Metadata-only values expose an incorrect order of validation checks.

### RLO01k — test_initial_values_must_be_finite

This test aims to verify that rollout_objective rejects nonfinite initial values.

Method: `RolloutValidationTests.test_initial_values_must_be_finite`.

- **Given:** A history containing NaN or either infinity.
- **When:** Evaluate the rollout.
- **Expect:** ValueError names finite inputs before the model runs.
- **Why:** Invalid observed values must not enter any recurrent model call.

### RLO01l — test_every_future_target_is_checked_before_forward

This test aims to verify that rollout_objective checks late targets before predicting.

Method: `RolloutValidationTests.test_every_future_target_is_checked_before_forward`.

- **Given:** Valid targets except NaN or infinity in the final future frame.
- **When:** Evaluate the rollout.
- **Expect:** ValueError names finite targets and no model call occurs.
- **Why:** A malformed sequence must not partially execute before its error is discovered.

### RLO01m — test_checkpoint_switch_requires_a_boolean

This test aims to verify that rollout_objective requires an explicit checkpoint boolean.

Method: `RolloutValidationTests.test_checkpoint_switch_requires_a_boolean`.

- **Given:** checkpoint_steps set to None, an integer or a string.
- **When:** Evaluate the rollout.
- **Expect:** TypeError identifies checkpoint_steps before model execution.
- **Why:** Truthiness must not silently change the memory and recomputation policy.

### RLO01n — test_invalid_prediction_shapes_are_rejected

This test aims to verify that rollout_objective rejects incorrectly shaped predictions.

Method: `RolloutValidationTests.test_invalid_prediction_shapes_are_rejected`.

- **Given:** A model returns two output channels for a one-channel future frame.
- **When:** Evaluate the rollout.
- **Expect:** ValueError identifies prediction shape instead of appending it to history.
- **Why:** Future windows must retain the same physical-channel layout.

### RLO01o — test_nonfinite_predictions_are_rejected

This test aims to verify that rollout_objective rejects nonfinite model predictions.

Method: `RolloutValidationTests.test_nonfinite_predictions_are_rejected`.

- **Given:** A model emits NaN or infinity with otherwise valid output shape.
- **When:** Evaluate the rollout.
- **Expect:** ValueError identifies finite predictions before feedback can continue.
- **Why:** An invalid predicted frame must not corrupt subsequent histories silently.

### RLO01p — test_temporal_loss_sum_must_fit_float32

This test aims to verify that rollout_objective rejects overflow in the time sum.

Method: `RolloutValidationTests.test_temporal_loss_sum_must_fit_float32`.

- **Given:** Three individually finite MAE losses of 2e38 from an identity recurrence.
- **When:** Sum the future-frame losses.
- **Expect:** ValueError reports a nonfinite sum instead of returning infinity.
- **Why:** Finite individual losses do not guarantee a representable training objective.

### RLO02a — test_predictions_feed_back_one_frame_at_a_time

This test aims to verify that rollout_objective returns recursively predicted frames.

Method: `RolloutMeaningTests.test_predictions_feed_back_one_frame_at_a_time`.

- **Given:** The recurrence next=2*current, initial value one and horizon three.
- **When:** Evaluate the rollout.
- **Expect:** BTCHW predictions contain exactly 2, 4 and 8.
- **Why:** Independent predictions from the original input would all equal two.

### RLO02b — test_task_loss_is_a_sum_over_forecast_frames

This test aims to verify that rollout_objective sums the per-frame supervised losses.

Method: `RolloutMeaningTests.test_task_loss_is_a_sum_over_forecast_frames`.

- **Given:** Predictions 2, 4 and 8 against three zero targets with MSE.
- **When:** Evaluate the rollout objective.
- **Expect:** Both loss and task_loss equal 4+16+64=84, not 28.
- **Why:** Averaging over forecast length changes the specified optimization scale.

### RLO02c — test_relative_l2_is_normalized_separately_per_frame

This test aims to verify that rollout_objective keeps each frame's relative-L2 denominator.

Method: `RolloutMeaningTests.test_relative_l2_is_normalized_separately_per_frame`.

- **Given:** Predictions 2 and 4 against targets 1 and 4 from a scalar recurrence.
- **When:** Evaluate a relative-L2 rollout.
- **Expect:** Task loss is abs(2-1)/1+abs(4-4)/4=1.
- **Why:** Flattening time into a single norm would incorrectly produce 1/sqrt(17).

### RLO02d — test_history_shift_preserves_frame_and_channel_order

This test aims to verify that rollout_objective shifts whole multichannel frames.

Method: `RolloutMeaningTests.test_history_shift_preserves_frame_and_channel_order`.

- **Given:** Three two-channel frames packed as (1,10,2,20,3,30).
- **When:** Predict three times, doubling the latest two-channel frame each time.
- **Expect:** Successive inputs are (1,10,2,20,3,30), (2,20,3,30,6,60), (3,30,6,60,12,120).
- **Why:** Dropping one scalar channel or changing packing order mixes physical fields and times.

### RLO02e — test_future_targets_do_not_enter_prediction_history

This test aims to verify that rollout_objective never feeds future targets to the model.

Method: `RolloutMeaningTests.test_future_targets_do_not_enter_prediction_history`.

- **Given:** The same initial history with all-zero or all-100 future targets.
- **When:** Evaluate both rollouts with an identical deterministic model.
- **Expect:** Every predicted frame is exactly identical.
- **Why:** Teacher forcing would leak future observations into later forecast inputs.

### RLO02f — test_alignment_term_is_summed_over_time

This test aims to verify that rollout_objective sums raw alignment errors.

Method: `RolloutMeaningTests.test_alignment_term_is_summed_over_time`.

- **Given:** Predicted states double and warped states triple inputs one then two.
- **When:** Compare warped values 3 and 6 with zero targets over two steps.
- **Expect:** alignment_loss is 9+36=45 without coefficient scaling.
- **Why:** The logged component must retain its raw value across the whole rollout.

### RLO02g — test_velocity_term_is_summed_over_time

This test aims to verify that rollout_objective sums raw stream velocity penalties.

Method: `RolloutMeaningTests.test_velocity_term_is_summed_over_time`.

- **Given:** One stream has both velocity components equal to 4 then 8.
- **When:** Evaluate its two-step rollout.
- **Expect:** velocity_penalty is 16+64=80 without coefficient scaling.
- **Why:** Averaging time or vector components a second time would change regularization.

### RLO02h — test_transport_coefficients_weight_each_step_once

This test aims to verify that rollout_objective applies declared transport coefficients once.

Method: `RolloutMeaningTests.test_transport_coefficients_weight_each_step_once`.

- **Given:** Two-step task=20, alignment=45 and velocity=80 with weights 0.2 and 0.001.
- **When:** Evaluate the combined rollout objective.
- **Expect:** loss is 20+0.2*45+0.001*80=29.08 within float32 rounding.
- **Why:** Raw component reporting must not accidentally apply coefficients twice.

### RLO02i — test_disabled_transport_terms_return_zero

This test aims to verify that rollout_objective reports zero for disabled transport terms.

Method: `RolloutMeaningTests.test_disabled_transport_terms_return_zero`.

- **Given:** A scalar model with no transport diagnostics and both weights zero.
- **When:** Evaluate three forecast frames.
- **Expect:** alignment_loss and velocity_penalty are exactly zero float32 scalars.
- **Why:** Disabled penalties must not require unavailable auxiliary outputs.

### RLO02j — test_rollout_does_not_mutate_caller_tensors

This test aims to verify that rollout_objective preserves caller-owned tensor values.

Method: `RolloutMeaningTests.test_rollout_does_not_mutate_caller_tensors`.

- **Given:** Initial history and target tensors retained by the caller.
- **When:** Evaluate the rollout and then backpropagate its objective.
- **Expect:** Both supplied tensors remain exactly equal to their saved values.
- **Why:** Sliding the history must not overwrite scientific observations or future labels.

### RLO02k — test_rollout_does_not_change_model_mode

This test aims to verify that rollout_objective preserves training or evaluation mode.

Method: `RolloutMeaningTests.test_rollout_does_not_change_model_mode`.

- **Given:** The adapter and model explicitly placed in training or evaluation mode.
- **When:** Evaluate the rollout.
- **Expect:** Every module retains its original mode.
- **Why:** Loss evaluation must not silently change dropout or other model behavior.

### RLO02l — test_rollout_does_not_run_backward_or_update_parameters

This test aims to verify that rollout_objective only constructs the differentiable objective.

Method: `RolloutMeaningTests.test_rollout_does_not_run_backward_or_update_parameters`.

- **Given:** A scalar model with no accumulated parameter gradient.
- **When:** Evaluate the rollout without calling backward.
- **Expect:** Its weight remains two and its gradient remains None.
- **Why:** Lightning must retain sole control of accumulation and optimizer updates.

### RLO03a — test_parameter_gradient_reaches_every_feedback_step

This test aims to verify that rollout_objective differentiates through earlier predictions.

Method: `RolloutGradientTests.test_parameter_gradient_reaches_every_feedback_step`.

- **Given:** x0=1, prediction recurrence x_next=a*x and a=2 against three zero targets.
- **When:** Backpropagate the summed MSE a^2+a^4+a^6.
- **Expect:** Parameter gradient 2a+4a^3+6a^5=228 exactly.
- **Why:** Detaching feedback would remove the indirect dependence of later frames on a.

### RLO03b — test_input_gradient_reaches_the_initial_history

This test aims to verify that rollout_objective retains the initial history's derivative.

Method: `RolloutGradientTests.test_input_gradient_reaches_the_initial_history`.

- **Given:** Initial scalar x=1 requires gradients and recurrence multiplies by two.
- **When:** Backpropagate x^2*(4+16+64).
- **Expect:** The initial-input gradient is 168 exactly.
- **Why:** Repacking or checkpointing must not detach the observed context from the graph.

### RLO03c — test_one_step_matches_existing_loss_terms

This test aims to verify that a one-frame rollout preserves the existing objective values.

Method: `RolloutGradientTests.test_one_step_matches_existing_loss_terms`.

- **Given:** An LFNO with active transport and both nonzero penalty weights.
- **When:** Compare horizon-one rollout with the ordinary prediction-and-loss calculation.
- **Expect:** Predictions and all four component scalars agree exactly.
- **Why:** Adding a temporal loop must not change the existing per-frame mathematical objective.

### RLO03d — test_one_step_matches_existing_parameter_gradients

This test aims to verify that a one-frame rollout preserves existing parameter gradients.

Method: `RolloutGradientTests.test_one_step_matches_existing_parameter_gradients`.

- **Given:** Identical LFNO models with active transport and weights 0.2 and 0.001.
- **When:** Differentiate the ordinary objective and the horizon-one rollout separately.
- **Expect:** Every corresponding parameter gradient agrees within float32 rounding.
- **Why:** Numerical loss agreement alone does not establish an equivalent learning signal.

### RLO03e — test_checkpointing_preserves_real_model_predictions

This test aims to verify that activation checkpointing preserves actual operator predictions.

Method: `RolloutGradientTests.test_checkpointing_preserves_real_model_predictions`.

- **Given:** Identical FNO, SNO, LSNO and LFNO models, including representative U and IU variants.
- **When:** Forecast three frames with and without per-step checkpointing.
- **Expect:** Every returned prediction and objective scalar agrees exactly.
- **Why:** The memory-saving execution path must implement the same autoregressive model.

### RLO03f — test_checkpointing_preserves_real_model_parameter_gradients

This test aims to verify that checkpoint recomputation preserves actual operator gradients.

Method: `RolloutGradientTests.test_checkpointing_preserves_real_model_parameter_gradients`.

- **Given:** Identical FNO, SNO, LSNO and LFNO models, including U-FNO and IU-LSNO.
- **When:** Differentiate three-frame objectives with checkpointing enabled or disabled.
- **Expect:** Every corresponding parameter gradient agrees at rtol 1e-5 and atol 1e-7.
- **Why:** FFTs, transport sampling and shared IU parameters must all survive recomputation correctly.

### RLO03g — test_checkpointing_preserves_stochastic_gradients_and_rng

This test aims to verify that checkpoint recomputation preserves dropout masks and RNG state.

Method: `RolloutGradientTests.test_checkpointing_preserves_stochastic_gradients_and_rng`.

- **Given:** Identical dropout models and a shared RNG state before each three-frame rollout.
- **When:** Backpropagate with checkpointing disabled and enabled.
- **Expect:** Predictions, parameter gradients and final RNG states agree exactly.
- **Why:** New masks during recomputation would differentiate another model and consume extra randomness.

### RLO03h — test_no_grad_context_returns_nondifferentiable_outputs

This test aims to verify that rollout_objective respects an outer no-grad context.

Method: `RolloutGradientTests.test_no_grad_context_returns_nondifferentiable_outputs`.

- **Given:** A model with trainable parameters and a caller using torch.no_grad.
- **When:** Evaluate a rollout with the default checkpoint setting.
- **Expect:** Predictions and all terms have no gradient graph and retain their analytical values.
- **Why:** Validation callers must control gradient recording without changing the objective API.

### RLO03i — test_default_checkpointing_recomputes_during_backward

This test aims to verify that rollout_objective enables recomputation by default.

Method: `RolloutGradientTests.test_default_checkpointing_recomputes_during_backward`.

- **Given:** A three-step scalar recurrence with model forward calls counted.
- **When:** Evaluate the default rollout and backpropagate its loss.
- **Expect:** Three forwards predict the frames and backward invokes additional forwards.
- **Why:** Equality with ordinary autograd alone would not prove activation checkpointing is used.

### RLO03j — test_disabled_checkpointing_does_not_recompute

This test aims to verify that checkpoint_steps=False avoids model recomputation.

Method: `RolloutGradientTests.test_disabled_checkpointing_does_not_recompute`.

- **Given:** A three-step scalar recurrence with model forward calls counted.
- **When:** Evaluate an uncheckpointed rollout and backpropagate its loss.
- **Expect:** The total number of model forwards remains exactly three.
- **Why:** The explicit setting must let callers trade memory for recomputation cost.

## test_rollout_configuration.py

### RLC01a — test_default_training_remains_one_step

This test aims to verify that absent rollout settings preserve one-step training.

Method: `RolloutConfigurationTests.test_default_training_remains_one_step`.

- **Given:** An experiment without training mode or horizon.
- **When:** Resolve its JSON configuration.
- **Expect:** mode is one_step and horizon is None.
- **Why:** Existing pair-based experiments must not silently become trajectory training.

### RLC01b — test_rollout_requires_an_explicit_integer_horizon

This test aims to verify that rollout configuration rejects an absent or coerced horizon.

Method: `RolloutConfigurationTests.test_rollout_requires_an_explicit_integer_horizon`.

- **Given:** Rollout mode with horizon None, True, 3.0 or '3'.
- **When:** Resolve each experiment.
- **Expect:** TypeError naming training.horizon.
- **Why:** The number of forecast steps must be an explicit integer rather than guessed.

### RLC01c — test_rollout_rejects_nonpositive_horizon

This test aims to verify that rollout configuration requires at least one forecast step.

Method: `RolloutConfigurationTests.test_rollout_rejects_nonpositive_horizon`.

- **Given:** Rollout horizons zero and minus one.
- **When:** Resolve the experiment settings.
- **Expect:** ValueError naming training.horizon.
- **Why:** An empty training objective would permit a fit without predictions.

### RLC01d — test_one_step_rejects_unused_horizon

This test aims to verify that one-step configuration refuses an unused forecast horizon.

Method: `RolloutConfigurationTests.test_one_step_rejects_unused_horizon`.

- **Given:** One-step mode with horizon three.
- **When:** Resolve the configuration.
- **Expect:** ValueError explaining that horizon requires rollout mode.
- **Why:** Silently ignoring a requested sequence length would train another task.

### RLC01e — test_unknown_mode_is_rejected

This test aims to verify that configuration refuses unknown training modes.

Method: `RolloutConfigurationTests.test_unknown_mode_is_rejected`.

- **Given:** Modes teacher, Rollout and None.
- **When:** Resolve each request.
- **Expect:** ValueError naming training.mode.
- **Why:** A typo must not choose an implicit training policy.

### RLC01f — test_checkpoint_setting_requires_boolean

This test aims to verify that configuration rejects nonboolean checkpoint switches.

Method: `RolloutConfigurationTests.test_checkpoint_setting_requires_boolean`.

- **Given:** checkpoint_steps values 0, 1, 'false' and None.
- **When:** Resolve each request.
- **Expect:** TypeError naming training.checkpoint_steps.
- **Why:** A string or numeric flag must not silently change memory and recomputation behavior.

### RLC01g — test_portable_config_retains_rollout_settings

This test aims to verify that portable experiment settings retain the complete rollout recipe.

Method: `RolloutConfigurationTests.test_portable_config_retains_rollout_settings`.

- **Given:** Rollout horizon three with checkpointing explicitly disabled.
- **When:** Save portable settings and resolve them again from another directory.
- **Expect:** All training settings exactly match the original resolved request.
- **Why:** Moving an experiment must not change its objective or activation-memory policy.

### RLC01h — test_checkpointing_defaults_to_enabled

This test aims to verify that configured rollout enables activation checkpointing by default.

Method: `RolloutConfigurationTests.test_checkpointing_defaults_to_enabled`.

- **Given:** Rollout mode and horizon three without a checkpoint switch.
- **When:** Resolve the training settings.
- **Expect:** checkpoint_steps is True.
- **Why:** Long differentiable forecasts need the declared default recomputation policy.

### RLC01i — test_relative_l2_can_be_selected_from_json

This test aims to verify that JSON can select the implemented relative-L2 objective.

Method: `RolloutConfigurationTests.test_relative_l2_can_be_selected_from_json`.

- **Given:** Rollout mode, horizon three and loss relative_l2.
- **When:** Resolve the configuration.
- **Expect:** The resolved loss remains relative_l2.
- **Why:** The configuration path must expose the same task objective as the Python adapter.

### RLC01j — test_relative_l2_plot_keeps_saved_values

This test aims to verify that relative-L2 plots preserve their recorded values and label.

Method: `RolloutConfigurationTests.test_relative_l2_plot_keeps_saved_values`.

- **Given:** CSV train loss 0.5 and validation loss 0.75 at epoch zero.
- **When:** Plot with loss relative_l2.
- **Expect:** The same numerical values and the axis label Relative L2 error.
- **Why:** Enabling the objective in JSON must not fail during final artifact rendering.

### RLC02a — test_campaign_propagates_rollout_recipe

This test aims to verify that every campaign fit uses the explicit 30-frame rollout recipe.

Method: `RolloutConfigurationTests.test_campaign_propagates_rollout_recipe`.

- **Given:** The checked-in 15-case four-model campaign with ten-frame histories.
- **When:** Expand its run configurations.
- **Expect:** Every run has rollout mode, horizon 30, checkpointing enabled and batch size four.
- **Why:** Model comparisons must use the same training sequence and batch interpretation.

### RLC02c — test_campaign_rejects_forecast_beyond_declared_frames

This test aims to verify that benchmark expansion rejects an impossible rollout before generation.

Method: `RolloutConfigurationTests.test_campaign_rejects_forecast_beyond_declared_frames`.

- **Given:** The 50-frame example with history ten and requested horizon 41.
- **When:** Expand the benchmark without executing simulations.
- **Expect:** ValueError identifying the need for at least 51 frames.
- **Why:** Dry-run validation must catch a costly campaign's impossible temporal request.

### RLC02b — test_prepared_campaign_has_exact_role_counts_in_every_fold

This test aims to verify that the campaign saves 512/256/256 whole-trajectory roles in all four folds.

Method: `PreparedCampaignFoldTests.test_prepared_campaign_has_exact_role_counts_in_every_fold`.

- **Given:** The example's 1,024-record group K-fold configuration, reduced to one small diffusion case.
- **When:** Prepare its actual Datum arrays and reload every saved fold.
- **Expect:** Four folds, each with 512 training, 256 validation and 256 test groups.
- **Why:** Every fit needs the declared population sizes, not only the fit using fold zero.

### RLC02d — test_prepared_campaign_roles_are_disjoint_in_every_fold

This test aims to verify that each saved campaign fold separates scientific groups between roles.

Method: `PreparedCampaignFoldTests.test_prepared_campaign_roles_are_disjoint_in_every_fold`.

- **Given:** Four saved folds over the campaign's 1,024 trajectories.
- **When:** Compare training, validation and test group sets within each fold.
- **Expect:** Every pair of role sets has an empty intersection.
- **Why:** Frames from a training trajectory must never enter that fit's validation or test set.

### RLC02e — test_prepared_campaign_tests_each_group_once

This test aims to verify that the campaign rotates every scientific group through test exactly once.

Method: `PreparedCampaignFoldTests.test_prepared_campaign_tests_each_group_once`.

- **Given:** The prepared four-fold campaign and its complete scientific catalog.
- **When:** Collect test group memberships across all saved folds.
- **Expect:** Each of the 1,024 catalog group IDs occurs exactly once.
- **Why:** Repeating a fixed holdout would leave most trajectories without an out-of-training forecast.

### RLC02f — test_prepared_campaign_validates_each_group_once

This test aims to verify that the campaign rotates every scientific group through validation exactly once.

Method: `PreparedCampaignFoldTests.test_prepared_campaign_validates_each_group_once`.

- **Given:** The prepared four-fold campaign and its complete scientific catalog.
- **When:** Collect validation group memberships across all saved folds.
- **Expect:** Each of the 1,024 catalog group IDs occurs exactly once.
- **Why:** Cyclic validation should not silently reuse the same checkpoint-selection trajectories in every fold.

### RLC02g — test_published_campaign_workers_select_all_saved_folds

This test aims to verify that published campaign worker configurations select their own saved fold.

Method: `PreparedCampaignFoldTests.test_published_campaign_workers_select_all_saved_folds`.

- **Given:** Four FNO worker configurations published alongside one shared preparation.
- **When:** Read the fold selection from each published worker's config.json.
- **Expect:** Worker names end in fold-0 through fold-3 and resolve to those four respective fold indices.
- **Why:** Correct split files alone are insufficient if every worker trains against fold zero.

## test_rollout_run.py

### RLR01a — test_joint_roles_have_different_sample_units

This test aims to verify that configured rollout selects one train sequence and all validation windows.

Method: `RolloutDataWiringTests.test_joint_roles_have_different_sample_units`.

- **Given:** One four-frame trajectory in each role, history two and horizon two.
- **When:** Construct joint datasets.
- **Expect:** One training sequence targets frames two and three; two validation windows target them separately.
- **Why:** Enabling rollout must not silently replace the existing validation task.

### RLR01b — test_test_fields_are_never_sliced_for_joint_training

This test aims to verify that joint data construction never reads test fields.

Method: `RolloutDataWiringTests.test_test_fields_are_never_sliced_for_joint_training`.

- **Given:** A test record whose fields raise immediately on access.
- **When:** Construct training and validation datasets.
- **Expect:** Both datasets are created without triggering the test sentinel.
- **Why:** Held-out test observations must not enter either fitting or checkpoint selection.

### RLR01c — test_changing_validation_values_cannot_change_train_sequences

This test aims to verify that validation values cannot influence training sequences.

Method: `RolloutDataWiringTests.test_changing_validation_values_cannot_change_train_sequences`.

- **Given:** Two catalogs differing only by adding 10000 to every validation value.
- **When:** Build the joint datasets from each catalog.
- **Expect:** Training inputs and targets are exactly equal.
- **Why:** Mixing roles before constructing sequences would leak held-out observations.

### RLR01d — test_group_conflict_fails_before_any_field_access

This test aims to verify that joint data construction rechecks saved group separation before fields.

Method: `RolloutDataWiringTests.test_group_conflict_fails_before_any_field_access`.

- **Given:** A saved fold whose validation references were deliberately mutated to include a training group.
- **When:** Construct datasets from unreadable record fields.
- **Expect:** ValueError for group overlap rather than any sentinel field access.
- **Why:** Rollout wiring must retain the existing defense against related trajectories crossing roles.

### RLR01e — test_validation_physical_units_must_match_training

This test aims to verify that separately sliced roles must agree on physical units.

Method: `RolloutDataWiringTests.test_validation_physical_units_must_match_training`.

- **Given:** Training uses unit 1 and validation uses unit m.
- **When:** Build rollout training and one-step validation datasets.
- **Expect:** ValueError identifying different channels, grid or units.
- **Why:** Separate slicing calls must not bypass cross-role scientific-field consistency.

### RLR01f — test_train_only_selection_does_not_read_validation_fields

This test aims to verify that train-only data selection does not read either held-out role.

Method: `RolloutDataWiringTests.test_train_only_selection_does_not_read_validation_fields`.

- **Given:** Both validation and test fields deliberately raise on access.
- **When:** Select only training sequences.
- **Expect:** One training sample is constructed without field access failures.
- **Why:** Train-only stages must not require held-out observations for slicing.

### RLR02a — test_joint_optimizer_steps_count_trajectory_batches

This test aims to verify that configured rollout updates once for a two-trajectory batch.

Method: `ConfiguredRolloutRunTests.test_joint_optimizer_steps_count_trajectory_batches`.

- **Given:** Two training trajectories, three forecast frames each and batch size two.
- **When:** Complete one joint epoch for FNO and LFNO.
- **Expect:** Each result reports global_step one, rather than three window updates.
- **Why:** Rollout batch size must count complete sequences, not flattened target frames.

### RLR02b — test_metadata_distinguishes_sequence_and_window_shapes

This test aims to verify that run metadata records role-specific sample units and shapes.

Method: `ConfiguredRolloutRunTests.test_metadata_distinguishes_sequence_and_window_shapes`.

- **Given:** Joint rollout history two and horizon three on scalar 8-by-8 fields.
- **When:** Read the actual run.json data summary.
- **Expect:** Train has two trajectory samples with targets (3,1,8,8); validation has six windows with targets (1,8,8).
- **Why:** Saved provenance must make differing train and validation batch semantics explicit.

### RLR02c — test_saved_sample_identities_match_only_their_roles

This test aims to verify that every saved rollout sample belongs exclusively to its declared role.

Method: `ConfiguredRolloutRunTests.test_saved_sample_identities_match_only_their_roles`.

- **Given:** Real generated preparations with distinct train, validation and test memberships.
- **When:** Compare the recorded sample manifest with each saved fold role.
- **Expect:** Sample record and group IDs exactly cover their own role and never a different role.
- **Why:** Complete run wiring must retain the slicer's scientific identity protection.

### RLR02d — test_csv_saves_sums_and_per_step_training_components

This test aims to verify that configured rollout persists explicitly reduced loss components.

Method: `ConfiguredRolloutRunTests.test_csv_saves_sums_and_per_step_training_components`.

- **Given:** Three-step FNO and LFNO fits with saved CSV metrics.
- **When:** Read each epoch's summed and per-step training values.
- **Expect:** Every summed component equals three times its per-step mean within float32 tolerance.
- **Why:** Logged means must not silently change the summed objective used for optimization.

### RLR02e — test_selected_checkpoint_uses_independent_one_step_validation

This test aims to verify that checkpoint selection still uses all one-step validation windows.

Method: `ConfiguredRolloutRunTests.test_selected_checkpoint_uses_independent_one_step_validation`.

- **Given:** Completed FNO and LFNO rollout experiments with saved best checkpoints.
- **When:** Reload each checkpoint and independently average its one-step objective on validation windows.
- **Expect:** The result equals best_validation_loss within float32 reduction tolerance.
- **Why:** Wiring rollout must not replace or contaminate the requested validation criterion.

### RLR02f — test_pretraining_remains_train_only_one_step

This test aims to verify that transport pretraining keeps all train windows despite joint rollout mode.

Method: `ConfiguredRolloutRunTests.test_pretraining_remains_train_only_one_step`.

- **Given:** LFNO with one transport epoch before a three-frame joint rollout.
- **When:** Read pretraining's actual sample manifest and completed result.
- **Expect:** Only train exists, it has six one-step windows, and pretraining performs three batch updates.
- **Why:** Warm-up must not consume validation data or silently adopt the joint rollout objective.

### RLR02g — test_checkpoints_retain_training_rollout_settings

This test aims to verify that saved model checkpoints retain the exact rollout policy.

Method: `ConfiguredRolloutRunTests.test_checkpoints_retain_training_rollout_settings`.

- **Given:** Real configured FNO and LFNO training checkpoints.
- **When:** Inspect training_configuration in each saved checkpoint.
- **Expect:** mode rollout, horizon three and checkpoint_steps True agree with the portable JSON.
- **Why:** Later model reconstruction and resume must know the sequence objective that produced weights.

### RLR02h — test_rollout_plot_names_different_temporal_reductions

This test aims to verify that saved rollout plots identify the distinct train and validation reductions.

Method: `ConfiguredRolloutRunTests.test_rollout_plot_names_different_temporal_reductions`.

- **Given:** Real metrics from a completed three-frame rollout fit.
- **When:** Render the plot with figure saving intercepted to inspect its labels.
- **Expect:** Train is labeled a forecast-step sum and validation a one-step mean.
- **Why:** Presenting both curves as comparable mean errors would misstate their scales.

### RLR03a — test_failed_pretraining_restores_rollout_mode

This test aims to verify that a failed transport stage restores the requested joint data mode.

Method: `RolloutFailureTests.test_failed_pretraining_restores_rollout_mode`.

- **Given:** A rollout data module and a pretraining Trainer deliberately failing in fit.
- **When:** Execute transport pretraining and propagate the intentional failure.
- **Expect:** The data module returns to rollout mode.
- **Why:** A failure must not leave later reuse silently slicing one-step training windows.

### RLR03b — test_insufficient_training_frames_fail_before_fit

This test aims to verify that configured rollout refuses an impossible horizon before generation.

Method: `RolloutFailureTests.test_insufficient_training_frames_fail_before_fit`.

- **Given:** Five-frame trajectories, history two and requested horizon four.
- **When:** Run the experiment.
- **Expect:** ValueError describing six required frames and no output directory.
- **Why:** The runner must not spend simulation time on an impossible sequence request.

### RLR04a — test_shared_worker_uses_configured_rollout

This test aims to verify that the shared-data benchmark worker fits trajectory rollouts.

Method: `SharedRolloutBenchmarkTests.test_shared_worker_uses_configured_rollout`.

- **Given:** One small shared diffusion preparation and FNO with history two and horizon three.
- **When:** Publish the benchmark config and train its worker.
- **Expect:** One update from two trajectory samples and an owned completed result referencing the shared data.
- **Why:** Standalone runner support alone would leave the all-problems campaign on the old path.

### RLR05a — test_distributed_rollout_counts_synchronized_updates

This test aims to verify that two distributed launch paths perform the intended rollout update count.

Method: `DistributedRolloutRunTests.test_distributed_rollout_counts_synchronized_updates`.

- **Given:** Two training trajectories, two CPU ranks, batch size one and three forecast frames.
- **When:** Fit LFNO through transport pretraining and one joint epoch with activation checkpointing.
- **Expect:** Both launchers report one joint update and world size two.
- **Why:** Forecast steps must not become separate optimizer updates or unsynchronized local fits.

### RLR05b — test_distributed_rollout_replicas_remain_equal

This test aims to verify that checkpointed rollout backward synchronizes all model replicas.

Method: `DistributedRolloutRunTests.test_distributed_rollout_replicas_remain_equal`.

- **Given:** Two ranks process different trajectory sequences after transport pretraining.
- **When:** Compare final parameter digests recorded by actual callbacks for both launchers.
- **Expect:** Every rank has exactly the same complete parameter digest.
- **Why:** Successful process completion alone does not establish correct DDP gradient synchronization.

### RLR05c — test_distributed_two_stage_run_prepares_data_once

This test aims to verify that distributed rollout and pretraining share one rank-zero preparation.

Method: `DistributedRolloutRunTests.test_distributed_two_stage_run_prepares_data_once`.

- **Given:** Both stages run under Lightning-owned or external torchrun workers.
- **When:** Inspect the instrumented actual generation calls.
- **Expect:** Exactly one preparation call, from global rank zero, per experiment.
- **Why:** The new training mode must not regenerate data for each stage or rank.

## test_rollout_training.py

### RLT01a — test_default_mode_preserves_one_step_training

This test aims to verify that OperatorModule still defaults to one-step training.

Method: `RolloutModeConfigurationTests.test_default_mode_preserves_one_step_training`.

- **Given:** A scalar model and no rollout settings.
- **When:** Construct OperatorModule.
- **Expect:** mode is one_step, horizon is None and checkpoint_steps is True.
- **Why:** Existing paired-frame callers must not silently become sequence trainers.

### RLT01b — test_mode_requires_an_explicit_supported_name

This test aims to verify that OperatorModule rejects unsupported training mode names.

Method: `RolloutModeConfigurationTests.test_mode_requires_an_explicit_supported_name`.

- **Given:** Modes None, True, rollout_training, an empty string or a list.
- **When:** Construct OperatorModule.
- **Expect:** ValueError identifies mode.
- **Why:** An ambiguous mode must not silently choose a different optimization task.

### RLT01c — test_rollout_horizon_requires_an_explicit_integer

This test aims to verify that rollout mode requires an integer horizon.

Method: `RolloutModeConfigurationTests.test_rollout_horizon_requires_an_explicit_integer`.

- **Given:** Horizons None, True, 3.0 or the string 3.
- **When:** Construct a rollout OperatorModule.
- **Expect:** TypeError identifies horizon.
- **Why:** Forecast length must be explicit and cannot be guessed from each batch.

### RLT01d — test_rollout_horizon_must_be_positive

This test aims to verify that rollout mode rejects nonpositive horizons.

Method: `RolloutModeConfigurationTests.test_rollout_horizon_must_be_positive`.

- **Given:** Horizons zero and minus one.
- **When:** Construct a rollout OperatorModule.
- **Expect:** ValueError identifies horizon.
- **Why:** Every rollout training sample must contribute at least one forecast loss.

### RLT01e — test_one_step_mode_rejects_a_rollout_horizon

This test aims to verify that one-step mode rejects a supplied horizon.

Method: `RolloutModeConfigurationTests.test_one_step_mode_rejects_a_rollout_horizon`.

- **Given:** One-step mode with horizon three.
- **When:** Construct OperatorModule.
- **Expect:** ValueError explains that horizon requires rollout mode.
- **Why:** An ignored horizon would misrepresent the requested training objective.

### RLT01f — test_checkpoint_setting_requires_a_boolean

This test aims to verify that OperatorModule requires a boolean checkpoint setting.

Method: `RolloutModeConfigurationTests.test_checkpoint_setting_requires_a_boolean`.

- **Given:** checkpoint_steps set to None, zero, one or a string.
- **When:** Construct a rollout OperatorModule.
- **Expect:** TypeError identifies checkpoint_steps.
- **Why:** Saving an implicitly coerced switch would obscure memory and recomputation behavior.

### RLT02a — test_training_step_returns_the_temporal_sum

This test aims to verify that training_step optimizes summed forecast losses.

Method: `RolloutTrainingDispatchTests.test_training_step_returns_the_temporal_sum`.

- **Given:** A model doubling one through three steps against zero targets.
- **When:** Call training_step in rollout mode.
- **Expect:** The returned MSE is 4 + 16 + 64 = 84, not its time average.
- **Why:** Lightning must optimize the declared rollout objective rather than one final frame.

### RLT02b — test_training_step_keeps_gradients_through_feedback

This test aims to verify that training_step preserves the entire rollout graph.

Method: `RolloutTrainingDispatchTests.test_training_step_keeps_gradients_through_feedback`.

- **Given:** Scale a=2, input one, three zero targets and loss a^2+a^4+a^6.
- **When:** Backpropagate the loss returned by rollout training_step.
- **Expect:** The scalar derivative is 2a+4a^3+6a^5 = 228.
- **Why:** Detaching earlier forecasts would silently change the training recipe.

### RLT02c — test_training_step_rejects_a_mismatched_horizon_before_forward

This test aims to verify that training_step rejects a changed sequence length.

Method: `RolloutTrainingDispatchTests.test_training_step_rejects_a_mismatched_horizon_before_forward`.

- **Given:** Configured horizon three but only two future targets.
- **When:** Call training_step with a mocked model that must not run.
- **Expect:** ValueError identifies horizon and the model is never called.
- **Why:** Varying the forecast sum would change loss scale and invalidate saved settings.

### RLT02d — test_training_step_requires_an_input_target_pair

This test aims to verify that rollout training_step requires a two-item batch.

Method: `RolloutTrainingDispatchTests.test_training_step_requires_an_input_target_pair`.

- **Given:** None, an empty list, a one-item tuple or a dictionary as batch.
- **When:** Call training_step with a model that must not run.
- **Expect:** ValueError identifies the batch pair before model execution.
- **Why:** Incorrect loader output must not reach an operator with guessed fields.

### RLT02e — test_training_step_rejects_one_frame_targets_in_rollout_mode

This test aims to verify that rollout training_step requires a target time axis.

Method: `RolloutTrainingDispatchTests.test_training_step_rejects_one_frame_targets_in_rollout_mode`.

- **Given:** A BCHW target tensor instead of (batch, horizon, channels, height, width).
- **When:** Call rollout training_step with a model that must not run.
- **Expect:** ValueError describes the five-axis target shape before forward.
- **Why:** A spatial dimension must never be mistaken for the forecast horizon.

### RLT02f — test_training_step_passes_the_saved_checkpoint_policy

This test aims to verify that training_step uses its saved checkpoint_steps setting.

Method: `RolloutTrainingDispatchTests.test_training_step_passes_the_saved_checkpoint_policy`.

- **Given:** Rollout modules configured with checkpoint_steps False and True.
- **When:** Call training_step while observing rollout_objective's arguments.
- **Expect:** Each call receives exactly its configured boolean.
- **Why:** Configuration must control the actual activation-memory policy.

### RLT02g — test_training_step_logs_summed_and_per_step_components

This test aims to verify that rollout training logs every raw term and its time mean.

Method: `RolloutTrainingDispatchTests.test_training_step_logs_summed_and_per_step_components`.

- **Given:** Two forecasts whose task, alignment and velocity sums are 20, 45 and 80, with weights 0.2 and 0.001; the weighted total is 29.08.
- **When:** Call training_step on an LFNO diagnostic forward with mocked logging.
- **Expect:** Four train metrics retain those sums and four *_per_step metrics divide by two.
- **Why:** Task and transport behavior must remain inspectable independently of forecast length.

### RLT02h — test_rollout_logs_use_trajectory_weighting_and_rank_synchronization

This test aims to verify that rollout epoch logs count trajectories and synchronize ranks.

Method: `RolloutTrainingDispatchTests.test_rollout_logs_use_trajectory_weighting_and_rank_synchronization`.

- **Given:** Two trajectories with three future frames each.
- **When:** Call rollout training_step while recording log options.
- **Expect:** Every metric uses batch_size=2, on_epoch=True, on_step=False and sync_dist=True.
- **Why:** Counting six frames as six independent samples would distort partial-batch epoch means.

### RLT02i — test_rollout_mode_keeps_validation_one_step

This test aims to verify that rollout mode preserves the one-step validation objective.

Method: `RolloutTrainingDispatchTests.test_rollout_mode_keeps_validation_one_step`.

- **Given:** A scale-two rollout module with horizon three and one-frame zero targets.
- **When:** Call validation_step with input one.
- **Expect:** val_loss is 4 with four one-step metrics and no per-step rollout metrics.
- **Why:** Checkpoint selection and validation scheduling must retain their established meaning.

### RLT02j — test_validation_rejects_rollout_targets

This test aims to verify that validation_step rejects sequence targets.

Method: `RolloutTrainingDispatchTests.test_validation_rejects_rollout_targets`.

- **Given:** A rollout module and five-axis future-sequence targets.
- **When:** Call validation_step with a model that must not run.
- **Expect:** ValueError before model execution.
- **Why:** Accidentally routing the training sequence loader into validation must fail visibly.

### RLT03a — test_lightning_applies_the_analytical_rollout_gradient

This test aims to verify that Lightning updates parameters from the full rollout derivative.

Method: `RolloutLightningFitTests.test_lightning_applies_the_analytical_rollout_gradient`.

- **Given:** Scale two, three zero targets, and an SGD optimizer with learning rate 0.001.
- **When:** Fit one batch for one epoch with activation checkpointing enabled.
- **Expect:** The scalar becomes 2 - 0.001*228 = 1.772 within float32 rounding.
- **Why:** A correct standalone objective must also reach Lightning's automatic backward and step.

### RLT03b — test_lightning_weights_rollout_epoch_metrics_by_trajectory_count

This test aims to verify that Lightning computes trajectory-weighted rollout epoch means.

Method: `RolloutLightningFitTests.test_lightning_weights_rollout_epoch_metrics_by_trajectory_count`.

- **Given:** Three trajectories starting at 1, 2 and 3, scale one, three zero targets, batches of two and one, and a zero-learning-rate optimizer to hold predictions fixed.
- **When:** Fit one epoch and read train_loss.
- **Expect:** The epoch mean is 3*(1+4+9)/3 = 14 rather than the unweighted batch mean 17.25.
- **Why:** The final short trajectory batch must not receive the same weight as a full batch.

### RLT03c — test_lightning_fits_each_operator_family_with_rollout

This test aims to verify that Lightning can optimize every operator family through feedback.

Method: `RolloutLightningFitTests.test_lightning_fits_each_operator_family_with_rollout`.

- **Given:** Tiny FNO, SNO, LSNO and LFNO models; two-frame forecasts; nonzero transport coefficients for Lagrangian models; and independent one-step validation pairs.
- **When:** Fit each model for one CPU epoch with checkpointed rollout training.
- **Expect:** At least one parameter changes and both train_loss and val_loss stay finite.
- **Why:** Native complex spectral parameters and transport diagnostics must work in the actual loop.

### RLT04a — test_checkpoint_restores_rollout_settings

This test aims to verify that checkpoint loading restores the rollout training declaration.

Method: `RolloutCheckpointTests.test_checkpoint_restores_rollout_settings`.

- **Given:** A trained rollout checkpoint with horizon three and activation checkpointing disabled.
- **When:** Load it into a newly supplied scalar model without setting overrides.
- **Expect:** mode, horizon and checkpoint_steps retain their saved values.
- **Why:** Reconstructed training must use the same sequence length and memory policy.

### RLT04b — test_checkpoint_rejects_a_changed_mode

This test aims to verify that checkpoint loading rejects a changed training mode.

Method: `RolloutCheckpointTests.test_checkpoint_rejects_a_changed_mode`.

- **Given:** Saved rollout settings and a new one-step module.
- **When:** Call the checkpoint-load hook.
- **Expect:** ValueError identifies mode.
- **Why:** Full resume must not silently replace sequence optimization with paired-frame training.

### RLT04c — test_checkpoint_rejects_a_changed_horizon

This test aims to verify that full Lightning resume rejects a changed horizon.

Method: `RolloutCheckpointTests.test_checkpoint_rejects_a_changed_horizon`.

- **Given:** A trained horizon-three checkpoint and a new rollout module with horizon two.
- **When:** Resume Trainer.fit from that checkpoint.
- **Expect:** ValueError identifies horizon before training continues.
- **Why:** Full resume must retain the accumulated forecast objective's length and scale.

### RLT04d — test_checkpoint_rejects_a_changed_activation_checkpoint_policy

This test aims to verify that checkpoint loading rejects changed activation checkpointing.

Method: `RolloutCheckpointTests.test_checkpoint_rejects_a_changed_activation_checkpoint_policy`.

- **Given:** Saved checkpoint_steps=False and a new module with checkpoint_steps=True.
- **When:** Call the checkpoint-load hook.
- **Expect:** ValueError identifies checkpoint_steps.
- **Why:** Full resume must not silently change the recorded execution policy.

### RLT04e — test_checkpoint_requires_each_saved_rollout_setting

This test aims to verify that checkpoint loading requires explicit saved rollout settings.

Method: `RolloutCheckpointTests.test_checkpoint_requires_each_saved_rollout_setting`.

- **Given:** A one-step checkpoint missing mode, horizon or checkpoint_steps.
- **When:** Call the checkpoint-load hook for each missing setting.
- **Expect:** ValueError identifies that setting, including a missing None-valued horizon.
- **Why:** Missing provenance must not be silently treated as an explicitly chosen default.

### RLT04f — test_full_rollout_resume_matches_uninterrupted_optimization

This test aims to verify that full rollout resume reproduces uninterrupted CPU updates.

Method: `RolloutCheckpointTests.test_full_rollout_resume_matches_uninterrupted_optimization`.

- **Given:** Identical scale-two modules, fixed sequence loaders and AdamW at learning rate 0.001.
- **When:** Compare three uninterrupted epochs with one epoch followed by a checkpoint resume to three.
- **Expect:** Final scalar weights match exactly and the optimizer step count is three.
- **Why:** Saving only model weights would lose the optimizer moments needed for training replay.

## test_decay_policy.py

### OP03a — test_unknown_decay_policy_is_rejected

This test aims to verify that optimizer_config rejects unknown decay policies.

Method: `DecayConfigurationTests.test_unknown_decay_policy_is_rejected`.

- **Given:** Adam and AdamW with decay_policy='none', 'All', '', None, True or a list.
- **When:** Resolve each optimizer configuration.
- **Expect:** ValueError naming decay_policy for every value.
- **Why:** A misspelled policy must not silently change which parameters are regularized.

### OP03b — test_weight_decay_requires_real_numbers_for_both_optimizers

This test aims to verify that optimizer_config rejects ambiguous decay coefficient types.

Method: `DecayConfigurationTests.test_weight_decay_requires_real_numbers_for_both_optimizers`.

- **Given:** Adam and AdamW with weight_decay=True, '0.2', None or a complex number.
- **When:** Resolve each configuration.
- **Expect:** TypeError naming weight_decay.
- **Why:** Coupled and decoupled coefficients must both be explicit real numbers.

### OP03c — test_weight_decay_is_finite_and_nonnegative_for_both_optimizers

This test aims to verify that optimizer_config refuses negative or nonfinite decay.

Method: `DecayConfigurationTests.test_weight_decay_is_finite_and_nonnegative_for_both_optimizers`.

- **Given:** Adam and AdamW with decay -0.1, NaN or either infinity.
- **When:** Resolve each configuration.
- **Expect:** ValueError naming weight_decay.
- **Why:** Neither anti-regularization nor nonfinite optimizer updates are supported.

### OP03d — test_json_roundtrip_preserves_each_optimizer_decay_policy

This test aims to verify that portable JSON retains the selected optimizer and decay policy.

Method: `DecayConfigurationTests.test_json_roundtrip_preserves_each_optimizer_decay_policy`.

- **Given:** Each Adam/AdamW and all/selective combination with weight_decay=0.2.
- **When:** Resolve a JSON request, save its portable settings and reload them.
- **Expect:** The optimizer name, coefficient and policy remain exactly as requested.
- **Why:** Moving or replaying an experiment must not change its regularization rule.

### OP03e — test_benchmark_expansion_preserves_selected_decay_policy

This test aims to verify that expand_benchmark passes decay settings to every fit.

Method: `DecayConfigurationTests.test_benchmark_expansion_preserves_selected_decay_policy`.

- **Given:** A two-history diffusion benchmark selecting Adam with all-parameter decay 0.2.
- **When:** Expand the benchmark without preparing data or training.
- **Expect:** Both fit configurations retain Adam, weight_decay=0.2 and decay_policy='all'.
- **Why:** A campaign must not override a shared optimization recipe while expanding runs.

### OP04a — test_adam_couples_decay_to_gradient_and_moments

This test aims to verify that Adam adds decay to the gradient before updating moments.

Method: `DecayMathematicsTests.test_adam_couples_decay_to_gradient_and_moments`.

- **Given:** A float64 scalar equal to 2, zero task gradient, lr=0.1 and decay=0.2.
- **When:** Perform one all-parameter Adam step.
- **Expect:** Weight 2-0.1*0.4/(0.4+1e-8), first moment 0.04 and second moment 0.00016 within 1e-14.
- **Why:** Coupled Adam must not accidentally use AdamW's multiplicative shrinkage.

### OP04b — test_adam_coupled_decay_updates_complex_components

This test aims to verify that Adam applies coupled decay independently to complex components.

Method: `DecayMathematicsTests.test_adam_coupled_decay_updates_complex_components`.

- **Given:** A complex128 matrix equal to 2-3j, zero task gradient, lr=0.1 and decay=0.2.
- **When:** Perform one Adam step with all-parameter decay.
- **Expect:** Real part 2-0.1*0.4/(0.4+1e-8) and imaginary part -3+0.1*0.6/(0.6+1e-8), within 1e-14.
- **Why:** Fourier weights must retain both components and the coupled optimization rule.

### OP04c — test_all_policy_decays_every_parameter_category

This test aims to verify that the all policy assigns decay to every trainable parameter category.

Method: `DecayMathematicsTests.test_all_policy_decays_every_parameter_category`.

- **Given:** A matrix, scalar, vector, matrix-shaped bias and LayerNorm affine parameters.
- **When:** Construct Adam and AdamW with decay_policy='all' and weight_decay=0.2.
- **Expect:** Every supplied parameter identity receives decay 0.2.
- **Why:** The all policy must not retain selective exemptions under either optimizer.

### OP04d — test_selective_adam_exempts_biases_normalization_and_gates

This test aims to verify that selective Adam exempts biases, normalization and scalar/vector gates.

Method: `DecayMathematicsTests.test_selective_adam_exempts_biases_normalization_and_gates`.

- **Given:** A matrix, scalar, vector, matrix-shaped bias and LayerNorm affine parameters.
- **When:** Construct Adam with selective decay 0.2.
- **Expect:** Only the ordinary matrix receives 0.2; every other supplied parameter receives zero.
- **Why:** Selective parameter membership must have the same meaning for both decay algorithms.

### OP04e — test_shared_parameters_enter_each_optimizer_once

This test aims to verify that both decay policies register tied parameters only once.

Method: `DecayMathematicsTests.test_shared_parameters_enter_each_optimizer_once`.

- **Given:** Two module attributes referencing the same trainable matrix.
- **When:** Construct Adam and AdamW under all and selective policies.
- **Expect:** The combined parameter groups contain exactly one reference to that matrix.
- **Why:** Duplicate registration would apply repeated optimizer updates to shared weights.

### OP04f — test_frozen_parameters_never_enter_decay_groups

This test aims to verify that neither decay policy registers frozen parameters.

Method: `DecayMathematicsTests.test_frozen_parameters_never_enter_decay_groups`.

- **Given:** One trainable matrix and one frozen matrix.
- **When:** Construct Adam and AdamW under all and selective policies.
- **Expect:** Only the trainable matrix appears in optimizer groups.
- **Why:** Selecting all parameters for decay must still respect explicitly frozen weights.

### OP04g — test_adamw_all_policy_shrinks_a_scalar_without_changing_moments

This test aims to verify that AdamW all-parameter decay shrinks scalar gates outside its moments.

Method: `DecayMathematicsTests.test_adamw_all_policy_shrinks_a_scalar_without_changing_moments`.

- **Given:** A float64 scalar equal to 2, zero task gradient, lr=0.1 and decay=0.2.
- **When:** Perform one AdamW step with decay_policy='all'.
- **Expect:** The scalar becomes 1.96 within 1e-14 and both optimizer moments remain zero.
- **Why:** Removing an exemption must preserve AdamW's decoupled regularization mathematics.

### OP04h — test_zero_decay_preserves_parameters_with_zero_task_gradients

This test aims to verify that zero weight decay disables regularization under every policy.

Method: `DecayMathematicsTests.test_zero_decay_preserves_parameters_with_zero_task_gradients`.

- **Given:** Each documented parameter category with zero task gradients and weight_decay=0.
- **When:** Step Adam and AdamW under all and selective policies.
- **Expect:** Every parameter remains exactly equal to its initial value.
- **Why:** An explicit zero must remain a valid ablation regardless of parameter selection.

### OP04o — test_absent_gradient_skips_decay_and_optimizer_state

This test aims to verify that an unused parameter receives no decay update when its gradient is absent.

Method: `DecayMathematicsTests.test_absent_gradient_skips_decay_and_optimizer_state`.

- **Given:** A trainable matrix of ones with grad=None and weight_decay=0.2.
- **When:** Step Adam and AdamW under all and selective policies.
- **Expect:** The matrix stays exactly one and no optimizer state is allocated for it.
- **Why:** Parameters unused by a task must not be decayed merely because they were registered.

### OP04i — test_decay_policy_resume_matches_uninterrupted_optimizer_progress

This test aims to verify that decay-policy checkpoints resume the exact optimizer and scheduler trajectory.

Method: `DecayResumeTests.test_decay_policy_resume_matches_uninterrupted_optimizer_progress`.

- **Given:** Adam and AdamW with all or selective decay 0.2, a kernel and bias, and StepLR period two.
- **When:** Compare four uninterrupted epochs with two epochs followed by a checkpoint and two resumed epochs.
- **Expect:** Weights, optimizer moments, scheduler state and eight completed updates match exactly on CPU.
- **Why:** Restoring the selected groups and their state is required to continue the same experiment.

### OP04j — test_checkpoint_rejects_changed_decay_policy

This test aims to verify that OperatorModule refuses a checkpoint with a changed decay policy.

Method: `DecayResumeTests.test_checkpoint_rejects_changed_decay_policy`.

- **Given:** Adam and AdamW checkpoints saved with all-parameter decay 0.2.
- **When:** Load each into an otherwise matching module requesting selective decay.
- **Expect:** ValueError naming optimizer configuration.
- **Why:** Resuming with new parameter exemptions would change regularization silently.

### OP04k — test_saved_fit_records_the_executed_optimizer_policy

This test aims to verify that a completed fit records its optimizer policy in configuration and checkpoint artifacts.

Method: `SavedDecayExperimentTests.test_saved_fit_records_the_executed_optimizer_policy`.

- **Given:** A tiny generated FNO experiment with Adam all-parameter decay 0.2 and StepLR.
- **When:** Complete one CPU epoch and inspect config.json, run.json and the last checkpoint.
- **Expect:** Every artifact preserves the requested optimizer settings and saved optimizer groups have decay 0.2.
- **Why:** Evaluation and continuation must identify the regularization rule actually used to fit the weights.

### OP04l — test_saved_fit_records_gradient_clipping

This test aims to verify that experiment artifacts preserve the requested gradient clipping threshold.

Method: `SavedDecayExperimentTests.test_saved_fit_records_gradient_clipping`.

- **Given:** A completed tiny CPU fit requesting gradient_clip_val=0.7.
- **When:** Read its saved config.json and run.json configuration.
- **Expect:** Both record gradient_clip_val=0.7.
- **Why:** Decay comparisons are not reproducible if their clipping setting is omitted from provenance.

### OP04m — test_saved_fit_records_early_stopping

This test aims to verify that experiment artifacts preserve the requested stopping criterion.

Method: `SavedDecayExperimentTests.test_saved_fit_records_early_stopping`.

- **Given:** A completed tiny CPU fit requesting patience=3 and min_delta=0.01.
- **When:** Read its saved config.json and run.json configuration.
- **Expect:** Both record those exact early-stopping settings.
- **Why:** Optimizer comparisons need the stopping rule as well as the maximum epoch budget.

### OP04n — test_saved_fit_reports_actual_optimizer_updates

This test aims to verify that result.json reports completed optimizer updates for the configured decay recipe.

Method: `SavedDecayExperimentTests.test_saved_fit_reports_actual_optimizer_updates`.

- **Given:** Two training trajectories with two one-step pairs each, batch size two and one CPU epoch.
- **When:** Read the completed fit's result.json and last checkpoint.
- **Expect:** Both record global_step=2.
- **Why:** Comparing only epoch budgets can hide different numbers of parameter updates.

## test_backbone_normalization.py

### BN01a — test_default_has_no_hidden_normalization

This test aims to verify that build_operator omits hidden normalization by default.

Method: `BackboneNormalizationTests.test_default_has_no_hidden_normalization`.

- **Given:** A two-block operator constructed without a norm argument.
- **When:** Inspect its hidden block normalization.
- **Expect:** The normalization collection is None.
- **Why:** The default architecture must preserve hidden amplitudes without normalizing them.

### BN01b — test_instance_norm_supplies_two_normalizations_per_block

This test aims to verify that build_operator enables both native normalization locations.

Method: `BackboneNormalizationTests.test_instance_norm_supplies_two_normalizations_per_block`.

- **Given:** A two-block operator with norm="instance_norm".
- **When:** Count its hidden normalization modules.
- **Expect:** Four modules, corresponding to the spectral and channel-MLP paths in each block.
- **Why:** Enabling only one location would implement a different architecture.

### BN01c — test_norm_rejects_nonstring_selectors_before_constructing_layers

This test aims to verify that build_operator rejects nonstring normalization selectors before allocating layers.

Method: `BackboneNormalizationTests.test_norm_rejects_nonstring_selectors_before_constructing_layers`.

- **Given:** Numeric, boolean, list and dictionary selectors plus a factory that fails if called.
- **When:** Build an operator with each selector.
- **Expect:** TypeError naming norm, and the factory is never called.
- **Why:** Invalid configuration must fail at the public boundary without side effects.

### BN01d — test_norm_rejects_unsupported_names_before_constructing_layers

This test aims to verify that build_operator rejects normalization names outside its supported pair.

Method: `BackboneNormalizationTests.test_norm_rejects_unsupported_names_before_constructing_layers`.

- **Given:** Empty, none, batch_norm and group_norm strings plus a factory that fails if called.
- **When:** Build an operator with each selector.
- **Expect:** ValueError naming norm, and the factory is never called.
- **Why:** Backend options must not become untested public behavior through unchecked forwarding.

### BN01e — test_each_norm_initializes_the_native_parameters_exactly

This test aims to verify that build_operator preserves native parameter initialization for either normalization choice.

Method: `BackboneNormalizationTests.test_each_norm_initializes_the_native_parameters_exactly`.

- **Given:** Wrapper and explicit native models initialized from seed 17 for each supported norm.
- **When:** Compare named parameters.
- **Expect:** Identical parameter names and exactly equal values.
- **Why:** Selecting normalization must not introduce new learned affine terms or alter initialization.

### BN01f — test_each_norm_matches_native_forward

This test aims to verify that build_operator computes the native forward result for either normalization choice.

Method: `BackboneNormalizationTests.test_each_norm_matches_native_forward`.

- **Given:** Equally initialized wrapper and native models and the same two-channel 8 by 6 input.
- **When:** Evaluate each supported norm.
- **Expect:** Exactly equal output fields.
- **Why:** The option must select native block computation without adding input or output normalization.

### BN01g — test_each_norm_matches_native_input_gradients

This test aims to verify that build_operator preserves native input gradients for either normalization choice.

Method: `BackboneNormalizationTests.test_each_norm_matches_native_input_gradients`.

- **Given:** Equally initialized models and independent differentiable copies of one input.
- **When:** Differentiate the mean squared output for each supported norm.
- **Expect:** Exactly equal finite input gradients.
- **Why:** Hidden normalization must remain connected to differentiable rollout feedback.

### BN01h — test_each_norm_matches_native_parameter_gradients

This test aims to verify that build_operator preserves native parameter gradients for either normalization choice.

Method: `BackboneNormalizationTests.test_each_norm_matches_native_parameter_gradients`.

- **Given:** Equally initialized models and the same input for each supported norm.
- **When:** Backpropagate the mean squared output.
- **Expect:** Every named parameter receives the same finite gradient as the native model.
- **Why:** Forward agreement alone does not prove that training optimizes the same architecture.

### BN01i — test_instance_norm_uses_each_sample_channel_spatial_statistics

This test aims to verify that the selected instance normalization uses separate spatial statistics for each sample and channel.

Method: `BackboneNormalizationTests.test_instance_norm_uses_each_sample_channel_spatial_statistics`.

- **Given:** Eight spatial fields with distinct offsets and scales in a two-sample, four-channel tensor.
- **When:** Apply a hidden normalization module.
- **Expect:** (x-spatial_mean)/sqrt(spatial_population_variance+1e-5) for each field.
- **Why:** Mixing samples or channels would change the scientific meaning; float32 reduction order allows rtol=1e-5 and atol=1e-6.

### BN01j — test_instance_norm_has_no_affine_or_running_state

This test aims to verify that the selected instance normalization owns no learned affine or running-statistic state.

Method: `BackboneNormalizationTests.test_instance_norm_has_no_affine_or_running_state`.

- **Given:** An instance-normalized operator.
- **When:** Inspect all normalization parameters and buffers.
- **Expect:** Both collections are empty.
- **Why:** A state-free normalization choice cannot be identified reliably from tensor checkpoint keys alone.

### BN01k — test_model_builders_inherit_the_unnormalized_default

This test aims to verify that the existing model builders and transport predictor inherit no hidden normalization.

Method: `BackboneNormalizationTests.test_model_builders_inherit_the_unnormalized_default`.

- **Given:** Small FNO, SNO, LSNO, LFNO and standalone transport-predictor models constructed through their existing APIs.
- **When:** Inspect every standard correction and transport operator's hidden normalization.
- **Expect:** Every normalization collection is None.
- **Why:** The shared default must reach each model family and both Lagrangian branches consistently.

### BN02a — test_standalone_checkpoint_restores_both_norm_choices

This test aims to verify that serialized standalone operators restore predictions for either normalization choice.

Method: `BackboneNormalizationTests.test_standalone_checkpoint_restores_both_norm_choices`.

- **Given:** An operator state serialized to an in-memory stream for each supported norm.
- **When:** Load that trusted state into a fresh operator with the same norm.
- **Expect:** Exactly equal predictions on the same input.
- **Why:** Saved experiments must reproduce the normalization used during training.

### BN02b — test_nested_checkpoint_restores_both_norm_choices

This test aims to verify that serialized parent modules restore each operator child's normalization.

Method: `BackboneNormalizationTests.test_nested_checkpoint_restores_both_norm_choices`.

- **Given:** A Sequential parent containing one operator for each supported norm.
- **When:** Serialize its ordinary state and strictly restore a matching parent with weights_only=True.
- **Expect:** Exactly equal parent predictions.
- **Why:** Recursive loading bypasses the child's public load_state_dict method.

### BN02c — test_standalone_checkpoint_rejects_a_changed_norm

This test aims to verify that operator loading rejects a different normalization even with nonstrict tensor loading.

Method: `BackboneNormalizationTests.test_standalone_checkpoint_rejects_a_changed_norm`.

- **Given:** A saved operator and a destination using the other supported norm.
- **When:** Load with strict=True or strict=False in both directions.
- **Expect:** ValueError naming norm or normalization.
- **Why:** Identical tensor keys must not hide a changed forward computation.

### BN02d — test_nested_checkpoint_rejects_a_changed_norm

This test aims to verify that parent loading rejects a child's changed normalization.

Method: `BackboneNormalizationTests.test_nested_checkpoint_rejects_a_changed_norm`.

- **Given:** Sequential parents whose operator children use different norms.
- **When:** Load one parent's state into the other in both directions and strict modes.
- **Expect:** ValueError naming norm or normalization.
- **Why:** Nested models need the same architecture protection as standalone models.

### BN02e — test_own_checkpoint_requires_its_normalization_extra_state

This test aims to verify that strict operator loading rejects a missing normalization declaration.

Method: `BackboneNormalizationTests.test_own_checkpoint_requires_its_normalization_extra_state`.

- **Given:** A Spectralop state with its _extra_state removed but native construction metadata retained.
- **When:** Strictly load it into the same architecture for either norm.
- **Expect:** RuntimeError identifying the missing _extra_state key.
- **Why:** Old or incomplete own states must not receive an inferred normalization policy.

### BN02f — test_native_checkpoint_imports_both_explicit_norm_choices

This test aims to verify that operator loading accepts native FNO states with a matching explicit normalization.

Method: `BackboneNormalizationTests.test_native_checkpoint_imports_both_explicit_norm_choices`.

- **Given:** Native FNO states whose construction metadata identifies FNO and declares either supported norm.
- **When:** Strictly load each state into an independently initialized matching operator.
- **Expect:** Exactly equal predictions to the native source.
- **Why:** Reusing native tensor layouts must retain checked backend checkpoint interoperability.

### BN02g — test_native_checkpoint_rejects_a_different_norm

This test aims to verify that native FNO import rejects a normalization mismatch.

Method: `BackboneNormalizationTests.test_native_checkpoint_rejects_a_different_norm`.

- **Given:** A native FNO state and a destination using the other supported norm.
- **When:** Import the native state in both directions.
- **Expect:** ValueError naming norm or normalization.
- **Why:** Native provenance must be checked before assigning meaning to otherwise identical tensor keys.

### BN02h — test_native_checkpoint_requires_an_explicit_norm

This test aims to verify that native FNO import refuses an unknown normalization choice.

Method: `BackboneNormalizationTests.test_native_checkpoint_requires_an_explicit_norm`.

- **Given:** A native state whose construction metadata has no norm key.
- **When:** Import it into an unnormalized operator.
- **Expect:** ValueError naming norm or normalization.
- **Why:** Missing provenance does not establish that the source used the current default.

### BN02i — test_checkpoint_metadata_records_the_selected_norm

This test aims to verify that operator checkpoints explicitly record their normalization choice.

Method: `BackboneNormalizationTests.test_checkpoint_metadata_records_the_selected_norm`.

- **Given:** An operator for each supported norm.
- **When:** Save standalone state.
- **Expect:** Version-one extra state and native construction metadata both contain the selected norm.
- **Why:** Both Spectralop replay and native reconstruction need an explicit architecture declaration.

### BN02j — test_extra_state_is_an_owned_snapshot

This test aims to verify that changing returned normalization metadata does not change an operator's configuration.

Method: `BackboneNormalizationTests.test_extra_state_is_an_owned_snapshot`.

- **Given:** An instance-normalized operator and its returned extra-state dictionary.
- **When:** Replace norm in that dictionary with None.
- **Expect:** A fresh extra-state dictionary still declares instance_norm.
- **Why:** Callers inspecting or editing saved metadata must not mutate the live model.

### BN02k — test_checkpoint_rejects_an_unknown_normalization_state_version

This test aims to verify that operator loading rejects an unknown normalization-state schema.

Method: `BackboneNormalizationTests.test_checkpoint_rejects_an_unknown_normalization_state_version`.

- **Given:** An operator state with extra-state version changed from one to two.
- **When:** Load it into an otherwise matching model.
- **Expect:** ValueError naming the configuration or version.
- **Why:** Future schema meanings must not be interpreted silently as the current declaration.

### BN02l — test_native_checkpoint_import_preserves_the_callers_mapping

This test aims to verify that importing a native state does not insert Spectralop metadata into the caller's mapping.

Method: `BackboneNormalizationTests.test_native_checkpoint_import_preserves_the_callers_mapping`.

- **Given:** A native FNO state with saved keys and a copy of its construction metadata.
- **When:** Import that state directly into a matching operator.
- **Expect:** The caller retains exactly its original keys and metadata.
- **Why:** The same native state may be reused for independent model comparisons.

### BN02m — test_nested_checkpoint_requires_the_child_normalization_declaration

This test aims to verify that strict parent loading requires its operator child's normalization declaration.

Method: `BackboneNormalizationTests.test_nested_checkpoint_requires_the_child_normalization_declaration`.

- **Given:** A parent state with the operator child's 0._extra_state entry removed.
- **When:** Strictly load it into a matching parent.
- **Expect:** RuntimeError identifying the missing 0._extra_state key.
- **Why:** Recursive restoration must not infer a child's unknown normalization from tensor shapes.

## test_rollout_evaluation.py

### RE01a — test_api_and_cli_default_to_frame_ten_and_thirty_predictions

This test aims to verify that evaluation has the same fixed default interval through the API and CLI.

Method: `EvaluationCriterionTests.test_api_and_cli_default_to_frame_ten_and_thirty_predictions`.

- **Given:** An existing case and a worker that records the forecast interval without loading models.
- **When:** Invoke the API and CLI without forecast settings.
- **Expect:** Both dispatch first forecast frame ten and horizon thirty.
- **Why:** A test protocol must not depend on which model histories have finished training.

### RE01b — test_api_and_cli_dispatch_an_explicit_forecast_interval

This test aims to verify that explicit forecast settings reach the case worker unchanged.

Method: `EvaluationCriterionTests.test_api_and_cli_dispatch_an_explicit_forecast_interval`.

- **Given:** An existing case and an explicit first forecast frame two with horizon three.
- **When:** Invoke the API and CLI with that interval.
- **Expect:** Both dispatch the interval two through four.
- **Why:** Configurable test intervals must use the same zero-based frame convention in both entry points.

### RE01c — test_first_forecast_frame_requires_a_nonnegative_integer

This test aims to verify that evaluation rejects an absent, fractional, boolean or negative forecast index.

Method: `EvaluationCriterionTests.test_first_forecast_frame_requires_a_nonnegative_integer`.

- **Given:** An existing case and None, 1.5, True or -1 as the first forecast frame.
- **When:** Evaluate each invalid index.
- **Expect:** A type or value error before the case worker runs.
- **Why:** Implicit conversion or inference would change the requested observation interval.

### RE01d — test_forecast_horizon_requires_a_positive_integer

This test aims to verify that evaluation rejects an absent, fractional, boolean or nonpositive horizon.

Method: `EvaluationCriterionTests.test_forecast_horizon_requires_a_positive_integer`.

- **Given:** An existing case and None, 1.5, True, zero or -1 as the horizon.
- **When:** Evaluate each invalid count.
- **Expect:** A type or value error before the case worker runs.
- **Why:** Evaluation must predict an explicit positive number of frames and never infer the remaining tail.

### RE01e — test_selection_rejects_different_validation_modes

This test aims to verify that family selection refuses one-step and rollout scores in the same ranking.

Method: `EvaluationCriterionTests.test_selection_rejects_different_validation_modes`.

- **Given:** Two FNO fits scored with different validation modes.
- **When:** Select the family checkpoint.
- **Expect:** A ValueError identifies differing validation criteria.
- **Why:** Errors from teacher-forced windows and recursive forecasts measure different behavior.

### RE01f — test_selection_rejects_different_validation_horizons

This test aims to verify that family selection refuses scores measured at different rollout lengths.

Method: `EvaluationCriterionTests.test_selection_rejects_different_validation_horizons`.

- **Given:** Two FNO fits scored over two and three predicted steps.
- **When:** Select the family checkpoint.
- **Expect:** A ValueError identifies differing validation criteria.
- **Why:** A short forecast can have a lower error merely because less prediction drift accumulated.

### RE01g — test_selection_rejects_different_task_losses

This test aims to verify that family selection refuses MSE and relative-L2 scores in the same ranking.

Method: `EvaluationCriterionTests.test_selection_rejects_different_task_losses`.

- **Given:** Two FNO fits whose task losses have different units and reductions.
- **When:** Select the family checkpoint.
- **Expect:** A ValueError identifies differing validation criteria.
- **Why:** Numerically smaller values from another objective do not identify a better model.

### RE01h — test_selection_rejects_different_alignment_weights

This test aims to verify that family selection refuses totals with different alignment coefficients.

Method: `EvaluationCriterionTests.test_selection_rejects_different_alignment_weights`.

- **Given:** Two LSNO fits with alignment coefficients 0.2 and 0.4.
- **When:** Select the family checkpoint.
- **Expect:** A ValueError identifies differing validation criteria.
- **Why:** Weighting the same auxiliary error differently changes the selected score.

### RE01i — test_selection_rejects_different_velocity_weights

This test aims to verify that family selection refuses totals with different velocity coefficients.

Method: `EvaluationCriterionTests.test_selection_rejects_different_velocity_weights`.

- **Given:** Two LFNO fits with velocity coefficients 0.001 and 0.01.
- **When:** Select the family checkpoint.
- **Expect:** A ValueError identifies differing validation criteria.
- **Why:** Different regularization weights make the recorded total losses incomparable.

### RE01j — test_matching_criteria_select_the_lowest_saved_validation_score

This test aims to verify that matching validation criteria rank fits by their saved validation score.

Method: `EvaluationCriterionTests.test_matching_criteria_select_the_lowest_saved_validation_score`.

- **Given:** Two FNO fits with the same criterion and scores 0.3 and 0.1.
- **When:** Select the family checkpoint without any test predictions.
- **Expect:** The fit with score 0.1 is selected.
- **Why:** Test errors must not influence checkpoint or family selection.

### RE01k — test_selection_rejects_different_rollout_origins

This test aims to verify that family selection refuses rollout scores beginning at different trajectory frames.

Method: `EvaluationCriterionTests.test_selection_rejects_different_rollout_origins`.

- **Given:** Two FNO fits with histories one and ten and the same two-step validation horizon.
- **When:** Select the family checkpoint.
- **Expect:** A ValueError identifies differing validation origins.
- **Why:** Forecasting frames one and two measures different targets from forecasting frames ten and eleven.

### RE02a — test_explicit_interval_limits_test_forecasts

This test aims to verify that the requested interval bounds actual test predictions.

Method: `SavedRolloutEvaluationTests.test_explicit_interval_limits_test_forecasts`.

- **Given:** A finished fit with history two, six-frame trajectories and validation horizon two.
- **When:** Evaluate first forecast frame two with horizon two.
- **Expect:** Every test record forecasts frames two and three only.
- **Why:** The evaluator must honor the explicit interval rather than continue to the trajectory end.

### RE02b — test_summary_records_validation_criterion_and_actual_forecast

This test aims to verify that evaluation summaries identify the validation criterion and forecast interval.

Method: `SavedRolloutEvaluationTests.test_summary_records_validation_criterion_and_actual_forecast`.

- **Given:** Finished FNO fits validated by mean relative L2 over two rollout steps.
- **When:** Read the two-step evaluation summary.
- **Expect:** It records val_loss, rollout, horizon two, zero transport weights and both forecast origins two.
- **Why:** Saved test scores must be interpretable without guessing the checkpoint-selection protocol.

### RE02c — test_test_horizon_is_independent_of_validation_horizon

This test aims to verify that an explicit test horizon is recorded beside the independent validation criterion.

Method: `SavedRolloutEvaluationTests.test_test_horizon_is_independent_of_validation_horizon`.

- **Given:** Fits selected with two-step rollout validation and a requested three-step test forecast.
- **When:** Read the comparison selection and test metrics.
- **Expect:** The output records forecast horizon three, validation horizon two, and three prediction leads.
- **Why:** A longer evaluation must remain distinguishable from the criterion that selected the checkpoint.

### RE02d — test_forecast_can_end_at_the_last_saved_frame

This test aims to verify that evaluation accepts an interval ending exactly at the trajectory boundary.

Method: `SavedRolloutEvaluationTests.test_forecast_can_end_at_the_last_saved_frame`.

- **Given:** Six-frame trajectories and a completed history-two fit.
- **When:** Forecast four frames beginning at frame two.
- **Expect:** Metrics include frames two, three, four and five without an out-of-bounds error.
- **Why:** The interval's exclusive endpoint may equal the saved frame count.

## test_rollout_validation.py

### RV01a — test_validation_mode_rejects_unknown_names

This test aims to verify that OperatorModule rejects unknown validation modes.

Method: `RolloutValidationTests.test_validation_mode_rejects_unknown_names`.

- **Given:** None, True, an empty string, a list or teacher as validation_mode.
- **When:** Construct the adapter.
- **Expect:** ValueError names validation_mode.
- **Why:** A misspelling must not silently change the checkpoint criterion.

### RV01b — test_validation_horizon_requires_an_integer

This test aims to verify that rollout validation requires an integer horizon.

Method: `RolloutValidationTests.test_validation_horizon_requires_an_integer`.

- **Given:** None, True, 3.0 or a string as validation_horizon.
- **When:** Construct the adapter with rollout validation.
- **Expect:** TypeError names validation_horizon.
- **Why:** Validation duration must be explicitly reproducible across checkpoints.

### RV01c — test_validation_horizon_requires_a_positive_count

This test aims to verify that rollout validation rejects nonpositive horizons.

Method: `RolloutValidationTests.test_validation_horizon_requires_a_positive_count`.

- **Given:** Zero or minus one forecast frames.
- **When:** Construct the adapter.
- **Expect:** ValueError names validation_horizon.
- **Why:** Empty forecasts cannot define an epoch selection score.

### RV01d — test_one_step_validation_rejects_a_horizon

This test aims to verify that one-step validation rejects an unused horizon.

Method: `RolloutValidationTests.test_one_step_validation_rejects_a_horizon`.

- **Given:** validation_mode one_step and validation_horizon three.
- **When:** Construct the adapter.
- **Expect:** ValueError explains that the horizon requires rollout validation.
- **Why:** Saving an ignored forecast length would misdescribe checkpoint selection.

### RV01e — test_one_step_training_can_use_rollout_validation

This test aims to verify that validation mode is independent of training mode.

Method: `RolloutValidationTests.test_one_step_training_can_use_rollout_validation`.

- **Given:** Default one-step training and a three-step validation forecast.
- **When:** Score a doubling model against ones from initial value one.
- **Expect:** The mean MSE is (1 + 9 + 49) / 3 within float32 rounding.
- **Why:** Recursive checkpoint selection must also work for one-step-trained models.

### RV01f — test_validation_can_use_a_different_training_horizon

This test aims to verify that validation uses its own forecast length.

Method: `RolloutValidationTests.test_validation_can_use_a_different_training_horizon`.

- **Given:** Training horizon two and validation horizon three.
- **When:** Validate a doubling model on three future frames.
- **Expect:** The returned mean includes all three errors, (1 + 9 + 49) / 3.
- **Why:** Evaluation duration must not be silently truncated to the training horizon.

### RV02a — test_validation_requires_an_input_target_pair

This test aims to verify that rollout validation rejects malformed batches.

Method: `RolloutValidationTests.test_validation_requires_an_input_target_pair`.

- **Given:** None, an empty list or a tuple containing only inputs.
- **When:** Call validation_step with a model that must not run.
- **Expect:** ValueError names the pair and no forward executes.
- **Why:** Missing targets must fail before numerical evaluation.

### RV02b — test_validation_requires_a_target_time_axis

This test aims to verify that rollout validation rejects single-frame targets.

Method: `RolloutValidationTests.test_validation_requires_a_target_time_axis`.

- **Given:** BCHW targets where a three-step sequence is configured.
- **When:** Call validation_step with a model that must not run.
- **Expect:** ValueError describes the five-axis target shape before forward.
- **Why:** A spatial axis must not be interpreted as forecast time.

### RV02c — test_validation_rejects_a_changed_horizon_before_forward

This test aims to verify that rollout validation rejects an unexpected horizon.

Method: `RolloutValidationTests.test_validation_rejects_a_changed_horizon_before_forward`.

- **Given:** Two target frames with validation_horizon three.
- **When:** Call validation_step with a model that must not run.
- **Expect:** ValueError names the validation configuration before forward.
- **Why:** Validation scores at different horizons must not be mixed across epochs.

### RV02d — test_validation_checks_all_future_values_before_forward

This test aims to verify that rollout validation checks even its final target frame.

Method: `RolloutValidationTests.test_validation_checks_all_future_values_before_forward`.

- **Given:** A NaN only in the third target frame.
- **When:** Call validation_step with a model that must not run.
- **Expect:** ValueError identifies nonfinite targets before any forward.
- **Why:** A partly evaluated invalid trajectory must not contaminate epoch metrics.

### RV03a — test_validation_means_the_configured_task_loss_per_frame

This test aims to verify that validation averages each configured task loss over time.

Method: `RolloutValidationTests.test_validation_means_the_configured_task_loss_per_frame`.

- **Given:** Recursive predictions two, four and eight against targets one, two and four.
- **When:** Validate with MSE, MAE and relative L2.
- **Expect:** Scores seven, seven thirds and one respectively within float32 rounding.
- **Why:** Relative L2 must use each frame's norm, not a whole-trajectory denominator.

### RV03b — test_future_truth_never_enters_validation_history

This test aims to verify that validation feeds predictions back independently of targets.

Method: `RolloutValidationTests.test_future_truth_never_enters_validation_history`.

- **Given:** Initial one, a doubling model and target sequences filled with 100 or 200.
- **When:** Record each model input during validation for both sequences.
- **Expect:** Inputs are one, two and four in both runs.
- **Why:** Teacher forcing would conceal accumulated forecast errors and leak future truth.

### RV03c — test_validation_builds_no_gradient_graph

This test aims to verify that direct validation disables gradient recording.

Method: `RolloutValidationTests.test_validation_builds_no_gradient_graph`.

- **Given:** Trainable parameters and initial history requiring gradients.
- **When:** Call validation_step while the surrounding context enables gradients.
- **Expect:** All model calls run without gradients and the returned loss has no graph.
- **Why:** Recursive validation must not retain an entire training-sized computation graph.

### RV03d — test_validation_preserves_parameters_and_existing_gradients

This test aims to verify that validation leaves weights and existing gradients untouched.

Method: `RolloutValidationTests.test_validation_preserves_parameters_and_existing_gradients`.

- **Given:** A doubling parameter with an existing gradient of seven.
- **When:** Score a three-step validation rollout.
- **Expect:** The parameter remains two and its gradient remains seven exactly.
- **Why:** Validation must not perform an optimizer step or accumulate training gradients.

### RV03e — test_validation_logs_the_mean_and_explicit_rollout_metric

This test aims to verify that rollout validation logs its mean with trajectory weighting.

Method: `RolloutValidationTests.test_validation_logs_the_mean_and_explicit_rollout_metric`.

- **Given:** Two trajectories with doubling forecasts and three future frames.
- **When:** Capture validation_step logging calls.
- **Expect:** val_loss and val_rollout_loss equal 59/3 and both request batch_size two with distributed epoch reduction.
- **Why:** Checkpoint selection must see the same declared score as the rollout diagnostic.

### RV03f — test_transport_components_are_time_means

This test aims to verify that validation reports each transport term as a time mean.

Method: `RolloutValidationTests.test_transport_components_are_time_means`.

- **Given:** Two doubling steps from one against zero, warped=3*input and two velocity components=4*input.
- **When:** Validate LFNO with alignment weight 0.2 and velocity weight 0.001.
- **Expect:** Task mean ten, alignment mean22.5 and velocity mean40.
- **Why:** Auxiliary diagnostics must use the same temporal scale as validation loss.

### RV03g — test_validation_total_preserves_transport_coefficients

This test aims to verify that validation retains explicit transport weights in its total.

Method: `RolloutValidationTests.test_validation_total_preserves_transport_coefficients`.

- **Given:** Task mean ten, alignment mean22.5, velocity mean40 and weights 0.2 and 0.001.
- **When:** Score the two-step LFNO validation rollout.
- **Expect:** Mean total equals 10 + 0.2*22.5 + 0.001*40 =14.54 within float32 rounding.
- **Why:** Changing from one-step to rollout must not silently drop or rescale penalties.

### RV04a — test_rollout_score_can_reverse_one_step_model_ranking

This test aims to verify that validation ranks recursive accuracy rather than teacher-forced accuracy.

Method: `RolloutValidationTests.test_rollout_score_can_reverse_one_step_model_ranking`.

- **Given:** Targets one; model A predicts 2*x-0.9 and model B always predicts1.2.
- **When:** Compare their one-step and three-step validation scores.
- **Expect:** A wins one-step (0.01 versus0.04); B wins rollout (0.04 versus59/300).
- **Why:** A model with accumulating errors must not win using deceptively low teacher-forced error.

### RV04b — test_epoch_validation_weights_unequal_trajectory_batches

This test aims to verify that Lightning weights validation by trajectories across unequal batches.

Method: `RolloutValidationTests.test_epoch_validation_weights_unequal_trajectory_batches`.

- **Given:** Three constant forecasts one, one and three against zero, two steps each, batches of two and one.
- **When:** Run a real CPU validation epoch with an identity model.
- **Expect:** val_loss is (1+1+9)/3 within float32 rounding.
- **Why:** The short final batch must not carry the same weight as the larger batch.

### RV05a — test_checkpoint_saves_validation_protocol

This test aims to verify that checkpoints preserve the validation mode and forecast horizon.

Method: `RolloutValidationTests.test_checkpoint_saves_validation_protocol`.

- **Given:** Rollout validation configured for three steps.
- **When:** Save checkpoint metadata and mutate the live hyperparameters.
- **Expect:** The saved independent configuration retains rollout and three.
- **Why:** Later selection and continuation need the protocol that produced the saved score.

### RV04c — test_validation_mean_does_not_overflow_a_temporary_sum

This test aims to verify that validation divides before narrowing a temporal sum to float32.

Method: `RolloutValidationTests.test_validation_mean_does_not_overflow_a_temporary_sum`.

- **Given:** Four identity forecasts near 1e19 against zero, each with finite MSE near 1e38.
- **When:** Validate the four-frame sequence.
- **Expect:** A finite mean near 1e38 within float32 roundoff, despite a sum exceeding float32 range.
- **Why:** A finite requested validation score must not fail because an unused sum overflows.

### RV04d — test_rollout_objective_mean_preserves_feedback_gradients

This test aims to verify that mean reduction preserves differentiable predicted feedback.

Method: `RolloutValidationTests.test_rollout_objective_mean_preserves_feedback_gradients`.

- **Given:** Scalar a=2, initial one and three zero targets, with objective (a^2+a^4+a^6)/3.
- **When:** Backpropagate rollout_objective with reduction mean.
- **Expect:** The scalar gradient is (2a+4a^3+6a^5)/3 =76 exactly.
- **Why:** Sharing validation's reduction must not detach the reusable rollout computation.

### RV04e — test_rollout_objective_rejects_unknown_reductions

This test aims to verify that rollout_objective rejects ambiguous temporal reductions.

Method: `RolloutValidationTests.test_rollout_objective_rejects_unknown_reductions`.

- **Given:** Reduction None, True, final or a list and a model that must not run.
- **When:** Evaluate a rollout with each unsupported reduction.
- **Expect:** ValueError names reduction before any forward.
- **Why:** Ignoring a reduction would silently change the scale or meaning of the loss.

### RV05b — test_checkpoint_rejects_a_changed_validation_mode

This test aims to verify that checkpoint loading rejects a changed validation mode.

Method: `RolloutValidationTests.test_checkpoint_rejects_a_changed_validation_mode`.

- **Given:** A saved rollout configuration with its validation_mode changed to one_step.
- **When:** Load metadata into the original rollout adapter.
- **Expect:** ValueError names validation_mode.
- **Why:** Resume must not mix incomparable scores from different validation tasks.

### RV05c — test_checkpoint_rejects_a_changed_validation_horizon

This test aims to verify that checkpoint loading rejects a changed validation horizon.

Method: `RolloutValidationTests.test_checkpoint_rejects_a_changed_validation_horizon`.

- **Given:** A saved rollout configuration declaring two steps instead of three.
- **When:** Load metadata into the three-step validation adapter.
- **Expect:** ValueError names validation_horizon.
- **Why:** Changing the forecast duration invalidates the saved best-score comparison.

## test_rollout_validation_data.py

### RVD01a — test_validation_defaults_to_one_step

This test aims to verify that configuration declares one-step validation by default.

Method: `RolloutValidationConfigurationTests.test_validation_defaults_to_one_step`.

- **Given:** Joint rollout training with horizon three and no validation settings.
- **When:** Resolve the experiment JSON.
- **Expect:** validation_mode is one_step and validation_horizon is None.
- **Why:** A training policy must not silently choose the checkpoint-selection task.

### RVD01b — test_rollout_validation_can_accompany_one_step_training

This test aims to verify that configuration accepts recursive validation with one-step training.

Method: `RolloutValidationConfigurationTests.test_rollout_validation_can_accompany_one_step_training`.

- **Given:** validation_mode rollout and validation_horizon three, with training mode omitted.
- **When:** Resolve the experiment JSON.
- **Expect:** Training remains one_step while validation retains rollout horizon three.
- **Why:** Forecast checkpoint selection must be available without changing the training objective.

### RVD01c — test_validation_mode_rejects_unknown_values

This test aims to verify that configuration rejects unrecognized validation policies.

Method: `RolloutValidationConfigurationTests.test_validation_mode_rejects_unknown_values`.

- **Given:** validation_mode is None, True, teacher, Rollout or an empty list.
- **When:** Resolve each experiment JSON.
- **Expect:** ValueError identifies training.validation_mode.
- **Why:** A misspelled policy must not select a different validation task.

### RVD01d — test_validation_horizon_requires_an_explicit_integer

This test aims to verify that recursive validation requires an integer forecast count.

Method: `RolloutValidationConfigurationTests.test_validation_horizon_requires_an_explicit_integer`.

- **Given:** validation_mode rollout with horizon None, True, 3.0 or '3'.
- **When:** Resolve each experiment JSON.
- **Expect:** TypeError identifies training.validation_horizon.
- **Why:** A forecast count must not be guessed or silently coerced.

### RVD01e — test_validation_horizon_must_be_positive

This test aims to verify that recursive validation includes at least one prediction.

Method: `RolloutValidationConfigurationTests.test_validation_horizon_must_be_positive`.

- **Given:** Recursive validation horizons zero and minus one.
- **When:** Resolve each experiment JSON.
- **Expect:** ValueError identifies training.validation_horizon.
- **Why:** An empty forecast cannot supply a meaningful checkpoint score.

### RVD01f — test_one_step_validation_rejects_unused_horizon

This test aims to verify that one-step validation rejects an unused recursive horizon.

Method: `RolloutValidationConfigurationTests.test_one_step_validation_rejects_unused_horizon`.

- **Given:** validation_mode one_step and validation_horizon three.
- **When:** Resolve the experiment JSON.
- **Expect:** ValueError explains that validation_horizon requires validation_mode rollout.
- **Why:** Ignoring a requested forecast length would score a different task.

### RVD01g — test_validation_length_fails_before_generation

This test aims to verify that configuration rejects a validation future longer than the saved trajectory.

Method: `RolloutValidationConfigurationTests.test_validation_length_fails_before_generation`.

- **Given:** One observed frame, validation horizon four and a declared four-frame generation.
- **When:** Resolve the request while generation raises if called.
- **Expect:** ValueError requests at least five frames and names validation_horizon; generation is untouched.
- **Why:** A costly simulation must not start when its validation targets cannot exist.

### RVD01h — test_validation_length_accepts_exact_frame_budget

This test aims to verify that configuration accepts a forecast ending at the final saved frame.

Method: `RolloutValidationConfigurationTests.test_validation_length_accepts_exact_frame_budget`.

- **Given:** One observed frame, validation horizon three and four saved frames.
- **When:** Resolve the experiment JSON.
- **Expect:** The validation horizon remains three.
- **Why:** The final available frame must not be excluded by an off-by-one bound.

### RVD01i — test_longer_training_horizon_is_still_checked

This test aims to verify that a shorter validation horizon cannot hide an impossible training forecast.

Method: `RolloutValidationConfigurationTests.test_longer_training_horizon_is_still_checked`.

- **Given:** One observed frame, training horizon four, validation horizon two and four saved frames.
- **When:** Resolve the experiment JSON.
- **Expect:** ValueError requests at least five frames for training.horizon.
- **Why:** Both independent forecast policies must fit the scientific data.

### RVD01j — test_portable_config_preserves_validation_policy

This test aims to verify that saved_experiment_config retains recursive validation settings.

Method: `RolloutValidationConfigurationTests.test_portable_config_preserves_validation_policy`.

- **Given:** A resolved one-step training experiment with validation horizon three.
- **When:** Save portable JSON and resolve it again.
- **Expect:** Its training dictionary exactly matches the original, including validation settings.
- **Why:** Relocating an experiment must not change which forecasts select the checkpoint.

### RVD01k — test_campaign_uses_thirty_step_validation_for_every_fit

This test aims to verify that expand_benchmark gives every campaign fit the same recursive validation task.

Method: `RolloutValidationConfigurationTests.test_campaign_uses_thirty_step_validation_for_every_fit`.

- **Given:** The checked-in campaign of fifteen problems and four models.
- **When:** Expand all fit configurations.
- **Expect:** Every fit uses history ten, validation_mode rollout and validation_horizon thirty.
- **Why:** Model checkpoints must be compared with the same observed prefix and forecast duration.

### RVD01l — test_campaign_validation_divides_across_eight_ranks_without_repetition

This test aims to verify that the campaign's validation count yields unique distributed samples.

Method: `RolloutValidationConfigurationTests.test_campaign_validation_divides_across_eight_ranks_without_repetition`.

- **Given:** The checked-in four-fold campaign with 1024 independent trajectory groups and eight sampler ranks.
- **When:** Construct the seeded partition and gather each rank's deterministic validation sampler indices in every fold.
- **Expect:** Each fold has 256 indices appearing exactly once, with 32 samples on every rank.
- **Why:** Repeated validation trajectories would change the checkpoint score's sample weighting.

### RVD01m — test_campaign_forecasts_frames_ten_through_thirty_nine

This test aims to verify that the campaign slices the same thirty forecast frames for training and validation.

Method: `RolloutValidationConfigurationTests.test_campaign_forecasts_frames_ten_through_thirty_nine`.

- **Given:** The campaign's history ten, both horizons thirty and 50 saved frames at dt=0.01, represented on a tiny spatial grid.
- **When:** Construct the configured training and validation sequences.
- **Expect:** Both samples observe frames zero through nine and target frames ten through thirty-nine, at times 0.10 through 0.39.
- **Why:** The forecast budget must count thirty predicted frames after the complete history, without consuming the remaining ten observations.

### RVD02a — test_validation_selects_one_initial_history_per_trajectory

This test aims to verify that validation slicing creates one fixed-origin recursive sample.

Method: `RolloutValidationDataTests.test_validation_selects_one_initial_history_per_trajectory`.

- **Given:** One four-frame validation trajectory, history two and validation horizon two.
- **When:** Select validation data independently of one-step training.
- **Expect:** One sample contains input frames zero and one and targets frames two and three.
- **Why:** Restarting from future observed windows would measure teacher-forced error.

### RVD02b — test_recursive_validation_does_not_change_training_windows

This test aims to verify that recursive validation preserves all configured one-step training windows.

Method: `RolloutValidationDataTests.test_recursive_validation_does_not_change_training_windows`.

- **Given:** A four-frame training trajectory, history two and independent recursive validation.
- **When:** Build both role datasets.
- **Expect:** Training still has two windows targeting frames two and three separately.
- **Why:** Selecting a validation experiment must not change the optimizer's samples.

### RVD02c — test_training_and_validation_can_use_different_horizons

This test aims to verify that each recursive role uses its own configured horizon.

Method: `RolloutValidationDataTests.test_training_and_validation_can_use_different_horizons`.

- **Given:** Training horizon one and validation horizon two with the same two-frame history.
- **When:** Select both recursive datasets.
- **Expect:** Training targets have one frame and validation targets have two frames.
- **Why:** The validation protocol must not accidentally inherit the optimization horizon.

### RVD02d — test_joint_selection_does_not_read_test_fields

This test aims to verify that recursive validation selection never reads test observations.

Method: `RolloutValidationDataTests.test_joint_selection_does_not_read_test_fields`.

- **Given:** A test record whose fields raise immediately if read.
- **When:** Construct one-step training and recursive validation datasets.
- **Expect:** Both requested datasets are created without touching the test sentinel.
- **Why:** Held-out test values must not enter fitting or checkpoint selection.

### RVD02e — test_train_only_pretraining_does_not_read_heldout_fields

This test aims to verify that train-only slicing ignores validation and test fields despite recursive validation settings.

Method: `RolloutValidationDataTests.test_train_only_pretraining_does_not_read_heldout_fields`.

- **Given:** One-step training mode and unreadable validation and test records.
- **When:** Select only the train role used by transport pretraining.
- **Expect:** Two training windows are returned without held-out field access.
- **Why:** Warm-up must remain train-only regardless of the later validation policy.

### RVD02f — test_validation_only_selection_does_not_read_other_roles

This test aims to verify that validation-only slicing reads only saved validation observations.

Method: `RolloutValidationDataTests.test_validation_only_selection_does_not_read_other_roles`.

- **Given:** Unreadable training and test fields and one readable validation record.
- **When:** Select only recursive validation.
- **Expect:** One validation sample is created without touching either sentinel.
- **Why:** Validation predictions must not require fields belonging to another scientific role.

### RVD02g — test_group_overlap_fails_before_field_access

This test aims to verify that recursive validation checks scientific group separation before slicing.

Method: `RolloutValidationDataTests.test_group_overlap_fails_before_field_access`.

- **Given:** A deliberately corrupted fold assigns training group-a to validation record b; every field is unreadable.
- **When:** Construct the configured role datasets.
- **Expect:** ValueError occurs without triggering a field-access assertion.
- **Why:** Related trajectory fragments must not cross fitting and checkpoint-selection roles.

### RVD02h — test_validation_changes_cannot_alter_training_windows

This test aims to verify that changing validation values cannot alter selected training tensors.

Method: `RolloutValidationDataTests.test_validation_changes_cannot_alter_training_windows`.

- **Given:** Two catalogs differ only by adding 10000 to validation record b.
- **When:** Construct both joint datasets with recursive validation.
- **Expect:** Every training input and target remains exactly equal.
- **Why:** Role slicing must keep held-out scientific observations independent of training samples.

### RVD02i — test_repeated_validation_selection_keeps_the_same_origin

This test aims to verify that repeated validation slicing preserves identities, origin and horizon.

Method: `RolloutValidationDataTests.test_repeated_validation_selection_keeps_the_same_origin`.

- **Given:** The same saved fold and validation forecast policy.
- **When:** Select recursive validation twice.
- **Expect:** Both sample manifests are identical, including record, group, frame indices and times.
- **Why:** Checkpoint scores across epochs must evaluate the same scientific forecast task.

### RVD02j — test_validation_horizon_is_checked_against_loaded_records

This test aims to verify that recursive validation rejects insufficient externally prepared observations.

Method: `RolloutValidationDataTests.test_validation_horizon_is_checked_against_loaded_records`.

- **Given:** Four loaded frames, history two and validation horizon three.
- **When:** Select the saved role datasets.
- **Expect:** ValueError names record b and requests at least five frames.
- **Why:** Data without a generation recipe must still enforce the validation forecast length.

### RVD02k — test_validation_units_must_match_training

This test aims to verify that recursive validation retains cross-role physical-unit checks.

Method: `RolloutValidationDataTests.test_validation_units_must_match_training`.

- **Given:** Training state unit 1 and validation state unit m.
- **When:** Construct the separately sliced role datasets.
- **Expect:** ValueError identifies differing units.
- **Why:** Independent sampling policies must not bypass scientific field consistency.

### RVD02l — test_summary_records_recursive_validation_tensor_meaning

This test aims to verify that sampling metadata describes validation sequences independently of training windows.

Method: `RolloutValidationDataTests.test_summary_records_recursive_validation_tensor_meaning`.

- **Given:** Two-channel 2-by-3 fields, history two and validation horizon two.
- **When:** Build the selected datasets and their sampling summary.
- **Expect:** Validation records trajectory samples, initial_history origin and target axes time/channel/x/y with shape (2,2,2,3).
- **Why:** Saved metadata must explain how each validation sample produces a recursive checkpoint score.

## test_rollout_validation_run.py

### RVI01a — test_metadata_records_validation_as_initial_history_trajectories

This test aims to verify that actual run metadata describes recursive validation samples.

Method: `RolloutValidationRunTests.test_metadata_records_validation_as_initial_history_trajectories`.

- **Given:** FNO and LFNO experiments with two validation trajectories, history two and validation horizon two.
- **When:** Read each completed run's validation sampling metadata.
- **Expect:** Two trajectory samples, initial_history origins, inputs (2,8,8) and targets (2,1,8,8).
- **Why:** Saved provenance must distinguish recursive trajectory forecasts from all teacher-forced next-frame windows.

### RVI01b — test_validation_manifest_uses_its_own_forecast_horizon

This test aims to verify that validation targets follow their independent configured horizon.

Method: `RolloutValidationRunTests.test_validation_manifest_uses_its_own_forecast_horizon`.

- **Given:** Joint training horizon three and validation horizon two on five-frame trajectories.
- **When:** Read the completed run's sample manifests.
- **Expect:** Training targets are frames [2,3,4], while validation inputs are [0,1] and targets are [2,3].
- **Why:** Reusing the training horizon or sliding origins would change the validation criterion silently.

### RVI01c — test_validation_manifest_contains_only_saved_validation_identities

This test aims to verify that recursive validation uses only its saved fold memberships.

Method: `RolloutValidationRunTests.test_validation_manifest_contains_only_saved_validation_identities`.

- **Given:** Generated preparations with distinct train, validation and test trajectories.
- **When:** Compare the actual validation sample identities with the saved fold.
- **Expect:** Record/group pairs exactly cover validation and are disjoint from train and test; no test sample manifest exists.
- **Why:** A validation rollout must not be assembled from another role's trajectories or fragments.

### RVI01d — test_fit_does_not_access_test_fields_for_pair_or_rollout_construction

This test aims to verify that complete training and validation fits never slice test fields.

Method: `RolloutValidationRunTests.test_fit_does_not_access_test_fields_for_pair_or_rollout_construction`.

- **Given:** Every unselected record's fields raise at the dataset-construction boundary after saved-array verification.
- **When:** Complete real FNO and LFNO fits, including LFNO pretraining.
- **Expect:** Successful completion with every test record guarded during every dataset selection.
- **Why:** Verifying saved artifacts is permitted, but held-out test observations must not become fitting or selection samples.

### RVI02a — test_best_checkpoint_matches_an_independent_recursive_validation_mean

This test aims to verify that checkpoint selection uses the configured recursive validation mean.

Method: `RolloutValidationRunTests.test_best_checkpoint_matches_an_independent_recursive_validation_mean`.

- **Given:** Real FNO and LFNO best checkpoints selected with two-step validation.
- **When:** Independently feed predictions back from each initial history and average relative-L2 plus enabled transport terms across steps and trajectories.
- **Expect:** The independently computed mean equals best_validation_loss within 3e-6 float32 reduction tolerance.
- **Why:** A successful fit could otherwise still select weights using teacher forcing, a temporal sum or the wrong horizon.

### RVI02b — test_saved_validation_components_equal_independent_temporal_means

This test aims to verify that CSV validation component metrics are forecast-step means.

Method: `RolloutValidationRunTests.test_saved_validation_components_equal_independent_temporal_means`.

- **Given:** Completed two-step validation for FNO and LFNO with separate task, alignment and velocity logs.
- **When:** Compare CSV values with independently computed recursive component means.
- **Expect:** Each raw component agrees within 3e-6 float32 tolerance.
- **Why:** Consistent total loss alone could conceal incorrect component reductions used to diagnose training.

### RVI02c — test_csv_rollout_alias_matches_the_checkpoint_selection_metric

This test aims to verify that val_rollout_loss identifies the actual selection metric.

Method: `RolloutValidationRunTests.test_csv_rollout_alias_matches_the_checkpoint_selection_metric`.

- **Given:** A completed configured recursive-validation fit.
- **When:** Read val_loss, val_rollout_loss and the saved best validation score.
- **Expect:** All three values are exactly equal for the single completed epoch.
- **Why:** A diagnostic alias must not represent a different reduction from the metric used to choose checkpoints.

### RVI02d — test_result_declares_the_validation_selection_protocol

This test aims to verify that result.json records the meaning of its best validation score.

Method: `RolloutValidationRunTests.test_result_declares_the_validation_selection_protocol`.

- **Given:** Completed experiments with recursive validation horizon two.
- **When:** Read the result's validation declaration.
- **Expect:** mode rollout, horizon two, metric val_loss, temporal_reduction mean, an 8x8 grid and spatial stride one.
- **Why:** A portable result must identify its selection protocol without requiring interpretation of training settings.

### RVI02e — test_saved_checkpoint_retains_the_independent_validation_policy

This test aims to verify that checkpoints preserve validation settings separately from training.

Method: `RolloutValidationRunTests.test_saved_checkpoint_retains_the_independent_validation_policy`.

- **Given:** Training horizon three and validation horizon two in completed FNO and LFNO runs.
- **When:** Inspect each checkpoint's training_configuration.
- **Expect:** validation_mode rollout and validation_horizon two remain explicit while training horizon remains three.
- **Why:** Resume must restore the same checkpoint-selection criterion instead of deriving it from the training horizon.

### RVI03a — test_pretraining_still_constructs_only_all_training_windows

This test aims to verify that recursive validation does not change transport pretraining's data scope.

Method: `RolloutValidationRunTests.test_pretraining_still_constructs_only_all_training_windows`.

- **Given:** An LFNO run with pretraining before joint training and recursive validation.
- **When:** Inspect the completed pretraining manifest and guarded selection calls.
- **Expect:** Only train is selected, six one-step windows cover both training trajectories, and validation/test fields remain guarded.
- **Why:** A validation rollout option must not expose held-out observations or replace warm-up's one-step objective.

### RVI03b — test_pretraining_metrics_have_no_validation_observations

This test aims to verify that enabling recursive validation does not add warm-up validation metrics.

Method: `RolloutValidationRunTests.test_pretraining_metrics_have_no_validation_observations`.

- **Given:** A completed LFNO transport-pretraining stage followed by recursive joint validation.
- **When:** Read the pretraining CSV header.
- **Expect:** Training loss is present and no column begins with val_.
- **Why:** Warm-up must not score held-out trajectories for checkpoint selection or early stopping.

### RVI04a — test_selection_callbacks_and_plateau_monitor_val_loss

This test aims to verify that all configured selection consumers monitor val_loss.

Method: `RolloutValidationRunTests.test_selection_callbacks_and_plateau_monitor_val_loss`.

- **Given:** Real fits with checkpointing, early stopping and ReduceLROnPlateau enabled.
- **When:** Inspect the instantiated Trainer callbacks and scheduler declarations.
- **Expect:** Checkpoint, early stopping and plateau monitor the same val_loss key.
- **Why:** Introducing a rollout diagnostic alias must not leave different consumers selecting on different metrics.

### RVI04b — test_plateau_observes_the_recursive_validation_score

This test aims to verify that plateau scheduling receives the completed recursive validation mean.

Method: `RolloutValidationRunTests.test_plateau_observes_the_recursive_validation_score`.

- **Given:** One completed epoch with recursive validation and ReduceLROnPlateau.
- **When:** Inspect the live scheduler's best observed value.
- **Expect:** It equals result.json's best_validation_loss exactly.
- **Why:** Correct monitor configuration alone does not prove that the new validation score reached the scheduling step.

### RVI05a — test_distributed_score_matches_the_unique_trajectory_recursive_mean

This test aims to verify that two-rank validation reduces unique recursive trajectory losses correctly.

Method: `DistributedRolloutValidationTests.test_distributed_score_matches_the_unique_trajectory_recursive_mean`.

- **Given:** Four validation trajectories divided evenly across two CPU ranks, history two and a two-step forecast.
- **When:** Reload the selected FNO checkpoint and independently forecast every unique validation trajectory.
- **Expect:** The global saved validation score equals the independent recursive mean within 3e-6 float32 tolerance.
- **Why:** Distributed validation must synchronize trajectory-weighted means without omitting or duplicating examples when the split divides evenly.

### RVI05b — test_distributed_fit_preserves_selected_trajectory_counts_and_roles

This test aims to verify that distributed rollout sampling preserves the saved role memberships.

Method: `DistributedRolloutValidationTests.test_distributed_fit_preserves_selected_trajectory_counts_and_roles`.

- **Given:** Twelve generated trajectories split into four train, four validation and four test records.
- **When:** Complete the real two-process CLI fit and inspect its sample manifest.
- **Expect:** world_size two, four train and four validation trajectory samples, exact saved identities per selected role and no test samples.
- **Why:** Distributed sampling may partition selected datasets but must not alter scientific roles or expose the held-out test set.

## test_architecture_artifacts.py

### ARM02a — test_standalone_fit_publishes_its_resolved_architecture

This test aims to verify that run_training writes a model architecture report inside the completed experiment.

Method: `ArchitectureArtifactTests.test_standalone_fit_publishes_its_resolved_architecture`.

- **Given:** A real one-epoch FNO fit on an 8-by-8 diffusion preparation.
- **When:** Read architecture.json from the experiment root.
- **Expect:** Version one identifies family fno, joint_training stage and spatial shape [8,8], with no transport component.
- **Why:** A saved experiment needs an inspectable description of the actual model used by Lightning.

### ARM02b — test_standalone_checkpoints_embed_the_published_report

This test aims to verify that standalone best and last checkpoints retain the same architecture report as their experiment.

Method: `ArchitectureArtifactTests.test_standalone_checkpoints_embed_the_published_report`.

- **Given:** A completed FNO fit with architecture.json and saved best and last checkpoints.
- **When:** Read resolved_architecture from each checkpoint.
- **Expect:** Both dictionaries exactly equal the published JSON report.
- **Why:** Moving a checkpoint separately must not discard its recorded architecture meaning.

### ARM02c — test_standalone_counts_match_independent_model_parameters

This test aims to verify that the standalone report counts model parameters with complex values represented by two real scalars.

Method: `ArchitectureArtifactTests.test_standalone_counts_match_independent_model_parameters`.

- **Given:** A saved FNO constructor and its published architecture report.
- **When:** Rebuild the public model and independently count its parameter scalars.
- **Expect:** Total, current-trainable and core counts equal the independent count, with predictor reported as None.
- **Why:** Complex Fourier weights and nonparameter buffers must not produce misleading model-size comparisons.

### ARM02d — test_benchmark_worker_publishes_architecture_inside_its_run

This test aims to verify that benchmark fitting retains architecture publication when it replaces the ordinary metadata callback.

Method: `ArchitectureArtifactTests.test_benchmark_worker_publishes_architecture_inside_its_run`.

- **Given:** A real LSNO worker using one preparation shared at its parent case directory.
- **When:** Read the worker's architecture.json after joint training.
- **Expect:** The report identifies lsno and joint_training inside the worker run, with no architecture.json written to the shared preparation root.
- **Why:** A case may contain several architectures, and replacing RunMetadata must not remove the independent architecture callback.

### ARM02e — test_benchmark_checkpoints_embed_the_worker_report

This test aims to verify that benchmark checkpoints embed the same architecture metadata as the individual worker run.

Method: `ArchitectureArtifactTests.test_benchmark_checkpoints_embed_the_worker_report`.

- **Given:** An LSNO benchmark worker's architecture.json and best and last checkpoints.
- **When:** Read each checkpoint's resolved_architecture entry.
- **Expect:** Both reports exactly equal the worker's published JSON.
- **Why:** Shared-data execution must preserve the same self-describing checkpoint contract as standalone fitting.

### ARM02f — test_transport_stage_publishes_its_own_architecture_report

This test aims to verify that actual transport pretraining publishes a separate architecture report before joint training.

Method: `ArchitectureArtifactTests.test_transport_stage_publishes_its_own_architecture_report`.

- **Given:** One transport-only epoch followed by an LSNO joint-training epoch.
- **When:** Read pretraining/architecture.json after both stages complete.
- **Expect:** Version one identifies lsno, transport_pretraining and spatial shape [8,8], with a recorded transport component.
- **Why:** The initial stage must remain distinguishable from later fitting even though it shares the same model instance.

### ARM02g — test_transport_report_counts_the_frozen_correction_core

This test aims to verify that pretraining reports the full structural model while marking the correction core untrainable.

Method: `ArchitectureArtifactTests.test_transport_report_counts_the_frozen_correction_core`.

- **Given:** An LSNO transport stage whose caller freezes the correction core before Lightning begins.
- **When:** Compare its report against independent core and predictor parameter counts.
- **Expect:** Total counts include both children; current-trainable counts include only the predictor, with core current_trainable zero.
- **Why:** Excluding frozen parameters from total capacity would confuse architecture size with stage-specific optimization.

### ARM02h — test_transport_checkpoint_retains_its_stage_report

This test aims to verify that the transport checkpoint embeds its original frozen-stage architecture report.

Method: `ArchitectureArtifactTests.test_transport_checkpoint_retains_its_stage_report`.

- **Given:** A completed transport checkpoint followed by joint training that reenables the correction core.
- **When:** Read resolved_architecture from pretraining/checkpoints/last.ckpt.
- **Expect:** It equals pretraining/architecture.json exactly.
- **Why:** Later stage changes must not mutate or replace the recorded meaning of an earlier checkpoint.

### ARM02i — test_joint_report_observes_restored_core_trainability

This test aims to verify that joint architecture reporting observes the correction core after transport pretraining restores its flags.

Method: `ArchitectureArtifactTests.test_joint_report_observes_restored_core_trainability`.

- **Given:** A staged LSNO fit with independent public-model core and predictor counts.
- **When:** Read the joint-training architecture report.
- **Expect:** The full core and predictor counts are trainable, and their sum equals the reported total.
- **Why:** Reusing a frozen pretraining report would misdescribe the model optimized during joint fitting.

### ARM02j — test_relocation_preserves_published_and_embedded_architecture

This test aims to verify that moving a completed experiment preserves its architecture artifacts unchanged.

Method: `ArchitectureArtifactTests.test_relocation_preserves_published_and_embedded_architecture`.

- **Given:** A completed FNO experiment with architecture.json and an embedded checkpoint report.
- **When:** Move the whole directory and inspect both saved representations at the new location.
- **Expect:** JSON bytes and the checkpoint's resolved_architecture remain exactly unchanged.
- **Why:** Architecture metadata must travel with an experiment without depending on its original absolute path.

### ARM02k — test_relocated_report_does_not_change_checkpoint_prediction_replay

This test aims to verify that the existing evaluation loader restores identical predictions after an architecture-reporting experiment moves.

Method: `ArchitectureArtifactTests.test_relocated_report_does_not_change_checkpoint_prediction_replay`.

- **Given:** A trained FNO checkpoint and a fixed 8-by-8 sinusoidal input.
- **When:** Load through the evaluator before and after moving the complete experiment directory.
- **Expect:** CPU predictions agree exactly using the relocated config and checkpoint.
- **Why:** Adding inspection metadata must not break portable reconstruction or alter trained outputs.

## test_architecture_metadata.py

### ARM01a — test_lifting_and_projection_report_actual_channel_widths

This test aims to verify that _resolved_architecture records the actual lifting and projection widths.

Method: `ResolvedArchitectureTests.test_lifting_and_projection_report_actual_channel_widths`.

- **Given:** An FNO with three input channels, two outputs, hidden width four and a single linear lifting layer.
- **When:** Describe the model after its automatic two coordinate channels are installed.
- **Expect:** Lifting widths are 5,4 and projection widths are 4,8,2.
- **Why:** The report must distinguish direct input lifting from the projection's intermediate pointwise layer.

### ARM01x — test_single_layer_lifting_reports_no_activation

This test aims to verify that _resolved_architecture reports no activation for the single linear lifting layer.

Method: `ResolvedArchitectureTests.test_single_layer_lifting_reports_no_activation`.

- **Given:** An FNO whose lifting consists of one pointwise linear layer.
- **When:** Describe the lifting operation in its architecture report.
- **Expect:** The lifting activation is null.
- **Why:** A configured GELU callable is not applied when the pointwise network has only one layer.

### ARM01y — test_multilayer_projection_still_reports_gelu

This test aims to verify that _resolved_architecture preserves the activation applied between the projection's two linear layers.

Method: `ResolvedArchitectureTests.test_multilayer_projection_still_reports_gelu`.

- **Given:** An FNO with a two-layer pointwise projection and GELU between its layers.
- **When:** Describe the projection operation in its architecture report.
- **Expect:** The projection activation is gelu.
- **Why:** Removing an unused activation from single-layer lifting must not hide the projection's executed nonlinearity.

### ARM01b — test_channel_mlp_reports_half_width_bottleneck

This test aims to verify that _resolved_architecture exposes the channel MLP bottleneck.

Method: `ResolvedArchitectureTests.test_channel_mlp_reports_half_width_bottleneck`.

- **Given:** An FNO block with hidden width four and channel MLP expansion one half.
- **When:** Describe its executed channel MLP.
- **Expect:** The channel widths are 4,2,4.
- **Why:** This extra bottleneck changes the architecture beyond the spectral layer and its local skip.

### ARM01c — test_dropout_comes_from_live_layers

This test aims to verify that _resolved_architecture reads current dropout probabilities.

Method: `ResolvedArchitectureTests.test_dropout_comes_from_live_layers`.

- **Given:** A constructed FNO whose channel MLP dropout layers are explicitly replaced by probabilities 0.25 and 0.5.
- **When:** Describe the model without changing its original constructor settings.
- **Expect:** The report contains probabilities 0.25 and 0.5.
- **Why:** Factory metadata can become stale after a module is changed.

### ARM01d — test_skip_report_distinguishes_linear_and_gated_branches

This test aims to verify that _resolved_architecture distinguishes the two executed skip mechanisms.

Method: `ResolvedArchitectureTests.test_skip_report_distinguishes_linear_and_gated_branches`.

- **Given:** A width-four FNO with a pointwise spectral skip and a channel MLP soft gate.
- **When:** Describe its block skips.
- **Expect:** The spectral skip is Flattened1dConv with a 4x4x1 weight, while the MLP skip is SoftGating with a 1x4x1x1 weight.
- **Why:** Calling both paths residual connections would hide their different parameterization.

### ARM01e — test_fourier_modes_distinguish_requested_stored_and_available_bins

This test aims to verify that _resolved_architecture distinguishes mode conversion from grid clipping.

Method: `ResolvedArchitectureTests.test_fourier_modes_distinguish_requested_stored_and_available_bins`.

- **Given:** An FNO requesting full-spectrum modes 10,12 for an 8x6 data grid.
- **When:** Describe its Fourier layer.
- **Expect:** Full-spectrum counts are 10,12, stored rFFT counts are 10,7, and available retained bins are 8,4.
- **Why:** Equal-looking mode counts do not represent equal bandwidth after a real FFT or on smaller grids.

### ARM01f — test_sno_reports_resolved_default_shears

This test aims to verify that _resolved_architecture replaces omitted shear settings with the constructed schedule.

Method: `ResolvedArchitectureTests.test_sno_reports_resolved_default_shears`.

- **Given:** An 8x8 SNO built without a shears argument.
- **When:** Describe its spectral layer.
- **Expect:** The recorded shear schedule is 1,1,2,2,4,4, rather than null.
- **Why:** The saved report must expose implicit architecture defaults used for this run.

### ARM01g — test_sno_reports_retained_bands_after_empty_band_pruning

This test aims to verify that _resolved_architecture counts retained shearlet bands rather than requested candidates.

Method: `ResolvedArchitectureTests.test_sno_reports_retained_bands_after_empty_band_pruning`.

- **Given:** A 2x2 SNO with shears 1,2, where only lowpass and the negative seam contain sampled frequencies.
- **When:** Describe the spectral weights after construction.
- **Expect:** Two retained bands, four basis terms per band and weight shape 2x4x2x2.
- **Why:** Empty frequency windows must not inflate the reported number of learned band matrices.

### ARM01h — test_lagrangian_report_separates_predictor_and_correction

This test aims to verify that _resolved_architecture distinguishes the Fourier predictor from the SNO correction.

Method: `ResolvedArchitectureTests.test_lagrangian_report_separates_predictor_and_correction`.

- **Given:** An LSNO with predictor width two and correction width four.
- **When:** Describe its two neural networks.
- **Expect:** A width-two FNO predictor and a width-four SNO core appear separately.
- **Why:** One family label cannot describe both networks or their independently chosen capacities.

### ARM01i — test_lagrangian_coordinates_are_explicit_and_not_duplicated

This test aims to verify that _resolved_architecture describes the four explicitly appended Lagrangian coordinates.

Method: `ResolvedArchitectureTests.test_lagrangian_coordinates_are_explicit_and_not_duplicated`.

- **Given:** An LFNO supplied with three physical input channels.
- **When:** Describe predictor and correction lifting inputs.
- **Expect:** Both receive seven channels, automatic coordinates are disabled, and four periodic features are declared.
- **Why:** Adding native grid embedding again would change both input widths and coordinate semantics.

### ARM01j — test_default_smoothing_is_resolved_for_each_grid_axis

This test aims to verify that _resolved_architecture resolves omitted smoothing separately for height and width.

Method: `ResolvedArchitectureTests.test_default_smoothing_is_resolved_for_each_grid_axis`.

- **Given:** An LFNO on an 8x16 grid with sigma omitted.
- **When:** Describe its transport smoothing.
- **Expect:** Declared sigma remains null and resolved pixel widths are 0.125 and 0.25 in y,x order.
- **Why:** A single unresolved null would conceal the grid-dependent filter actually used.

### ARM01k — test_unet_report_uses_replaced_blocks_instead_of_stale_factory_settings

This test aims to verify that _resolved_architecture describes the executed U blocks after replacement.

Method: `ResolvedArchitectureTests.test_unet_report_uses_replaced_blocks_instead_of_stale_factory_settings`.

- **Given:** A two-layer FNO with instance normalization converted to U blocks, while its base factory metadata still requests normalization and channel MLPs.
- **When:** Describe the enhanced model.
- **Expect:** Two independent U blocks with local branches, no hidden normalization and no channel MLPs.
- **Why:** Reusing base constructor metadata would report layers that the enhancement removed.

### ARM01l — test_iu_reports_iterations_separately_from_unique_blocks

This test aims to verify that _resolved_architecture distinguishes repeated IU execution from independent layers.

Method: `ResolvedArchitectureTests.test_iu_reports_iterations_separately_from_unique_blocks`.

- **Given:** A one-layer FNO converted to three IU iterations with the default delta.
- **When:** Describe its executed blocks.
- **Expect:** Three execution steps, one unique block, shared parameters and delta one third.
- **Why:** Treating each iteration as a new block would overstate model depth with independent parameters.

### ARM01m — test_learned_scale_is_not_reported_as_constructor_value

This test aims to verify that _resolved_architecture keeps a declared initial scale separate from learned weights.

Method: `ResolvedArchitectureTests.test_learned_scale_is_not_reported_as_constructor_value`.

- **Given:** An LFNO whose declared initial scale is seven and whose live scale parameter has since changed to eleven.
- **When:** Describe it with initial_scale=7.
- **Expect:** Scale is identified as learned and the constructor value remains seven.
- **Why:** A report made after pretraining must not relabel a learned parameter as its initialization.

### ARM01n — test_unknown_initial_scale_stays_unknown

This test aims to verify that _resolved_architecture does not infer unavailable constructor scale from current weights.

Method: `ResolvedArchitectureTests.test_unknown_initial_scale_stays_unknown`.

- **Given:** An LFNO with a live scale parameter but no initial_scale argument to the reporter.
- **When:** Describe its transport settings.
- **Expect:** The declared constructor scale is null.
- **Why:** Current parameter values cannot establish how a previously trained model was initialized.

### ARM01o — test_all_families_and_enhancements_round_trip_through_plain_json

This test aims to verify that _resolved_architecture produces finite plain JSON for every supported model family and enhancement.

Method: `ResolvedArchitectureTests.test_all_families_and_enhancements_round_trip_through_plain_json`.

- **Given:** Small FNO, SNO, LFNO and LSNO models in base, U and IU forms.
- **When:** Encode each report with nonfinite numbers forbidden, then decode it.
- **Expect:** Every decoded report equals its original Python value.
- **Why:** Persisted architecture inspection must not depend on pickled tensors, classes or constructor factories.

### ARM01p — test_changed_iu_delta_is_visible_despite_identical_parameter_shapes

This test aims to verify that _resolved_architecture distinguishes IU updates with different delta values.

Method: `ResolvedArchitectureTests.test_changed_iu_delta_is_visible_despite_identical_parameter_shapes`.

- **Given:** Two IU models with two iterations and identical parameter shapes, but delta 0.25 versus 0.5.
- **When:** Compare their architecture reports.
- **Expect:** Parameter shapes match while reported deltas differ.
- **Why:** Tensor shape checks alone cannot identify a changed iterative update equation.

### ARM01q — test_changed_residual_channel_is_visible_despite_identical_parameter_shapes

This test aims to verify that _resolved_architecture distinguishes which warped channel supplies the residual.

Method: `ResolvedArchitectureTests.test_changed_residual_channel_is_visible_despite_identical_parameter_shapes`.

- **Given:** Two LFNO models with identical parameter shapes, selecting input channel two or zero for the output residual.
- **When:** Compare their architecture reports.
- **Expect:** The recorded residual mappings are [2] and [0], and the reports differ.
- **Why:** Selecting a different history frame changes predictions without changing any learned tensor shape.

### ARM01r — test_reporting_does_not_execute_any_forward_method

This test aims to verify that _resolved_architecture describes modules without executing their forward methods.

Method: `ResolvedArchitectureTests.test_reporting_does_not_execute_any_forward_method`.

- **Given:** An LSNO whose model and every child forward method deliberately raise AssertionError.
- **When:** Describe the architecture.
- **Expect:** Reporting succeeds and identifies LSNO without invoking any poisoned method.
- **Why:** Inspection must not require a sample batch or trigger computation and module side effects.

### ARM01s — test_reporting_preserves_parameters_and_buffers

This test aims to verify that _resolved_architecture leaves all parameter and buffer values unchanged.

Method: `ResolvedArchitectureTests.test_reporting_preserves_parameters_and_buffers`.

- **Given:** An LSNO containing learned weights and fixed shearlet basis buffers.
- **When:** Describe it between exact tensor snapshots.
- **Expect:** Every parameter and buffer retains the same name, shape, dtype and values.
- **Why:** Saving inspection artifacts must not initialize, normalize or rewrite model state.

### ARM01t — test_reporting_preserves_torch_rng_state

This test aims to verify that _resolved_architecture consumes no PyTorch random numbers.

Method: `ResolvedArchitectureTests.test_reporting_preserves_torch_rng_state`.

- **Given:** An already constructed LFNO and a snapshot of the CPU random generator.
- **When:** Describe the model.
- **Expect:** The random generator state remains exactly equal to the snapshot.
- **Why:** Metadata collection must not change later initialization or training randomness.

### ARM01u — test_reporting_preserves_train_eval_modes

This test aims to verify that _resolved_architecture preserves each module's train or eval mode.

Method: `ResolvedArchitectureTests.test_reporting_preserves_train_eval_modes`.

- **Given:** An LFNO in train mode with only its correction core switched to eval mode.
- **When:** Describe the model.
- **Expect:** Every module retains its original training flag, including the mixed predictor/core modes.
- **Why:** Temporarily evaluating a model for inspection must not alter subsequent training behavior.

### ARM01v — test_initialization_policy_omits_layers_absent_from_the_model

This test aims to verify that _resolved_architecture declares initialization only for layer families present in the model.

Method: `ResolvedArchitectureTests.test_initialization_policy_omits_layers_absent_from_the_model`.

- **Given:** Plain FNO, SNO and LFNO models, plus U-enhanced FNO, SNO and LSNO models.
- **When:** Inspect the Fourier, shearlet and soft-gate initialization policies.
- **Expect:** Absent layer families have null policies; an enhanced LSNO still reports its predictor's Fourier layers and gates.
- **Why:** A generic list of initialization rules would incorrectly imply that every model contains every layer type.

### ARM01w — test_native_normalization_reports_active_instance_norm_options

This test aims to verify that _resolved_architecture distinguishes disabled normalization from active instance normalization.

Method: `ResolvedArchitectureTests.test_native_normalization_reports_active_instance_norm_options`.

- **Given:** One native FNO without normalization and another with instance normalization in its single block.
- **When:** Describe their hidden normalization layers.
- **Expect:** The first reports null; the second reports two InstanceNorm operations with epsilon 1e-5, no affine parameters and no running statistics.
- **Why:** Parameter shapes alone cannot reveal this normalization, which has no learned affine state.

### ARM03a — test_complex_weights_count_two_real_scalars_each

This test aims to verify that _parameter_counts measures complex parameters in real scalar degrees of freedom.

Method: `ParameterCountTests.test_complex_weights_count_two_real_scalars_each`.

- **Given:** Three real parameters and two complex parameters in one module.
- **When:** Count total and trainable parameters.
- **Expect:** Both counts are seven, from three plus twice two.
- **Why:** Counting each complex Fourier coefficient as one would understate its independent real and imaginary components.

### ARM03b — test_shared_parameters_are_counted_once

This test aims to verify that _parameter_counts counts one shared tensor once despite multiple module paths.

Method: `ParameterCountTests.test_shared_parameters_are_counted_once`.

- **Given:** Two child modules reference the same three-element parameter.
- **When:** Count their parent module's parameters.
- **Expect:** Total and trainable counts are three, not six.
- **Why:** Repeated IU execution or shared modules must not inflate model capacity.

### ARM03c — test_frozen_parameters_remain_in_total_and_buffers_are_excluded

This test aims to verify that _parameter_counts separates trainable weights from frozen weights and fixed buffers.

Method: `ParameterCountTests.test_frozen_parameters_remain_in_total_and_buffers_are_excluded`.

- **Given:** Three trainable real weights, five frozen real weights and a seven-element buffer.
- **When:** Count model parameters.
- **Expect:** Total is eight and currently trainable is three; the buffer contributes to neither.
- **Why:** Transport pretraining freezes the core without deleting its parameters from the model.

### ARM04a — test_global_zero_creates_architecture_json

This test aims to verify that ArchitectureMetadata creates the resolved report on global rank zero.

Method: `ArchitectureCallbackTests.test_global_zero_creates_architecture_json`.

- **Given:** A missing run directory and a rank-zero trainer describing 8x8 FNO data.
- **When:** Invoke the fit-start callback.
- **Expect:** architecture.json contains the callback's complete plain JSON report.
- **Why:** Each fit needs a persistent architecture artifact alongside its settings and results.

### ARM04b — test_other_ranks_keep_checkpoint_report_without_writing_files

This test aims to verify that ArchitectureMetadata leaves filesystem publication to global rank zero.

Method: `ArchitectureCallbackTests.test_other_ranks_keep_checkpoint_report_without_writing_files`.

- **Given:** A nonzero-rank trainer and a missing output directory.
- **When:** Invoke the fit-start callback.
- **Expect:** An in-memory FNO report is available but the output directory remains absent.
- **Why:** Distributed workers need consistent checkpoint metadata without racing to create the same JSON file.

### ARM04c — test_existing_architecture_file_is_not_overwritten

This test aims to verify that ArchitectureMetadata refuses to replace an existing architecture artifact.

Method: `ArchitectureCallbackTests.test_existing_architecture_file_is_not_overwritten`.

- **Given:** architecture.json already contains a deliberately recognizable earlier report.
- **When:** Invoke the rank-zero fit-start callback for that output directory.
- **Expect:** FileExistsError and the original file bytes remain unchanged.
- **Why:** Reusing an output path must not silently rewrite the architecture associated with earlier results.

## test_linear_lifting.py

### BL01a — test_lift_matches_hand_computed_affine_values_including_negative_outputs

This test aims to verify that the shared lifting layer applies one affine map without a following activation.

Method: `LinearLiftingTests.test_lift_matches_hand_computed_affine_values_including_negative_outputs`.

- **Given:** Two input channels a=(-2,-1,0,1), b=(1,0,-1,-2), and a lift set to (2a-b+1/2, -a+3b-1/4).
- **When:** Apply the lift to the 2x2 field.
- **Expect:** Output channels are (-4.5,-1.5,1.5,4.5) and (4.75,0.75,-3.25,-7.25), exactly.
- **Why:** Negative values expose an unintended GELU or other hidden nonlinearity after the affine transformation.

### BL01b — test_flattened_native_lift_equals_a_biased_one_by_one_conv2d

This test aims to verify that the native affine lift is equivalent to a pointwise Conv2d on a spatial field.

Method: `LinearLiftingTests.test_flattened_native_lift_equals_a_biased_one_by_one_conv2d`.

- **Given:** A two-channel affine lift and an independent Conv2d with the same 2x2 weights and biases.
- **When:** Apply both to a rectangular two-sample field.
- **Expect:** Outputs agree within float32 convolution roundoff, with rtol and atol 1e-6.
- **Why:** Flattening the spatial axes for the native Conv1d must preserve the intended per-pixel channel transformation.

### BL01c — test_affine_lift_input_gradient_equals_the_sum_of_matrix_rows

This test aims to verify that the affine lifting derivative is the declared channel matrix without an activation factor.

Method: `LinearLiftingTests.test_affine_lift_input_gradient_equals_the_sum_of_matrix_rows`.

- **Given:** A lift with matrix rows (2,-1) and (-1,3), evaluated on inputs containing negative and positive values.
- **When:** Differentiate the sum of all lifted outputs with respect to the input.
- **Expect:** Every channel-zero gradient is one and every channel-one gradient is two, exactly.
- **Why:** A hidden activation or detached input would change this analytical derivative.

### BL01d — test_every_model_family_uses_one_biased_core_lift

This test aims to verify that all four public model families use one biased affine correction or operator lift.

Method: `LinearLiftingTests.test_every_model_family_uses_one_biased_core_lift`.

- **Given:** FNO, SNO, LFNO and LSNO models with three physical input channels and hidden width four.
- **When:** Inspect each operator core's lifting layer.
- **Expect:** One biased channel convolution maps five inputs to four for FNO/SNO, or seven inputs to four for LFNO/LSNO.
- **Why:** The shared lifting choice must apply consistently while retaining each family's coordinate features.

### BL01e — test_transport_predictor_uses_one_biased_lift_with_periodic_coordinates

This test aims to verify that StreamFunctionPredictor uses the same affine lifting architecture.

Method: `LinearLiftingTests.test_transport_predictor_uses_one_biased_lift_with_periodic_coordinates`.

- **Given:** A standalone predictor with three physical inputs and hidden width two.
- **When:** Inspect the predictor operator's lifting layer.
- **Expect:** One biased convolution maps seven channels, including four periodic coordinates, directly to width two.
- **Why:** Changing only the correction core would leave the transport network on a different lifting architecture.

### BL01f — test_unet_and_iterative_unet_preserve_the_single_lift_and_its_weights

This test aims to verify that U and IU enhancement preserve the source model's affine lift.

Method: `LinearLiftingTests.test_unet_and_iterative_unet_preserve_the_single_lift_and_its_weights`.

- **Given:** Each of the four model families with one affine lift, using two core blocks for U or one for a three-step IU.
- **When:** Apply the requested enhancement and compare its lift with the source.
- **Expect:** The enhanced core still has one lifting convolution with exactly the same weights and bias.
- **Why:** Replacing operator blocks must not silently reintroduce a nonlinear lift or reset its learned parameters.

### BL01g — test_projection_retains_two_layers_and_gelu

This test aims to verify that simplifying lifting leaves the output projection architecture unchanged.

Method: `LinearLiftingTests.test_projection_retains_two_layers_and_gelu`.

- **Given:** A shared operator with hidden width four and one output channel.
- **When:** Inspect its projection rather than its lifting layer.
- **Expect:** Two biased layers map 4 to 8 to 1 with GELU between them and no dropout.
- **Why:** The requested affine input lift must not accidentally remove the output projection's hidden nonlinear layer.

### BL01h — test_hidden_blocks_retain_the_native_spectral_skip_and_channel_mlp_structure

This test aims to verify that simplifying lifting leaves the native hidden block structure unchanged.

Method: `LinearLiftingTests.test_hidden_blocks_retain_the_native_spectral_skip_and_channel_mlp_structure`.

- **Given:** A width-four shared operator with two Fourier blocks.
- **When:** Inspect its spectral paths, skip paths and channel MLPs.
- **Expect:** Two native FNO blocks each retain a linear spectral skip, a 4-to-2-to-4 channel MLP and a soft-gated MLP skip, without normalization.
- **Why:** A focused lifting change must not also change the hidden update equation or model depth.

### BL01i — test_two_layer_native_lifting_checkpoint_is_rejected

This test aims to verify that a checkpoint containing a two-layer lift cannot load into the new affine lift.

Method: `LinearLiftingTests.test_two_layer_native_lifting_checkpoint_is_rejected`.

- **Given:** A native FNO state with lifting ratio two and a matching Spectralop operator whose lift has one layer.
- **When:** Strictly load the native state into the Spectralop operator.
- **Expect:** RuntimeError identifies incompatible lifting tensors.
- **Why:** Earlier nonlinear lifting weights must not be silently reinterpreted as the new affine architecture.

## test_prediction_inspection.py

### PI01a — test_selection_is_independent_of_catalog_order

This test aims to verify that _prediction_sample chooses the smallest record ID and its earliest window regardless of catalog order.

Method: `PredictionSampleTests.test_selection_is_independent_of_catalog_order`.

- **Given:** Windows from record-z at frame zero and record-a at frames two and zero, supplied in opposite orders.
- **When:** Select a training sample from each catalog.
- **Expect:** Both selections identify record-a with input frames zero and one.
- **Why:** Filesystem or dataset ordering must not select different inspection trajectories.

### PI01b — test_only_the_selected_sample_is_read

This test aims to verify that _prediction_sample reads one selected tensor pair without scanning scientific values.

Method: `PredictionSampleTests.test_only_the_selected_sample_is_read`.

- **Given:** Three training windows whose smallest record and earliest start occur at dataset index two.
- **When:** Select the inspection sample using the saved sample metadata.
- **Expect:** The dataset records exactly one access, at index two.
- **Why:** Selection must not load every window or inspect predictions before choosing an example.

### PI01c — test_history_unpacking_keeps_time_then_channel_order

This test aims to verify that _prediction_sample restores separate time and channel axes without reordering values.

Method: `PredictionSampleTests.test_history_unpacking_keeps_time_then_channel_order`.

- **Given:** Two history frames with two channels, packed as four 2-by-3 planes containing values zero through twenty-three.
- **When:** Unpack the selected model input for recursive forecasting.
- **Expect:** Frame zero contains planes zero and one, and frame one contains planes two and three.
- **Why:** Swapping temporal and physical channel axes would feed the wrong state back to the model.

### PI01d — test_one_step_reference_gets_one_time_axis

This test aims to verify that _prediction_sample presents a one-step target as a one-frame reference trajectory.

Method: `PredictionSampleTests.test_one_step_reference_gets_one_time_axis`.

- **Given:** One target with two 2-by-3 channels and no time axis in a one-step dataset.
- **When:** Read it for prediction inspection.
- **Expect:** The reference has shape 1-by-2-by-2-by-3 and preserves all target values.
- **Why:** One-step and rollout inspection must share the same time/channel/spatial contract.

### PI01e — test_one_step_metadata_uses_plural_target_fields

This test aims to verify that _prediction_sample normalizes one-step target metadata without losing its original time.

Method: `PredictionSampleTests.test_one_step_metadata_uses_plural_target_fields`.

- **Given:** A one-step window starting at frame four with target frame six at physical time 43.25.
- **When:** Prepare its inspection metadata.
- **Expect:** target_frames is [6], target_times is [43.25], mode is one_step and horizon is one.
- **Why:** Plot labels must describe the saved observations rather than inventing a new zero-based time axis.

### PI01f — test_rollout_metadata_keeps_original_frames_and_times

This test aims to verify that _prediction_sample retains every saved target identity in a rollout.

Method: `PredictionSampleTests.test_rollout_metadata_keeps_original_frames_and_times`.

- **Given:** A three-frame forecast following input frames four and five, with observation times beginning at 42.5.
- **When:** Prepare its inspection metadata.
- **Expect:** The original record, group, input metadata and target frames six through eight remain, with mode rollout and horizon three.
- **Why:** Forecast leads and physical observation coordinates describe different quantities and must not be confused.

### PI01g — test_preparing_sample_does_not_change_saved_metadata

This test aims to verify that _prediction_sample leaves the authoritative saved sample summary unchanged.

Method: `PredictionSampleTests.test_preparing_sample_does_not_change_saved_metadata`.

- **Given:** A one-step summary containing singular target_frame and target_time keys.
- **When:** Normalize the selected sample into plotting metadata.
- **Expect:** The original complete summary still equals its saved copy.
- **Why:** A derived inspection description must not rewrite the dataset provenance used elsewhere.

### PI01h — test_renderer_receives_each_channels_exact_values

This test aims to verify that _plot_prediction_channels passes the corresponding numerical and predicted channel to each renderer.

Method: `PredictionChannelTests.test_renderer_receives_each_channels_exact_values`.

- **Given:** Five two-channel reference frames and predictions equal to reference plus seven.
- **When:** Render a separate comparison for each physical channel.
- **Expect:** Renderer zero receives only channel u and renderer one receives only channel v, without value changes.
- **Why:** Channel mixing could produce plausible pictures of the wrong physical quantity.

### PI01i — test_renderer_labels_original_frames_and_physical_times

This test aims to verify that _plot_prediction_channels labels every forecast using its original frame and physical time.

Method: `PredictionChannelTests.test_renderer_labels_original_frames_and_physical_times`.

- **Given:** Target frames six through ten at times 43.25 through 43.75 in increments of 0.125.
- **When:** Prepare the labels shared by the PNG and GIF renderers.
- **Expect:** The labels are '6 · t=43.25', '7 · t=43.375', '8 · t=43.5', '9 · t=43.625' and '10 · t=43.75'.
- **Why:** Relabeling a forecast from time zero would misrepresent which part of the saved trajectory was predicted.

### PI01j — test_renderer_labels_channel_units_with_shared_unit_fallback

This test aims to verify that _plot_prediction_channels selects each channel's declared unit or the shared field unit.

Method: `PredictionChannelTests.test_renderer_labels_channel_units_with_shared_unit_fallback`.

- **Given:** Two channels with separate m and m/s units, a shared K unit, or no unit.
- **When:** Prepare their colorbar labels under each unit declaration.
- **Expect:** Labels are u (m)/v (m/s), u (K)/v (K), or bare u/v respectively.
- **Why:** Physical units must remain explicit without inventing missing metadata.

### PI01k — test_snapshot_indices_cover_first_middle_and_last_without_duplicates

This test aims to verify that _plot_prediction_channels selects valid first, middle and last snapshots for short or long horizons.

Method: `PredictionChannelTests.test_snapshot_indices_cover_first_middle_and_last_without_duplicates`.

- **Given:** Forecast horizons of one, two and five frames.
- **When:** Select the snapshots sent to the PNG renderer.
- **Expect:** The index lists are [0], [0,1] and [0,2,4] respectively.
- **Why:** Short forecasts must not repeat the same snapshot or request a frame beyond the available prediction.

### PI01l — test_channel_paths_are_relative_to_the_experiment

This test aims to verify that _plot_prediction_channels reports portable PNG and GIF paths for every channel.

Method: `PredictionChannelTests.test_channel_paths_are_relative_to_the_experiment`.

- **Given:** Two validation channels rendered under an experiment's plots/predictions directory.
- **When:** Collect their output metadata.
- **Expect:** Each channel name accompanies relative plots/predictions/val/channel-i.png and .gif paths.
- **Why:** Moving the experiment directory must not break the saved inspection links.

### PI01m — test_rollout_uses_predictions_without_future_truth_feedback

This test aims to verify that _save_prediction_plots forecasts recursively from each role's initial history without feeding future reference frames to the model.

Method: `PredictionForecastTests.test_rollout_uses_predictions_without_future_truth_feedback`.

- **Given:** Histories ending at three and thirteen, references 100/200/300, and a model that adds one to its newest input.
- **When:** Inspect three forecast steps for train and validation.
- **Expect:** Predictions are 4/5/6 and 14/15/16; successive inputs are [1,3], [3,4], [4,5] and the corresponding validation windows.
- **Why:** Teacher forcing would hide accumulated forecast error and overstate rollout quality.

### PI01n — test_inspection_reads_train_and_validation_only

This test aims to verify that _save_prediction_plots never reads held-out test samples.

Method: `PredictionForecastTests.test_inspection_reads_train_and_validation_only`.

- **Given:** One training and validation sample plus a test dataset that raises on every access.
- **When:** Save the post-training inspection comparisons.
- **Expect:** Only train and val are rendered, with one sample read from each selected role.
- **Why:** Training diagnostics must not consume test data before held-out evaluation.

### PI01o — test_saved_inspection_identifies_best_checkpoint_and_sample_policy

This test aims to verify that _save_prediction_plots records the exact checkpoint and deterministic sample policy used for inspection.

Method: `PredictionForecastTests.test_saved_inspection_identifies_best_checkpoint_and_sample_policy`.

- **Given:** A best checkpoint at checkpoints/best.ckpt and train/validation state-field samples.
- **When:** Collect the completed inspection description.
- **Expect:** The relative best checkpoint, state field, first_window_of_smallest_record_id policy and both source records are recorded.
- **Why:** A picture needs its source model and trajectory identity to be scientifically interpretable.

### PI01p — test_forecasts_use_the_trainers_root_device

This test aims to verify that _save_prediction_plots sends both inspection forecasts to the trainer's selected root device.

Method: `PredictionForecastTests.test_forecasts_use_the_trainers_root_device`.

- **Given:** A trainer whose root device is explicitly CPU and a working analytical forecast model.
- **When:** Save training and validation predictions while observing rollout calls.
- **Expect:** Both calls receive exactly the trainer's CPU device.
- **Why:** Inspection must use the selected execution device instead of assuming CUDA device zero.

### PI01q — test_loader_restores_selected_checkpoint_weights

This test aims to verify that _load_prediction_model restores the explicitly selected checkpoint rather than last-epoch or newly initialized weights.

Method: `PredictionCheckpointTests.test_loader_restores_selected_checkpoint_weights`.

- **Given:** A best checkpoint adding two, a last checkpoint adding nine and a fresh model adding minus five.
- **When:** Load the best checkpoint through the real OperatorModule checkpoint loader and predict from an input of three.
- **Expect:** The restored model predicts five exactly and resides on CPU.
- **Why:** Post-training figures must show the model selected by validation, even when final-epoch weights differ.

### PI01r — test_loading_preserves_cpu_rng_state

This test aims to verify that _load_prediction_model restores the caller's CPU random state after constructing a checkpoint model.

Method: `PredictionCheckpointTests.test_loading_preserves_cpu_rng_state`.

- **Given:** A replacement model factory that deliberately consumes seven Torch random numbers during construction.
- **When:** Load the best checkpoint while comparing CPU RNG state before and after.
- **Expect:** The complete RNG state is unchanged.
- **Why:** Producing inspection artifacts must not perturb later random operations or reproducibility.

## test_prediction_inspection_run.py

### PI02a — test_completed_run_records_independent_training_and_validation_horizons

This test aims to verify that run_training records each inspection's configured forecast horizon.

Method: `PredictionInspectionRunTests.test_completed_run_records_independent_training_and_validation_horizons`.

- **Given:** A real two-channel wave fit with history two, train rollout horizon three and validation rollout horizon two.
- **When:** Read prediction_plots from the completed result.
- **Expect:** Training targets frames 2,3,4; validation targets 2,3; both retain input frames 0,1 and their physical times.
- **Why:** Reusing one role's horizon would mislabel the other role's prediction inspection.

### PI02b — test_selection_uses_the_smallest_record_in_each_saved_role

This test aims to verify that prediction inspection selects the smallest saved record ID independently of dataset order.

Method: `PredictionInspectionRunTests.test_selection_uses_the_smallest_record_in_each_saved_role`.

- **Given:** Post-fit datasets reordered by descending record ID, with distinct saved train, validation and test memberships.
- **When:** Read the two selected inspection identities.
- **Expect:** Each record/group pair is the smallest record ID in its own role and neither selected record belongs to test.
- **Why:** An arbitrary first batch or catalog record could choose a different trajectory or cross a scientific role boundary.

### PI02c — test_each_wave_channel_has_a_readable_png_and_complete_gif

This test aims to verify that real prediction rendering publishes both image formats for every field channel.

Method: `PredictionInspectionRunTests.test_each_wave_channel_has_a_readable_png_and_complete_gif`.

- **Given:** Completed train and validation inspections of a two-channel wave trajectory.
- **When:** Open each channel's manifest paths with Pillow.
- **Expect:** Each role has two named channels, readable PNG files and GIFs containing exactly its forecast-frame count.
- **Why:** A completed result must link to actual multichannel inspection artifacts, not only promise filenames.

### PI02d — test_rendered_predictions_match_an_independent_best_checkpoint_forecast

This test aims to verify that inspection predictions come from the selected best checkpoint.

Method: `PredictionInspectionRunTests.test_rendered_predictions_match_an_independent_best_checkpoint_forecast`.

- **Given:** A completed wave fit whose live model and last checkpoint were deliberately changed to constant outputs 123 and 456 before inspection.
- **When:** Independently load the untouched best checkpoint and recursively forecast each selected history.
- **Expect:** Every rendered prediction channel exactly matches that independent CPU forecast and the manifest points to best_checkpoint.
- **Why:** Plotting the final in-memory model or last checkpoint could misrepresent the model selected by validation.

### PI02e — test_rendered_reference_uses_the_selected_saved_target_observations

This test aims to verify that prediction inspection renders the selected trajectory's actual saved target values.

Method: `PredictionInspectionRunTests.test_rendered_reference_uses_the_selected_saved_target_observations`.

- **Given:** Saved two-channel wave trajectories and the completed inspection manifest.
- **When:** Compare each renderer reference array to the independently loaded record at the manifest's target frames.
- **Expect:** Values exactly equal the saved observations after the explicit float32 training cast.
- **Why:** A correct prediction paired with another trajectory or offset target would make the visual error misleading.

### PI02f — test_inspection_completes_without_reading_test_fields

This test aims to verify that training and post-fit inspection never slice held-out test fields.

Method: `PredictionInspectionRunTests.test_inspection_completes_without_reading_test_fields`.

- **Given:** All test records raise on field access at the selected-dataset boundary after saved-artifact verification.
- **When:** Complete the real fit and render its prediction artifacts.
- **Expect:** Successful completion, every saved test record guarded, and no test inspection entry or directory.
- **Why:** Automatic inspection must remain within the selected train and validation data.

### PI02g — test_benchmark_worker_publishes_one_step_inspections

This test aims to verify that a shared-data benchmark worker publishes one-step prediction inspections through the common result hook.

Method: `PredictionInspectionPublicationTests.test_benchmark_worker_publishes_one_step_inspections`.

- **Given:** One small FNO benchmark run with scalar diffusion data and one-frame histories.
- **When:** Prepare shared data and complete its real worker fit.
- **Expect:** The completed result contains train and validation inspections targeting frame one, with readable one-frame GIFs.
- **Why:** The benchmark replaces run-metadata callbacks but must retain automatic prediction artifacts.

### PI02h — test_nonzero_rank_does_not_enter_prediction_or_result_publication

This test aims to verify that _save_result performs no publication on nonzero ranks.

Method: `PredictionInspectionPublicationTests.test_nonzero_rank_does_not_enter_prediction_or_result_publication`.

- **Given:** A nonzero-rank trainer with no logger or model, and a prediction writer that deliberately raises if called.
- **When:** Request result publication.
- **Expect:** The call returns without entering the writer or creating the output directory.
- **Why:** Distributed workers must not race to render and publish the same result artifacts.

### PI02i — test_prediction_failure_prevents_a_completed_result

This test aims to verify that _save_result does not declare completion after prediction inspection fails.

Method: `PredictionInspectionPublicationTests.test_prediction_failure_prevents_a_completed_result`.

- **Given:** A rank-zero trainer, a successful loss-plot stub and a prediction writer that raises an intentional rendering failure.
- **When:** Publish the result.
- **Expect:** The failure propagates and result.json is absent.
- **Why:** A completed run must not advertise missing required prediction artifacts.

### PI03a — test_two_rank_fit_renders_and_publishes_once_after_training

This test aims to verify that a real two-rank CPU fit renders prediction inspections once on global rank zero.

Method: `DistributedPredictionInspectionTests.test_two_rank_fit_renders_and_publishes_once_after_training`.

- **Given:** A two-process FNO experiment with one-step train/validation data and a worker probe around the actual prediction writer.
- **When:** Launch the full CLI through torchrun and finish post-fit rendering after distributed training.
- **Expect:** Exactly one writer call reports rank zero; one completed result links to readable train and validation PNG/GIF pairs.
- **Why:** Rank checks and device handling must still work after Lightning finishes and tears down the distributed fit.

## test_resolution_transfer.py

### RST01a — test_reference_grid_retains_its_nyquist_mode

This test aims to verify that SNOConv2d leaves reference-grid behavior unchanged.

Method: `ResolutionTransferTests.test_reference_grid_retains_its_nyquist_mode`.

- **Given:** An identity fullband layer on 8 by 10 and its column Nyquist cosine.
- **When:** Evaluate on the declared reference grid.
- **Expect:** The alternating field is reconstructed within float32 FFT rounding.
- **Why:** The transfer cutoff must not remove frequencies during ordinary training.

### RST01b — test_finer_grid_preserves_shared_signed_modes

This test aims to verify that SNOConv2d maps signed physical frequencies correctly.

Method: `ResolutionTransferTests.test_finer_grid_preserves_shared_signed_modes`.

- **Given:** An 8 by 10 fullband identity and cosine modes with row indices -3 and 3.
- **When:** Evaluate their samples on an 18 by 24 grid.
- **Expect:** Each cosine is preserved within 3e-6 absolute float32 FFT error.
- **Why:** Negative rows need signed-frequency placement, not a leading-array crop.

### RST01c — test_transfer_removes_reference_nyquist_and_higher_modes

This test aims to verify that SNOConv2d applies the strict reference cutoff.

Method: `ResolutionTransferTests.test_transfer_removes_reference_nyquist_and_higher_modes`.

- **Given:** An 8 by 10 reference layer and finer-grid modes at or above either cutoff.
- **When:** Evaluate modes (4,1), (-4,1), (0,5), (6,1) and (0,7) on 16 by 20.
- **Expect:** Every output is zero within 2e-6 absolute sampling/FFT error.
- **Why:** Transferred spectra must not invent trained Nyquist interpretations or new bandwidth.

### RST01d — test_finer_mode_uses_reference_bank_statistics

This test aims to verify that SNOConv2d preserves learned reference-frequency responses.

Method: `ResolutionTransferTests.test_finer_mode_uses_reference_bank_statistics`.

- **Given:** A 16 by 20 directional layer with nonzero coefficients in all four basis terms.
- **When:** Evaluate the same mode on 16 by 20 and 32 by 40, then sample every second output pixel.
- **Expect:** Responses agree within 3e-6 absolute and 2e-5 relative FFT rounding.
- **Why:** Recomputing basis normalization at the evaluation grid changes a learned multiplier.

### RST01e — test_transfer_keeps_reference_band_count

This test aims to verify that SNOConv2d does not add untrained finer-grid bands.

Method: `ResolutionTransferTests.test_transfer_keeps_reference_band_count`.

- **Given:** A 64 reference layer with seven radial levels, retaining 57 sampled bands.
- **When:** Evaluate a 128 by 128 input with the same layer.
- **Expect:** The learned coefficient tensor still has exactly 57 bands.
- **Why:** A fresh 128 bank would contain 89 bands and introduce untrained parameters.

### RST01f — test_transfer_preserves_parameter_and_buffer_objects

This test aims to verify that SNOConv2d reuses its registered state during transfer.

Method: `ResolutionTransferTests.test_transfer_preserves_parameter_and_buffer_objects`.

- **Given:** References and value copies of every parameter and buffer in an 8 by 10 layer.
- **When:** Evaluate on 16 by 20.
- **Expect:** Every registered object and value remains unchanged.
- **Why:** Validation must not invalidate optimizer parameter references or change checkpoint state.

### RST01g — test_transferred_weight_receives_the_analytical_gradient

This test aims to verify that SNOConv2d keeps gradients to shared coefficients.

Method: `ResolutionTransferTests.test_transferred_weight_receives_the_analytical_gradient`.

- **Given:** A fullband multiplier a=1 and one unit-amplitude cosine on 16 by 20.
- **When:** Differentiate the mean squared output through the 8 by 10 reference layer.
- **Expect:** The constant coefficient derivative is 2*a*mean(cosine^2)=1.
- **Why:** Frequency gathering and output scattering must retain the learned coefficient graph.

### RST01h — test_transferred_input_receives_the_analytical_gradient

This test aims to verify that SNOConv2d keeps gradients to a supported input mode.

Method: `ResolutionTransferTests.test_transferred_input_receives_the_analytical_gradient`.

- **Given:** A unit-gain shared cosine on 16 by 20 with requires_grad=True.
- **When:** Differentiate the mean squared output through an 8 by 10 layer.
- **Expect:** The input derivative equals 2*input/320 within 2e-8 absolute rounding.
- **Why:** Recursive predictions must remain differentiable when evaluated on finer grids.

### RST01i — test_finer_skip_transform_preserves_storage

This test aims to verify that SNOConv2d.transform preserves a finer-grid skip tensor.

Method: `ResolutionTransferTests.test_finer_skip_transform_preserves_storage`.

- **Given:** A 16 by 20 tensor and an 8 by 10 reference layer.
- **When:** Transform the skip path with output_shape=(16,20).
- **Expect:** The exact supplied tensor object is returned.
- **Why:** Resolution transfer must not interpolate or copy native pointwise skip paths.

### RST01j — test_transfer_rejects_coarser_axes

This test aims to verify that SNOConv2d rejects unsupported spatial downsampling.

Method: `ResolutionTransferTests.test_transfer_rejects_coarser_axes`.

- **Given:** An 8 by 10 reference and runtime shapes (6,20) and (16,8).
- **When:** Evaluate each grid.
- **Expect:** ValueError identifies the coarser spatial size.
- **Why:** This transfer rule defines extension to finer grids, not a restriction policy.

### RST01k — test_transfer_requires_even_reference_and_runtime_axes

This test aims to verify that SNOConv2d rejects unsupported odd-grid transfers.

Method: `ResolutionTransferTests.test_transfer_requires_even_reference_and_runtime_axes`.

- **Given:** Reference/runtime pairs (8,10)/(16,21) and (8,9)/(16,20).
- **When:** Evaluate the differing resolution.
- **Expect:** ValueError identifies the even-grid transfer requirement.
- **Why:** Nyquist treatment for odd/even transfer is not silently inferred.

### RST01l — test_minimum_even_reference_has_no_negative_row_slice

This test aims to verify that SNOConv2d handles a two-row reference cutoff.

Method: `ResolutionTransferTests.test_minimum_even_reference_has_no_negative_row_slice`.

- **Given:** A 2 by 4 identity reference layer and a row-constant mode on 4 by 8.
- **When:** Evaluate the finer grid.
- **Expect:** The field is preserved within 1e-6 absolute float32 rounding.
- **Why:** With no retained negative rows, an empty slice must not become the whole spectrum.

### RST02a — test_native_sno_blocks_accept_finer_inputs

This test aims to verify that build_sno integrates transfer with native blocks.

Method: `ResolutionTransferTests.test_native_sno_blocks_accept_finer_inputs`.

- **Given:** A two-layer SNO with reference size 8 by 10 and two input channels.
- **When:** Evaluate a batch of three inputs on 16 by 20.
- **Expect:** A finite tensor with shape (3,1,16,20).
- **Why:** Spectral layers, native skip transforms and projection must agree on runtime resolution.

### RST02b — test_lagrangian_identity_prediction_transfers_to_finer_grid

This test aims to verify that initialized LSNO and LFNO preserve the selected finer-grid field.

Method: `ResolutionTransferTests.test_lagrangian_identity_prediction_transfers_to_finer_grid`.

- **Given:** Zero-output-projection models with reference 8 by 10 and a 16 by 20 two-channel history.
- **When:** Evaluate each Lagrangian family on the finer grid.
- **Expect:** The prediction equals the last channel within 2e-6 interpolation rounding.
- **Why:** Reference-size guards and transport smoothing must support the common runtime grid.

### RST02c — test_lagrangian_reference_output_is_unchanged_after_transfer

This test aims to verify that finer-grid evaluation leaves subsequent reference predictions unchanged.

Method: `ResolutionTransferTests.test_lagrangian_reference_output_is_unchanged_after_transfer`.

- **Given:** An LSNO with a nonzero correction projection and an 8 by 10 reference input.
- **When:** Evaluate on reference, finer, then reference grids without updating parameters.
- **Expect:** The two reference predictions agree exactly.
- **Why:** Validation must not replace a training bank or mutate model resolution state.

### RST02d — test_checkpoint_after_transfer_replays_both_grids

This test aims to verify that Lagrangian checkpoints retain their training-reference meaning.

Method: `ResolutionTransferTests.test_checkpoint_after_transfer_replays_both_grids`.

- **Given:** An LSNO evaluated at 16 by 20 after construction for 8 by 10.
- **When:** Save its state, load with weights_only=True, and restore the same reference constructor.
- **Expect:** Predictions replay exactly on both grids.
- **Why:** A validation pass must not require constructing the checkpoint at the validation grid.

### RST03a — test_explicit_smoothing_scales_by_each_reference_axis

This test aims to verify that Lagrangian explicit sigma preserves its physical width.

Method: `ResolutionTransferTests.test_explicit_smoothing_scales_by_each_reference_axis`.

- **Given:** Reference size 8 by 10, sigma=(0.5,1) and runtime size 16 by 30.
- **When:** Resolve the predictor smoothing widths.
- **Expect:** Pixel widths (1,3), independently scaled by each axis.
- **Why:** Holding pixels constant would change the transport predictor's physical smoothing.

### RST03b — test_default_smoothing_uses_runtime_resolution

This test aims to verify that Lagrangian default sigma uses the runtime grid.

Method: `ResolutionTransferTests.test_default_smoothing_uses_runtime_resolution`.

- **Given:** A reference 8 by 10 predictor with sigma=None.
- **When:** Resolve smoothing on 16 by 30.
- **Expect:** Pixel widths (16/64,30/64).
- **Why:** Default physical smoothing must remain the same on reference and finer grids.

### RST03c — test_standalone_sigma_retains_pixel_semantics_without_reference

This test aims to verify that standalone StreamFunctionPredictor keeps explicit pixel widths.

Method: `ResolutionTransferTests.test_standalone_sigma_retains_pixel_semantics_without_reference`.

- **Given:** A standalone predictor with sigma=(0.5,1) and no reference_size.
- **When:** Resolve smoothing on 16 by 30.
- **Expect:** The original widths (0.5,1).
- **Why:** Reference-based scaling must be explicit rather than inferred from the first input.

### RST03d — test_forward_applies_resolved_smoothing

This test aims to verify that StreamFunctionPredictor uses scaled sigma in its computation.

Method: `ResolutionTransferTests.test_forward_applies_resolved_smoothing`.

- **Given:** Reference 8 by 10, sigma=(0.5,1), scale=0.2 and a prescribed 16 by 20 sine stream.
- **When:** Run the predictor with only its neural stream output replaced by that known field.
- **Expect:** The curl of explicit smoothing with sigma=(1,2), multiplied by 0.2.
- **Why:** Correct metadata alone would not establish that the velocity uses physical smoothing.

### RST03e — test_reference_size_is_copied

This test aims to verify that StreamFunctionPredictor owns its smoothing reference declaration.

Method: `ResolutionTransferTests.test_reference_size_is_copied`.

- **Given:** A predictor constructed with caller-owned reference_size=[8,10].
- **When:** Mutate that list to [16,20].
- **Expect:** The predictor retains (8,10) and resolves sigma=1 to (2,2) at 16 by 20.
- **Why:** Configuration edits must not silently change an existing model's physical smoothing.

### RST03f — test_predictor_checkpoint_rejects_different_smoothing_reference

This test aims to verify that predictor checkpoints reject changed reference-grid semantics.

Method: `ResolutionTransferTests.test_predictor_checkpoint_rejects_different_smoothing_reference`.

- **Given:** Equal-shaped predictors with reference sizes 8 by 10 and 16 by 20.
- **When:** Load the first predictor's state into the second.
- **Expect:** ValueError identifies a configuration mismatch.
- **Why:** Equal parameter shapes do not imply equal physical Gaussian widths.

### RST03g — test_predictor_reference_requires_a_sequence

This test aims to verify that StreamFunctionPredictor rejects scalar reference grids.

Method: `ResolutionTransferTests.test_predictor_reference_requires_a_sequence`.

- **Given:** reference_size set to an integer, string or dictionary.
- **When:** Construct a predictor.
- **Expect:** TypeError identifies reference_size.
- **Why:** One number must not silently imply an undeclared pair of spatial axes.

### RST03h — test_predictor_reference_requires_two_axes

This test aims to verify that StreamFunctionPredictor requires two reference dimensions.

Method: `ResolutionTransferTests.test_predictor_reference_requires_two_axes`.

- **Given:** Empty, one-element and three-element reference_size sequences.
- **When:** Construct a predictor.
- **Expect:** ValueError identifies reference_size.
- **Why:** Physical smoothing scaling needs exactly one declared spacing per spatial axis.

### RST03i — test_predictor_reference_axes_require_integers

This test aims to verify that StreamFunctionPredictor rejects noninteger reference dimensions.

Method: `ResolutionTransferTests.test_predictor_reference_axes_require_integers`.

- **Given:** Boolean, float and string values in a two-axis reference_size.
- **When:** Construct a predictor.
- **Expect:** TypeError identifies the offending reference_size axis.
- **Why:** Grid counts must not be coerced or mistaken for numerical scale factors.

### RST03j — test_predictor_reference_axes_require_two_pixels

This test aims to verify that StreamFunctionPredictor rejects degenerate reference axes.

Method: `ResolutionTransferTests.test_predictor_reference_axes_require_two_pixels`.

- **Given:** A zero, negative or one-pixel axis in reference_size.
- **When:** Construct a predictor.
- **Expect:** ValueError identifies the offending reference_size axis.
- **Why:** Periodic curl and sampling require at least two points on each declared axis.

### RST03k — test_predictor_reference_requires_even_height

This test aims to verify that StreamFunctionPredictor rejects an unsupported odd reference height.

Method: `ResolutionTransferTests.test_predictor_reference_requires_even_height`.

- **Given:** reference_size=(7,10).
- **When:** Construct a predictor.
- **Expect:** ValueError identifies the even-height requirement.
- **Why:** A declared reference grid must itself satisfy the native Fourier predictor contract.

## test_resolution_workflow.py

### RW01a — test_all_families_finish_with_distinct_role_grids

This test aims to verify that every campaign model trains and validates on its assigned grid.

Method: `ResolutionWorkflowTests.test_all_families_finish_with_distinct_role_grids`.

- **Given:** FNO, SNO, LFNO and LSNO with 8x8 training and 16x16 evaluation views of disjoint 32x32 source trajectories.
- **When:** Complete one rollout-training epoch and read each saved run.
- **Expect:** Completed runs report train 8x8 and validation/test 16x16.
- **Why:** A successful constructor does not show that Lightning can switch grids within a fit.

### RW01b — test_saved_validation_loss_replays_on_the_fine_grid

This test aims to verify that checkpoint selection measured actual fine-grid predictions.

Method: `ResolutionWorkflowTests.test_saved_validation_loss_replays_on_the_fine_grid`.

- **Given:** Four saved best checkpoints and 16x16 validation views sampled with stride two from untouched 32x32 trajectories.
- **When:** Independently replay two self-fed forecasts and compute task and transport terms.
- **Expect:** Mean total losses match saved best_validation_loss within float32 reduction tolerance.
- **Why:** Validating interpolated coarse predictions or reading the training role would select another objective.

### RW01c — test_prediction_inspections_keep_each_roles_grid

This test aims to verify that final prediction plots use each role's native sampled resolution.

Method: `ResolutionWorkflowTests.test_prediction_inspections_keep_each_roles_grid`.

- **Given:** Finished fits with coarse training and fine validation trajectories.
- **When:** Capture arrays sent to the prediction renderer and read its manifest.
- **Expect:** Training images use 8x8 and validation images use 16x16 for every family.
- **Why:** A shared training description must not downsample validation inspections silently.

### RW01d — test_test_forecasts_are_computed_at_fine_resolution

This test aims to verify that held-out evaluation returns full fine-grid forecasts.

Method: `ResolutionWorkflowTests.test_test_forecasts_are_computed_at_fine_resolution`.

- **Given:** Four checkpoints trained at 8x8 and unseen 32x32 test records sampled at stride two.
- **When:** Evaluate and capture individual and family-comparison predictions.
- **Expect:** Every predicted field is 16x16 and summary.csv records [16,16].
- **Why:** Upscaling stored coarse predictions would not exercise the transferred spectral layers.

### RW01e — test_test_errors_match_direct_fine_grid_checkpoint_predictions

This test aims to verify that held-out metrics compare checkpoint predictions against native test pixels.

Method: `ResolutionWorkflowTests.test_test_errors_match_direct_fine_grid_checkpoint_predictions`.

- **Given:** A saved transferred SNO and a 16x16 view of a 32x32 test trajectory.
- **When:** Forecast two steps directly and through the evaluation writer.
- **Expect:** Recorded L2 values match independent full-field Euclidean errors.
- **Why:** Correct output shapes alone cannot detect coarse-grid or wrong-target metric computation.

### RW01f — test_pretraining_records_only_coarse_training_members

This test aims to verify that transport pretraining retains the coarse training role.

Method: `ResolutionWorkflowTests.test_pretraining_records_only_coarse_training_members`.

- **Given:** LFNO and LSNO transport stages before joint fitting on a four-fold preparation.
- **When:** Inspect their saved one-step sample lineage.
- **Expect:** All samples belong to train and the pretraining field is 8x8.
- **Why:** Changing validation resolution must not feed fine held-out fields to the transport optimizer.

### RW01g — test_architecture_artifact_records_source_and_role_grids

This test aims to verify that saved architecture reports distinguish reference and observation grids.

Method: `ResolutionWorkflowTests.test_architecture_artifact_records_source_and_role_grids`.

- **Given:** A completed SNO with an 8x8 reference bank and 32x32 source data.
- **When:** Read architecture.json and the selected checkpoint's embedded report.
- **Expect:** Both identify source32, train8, val16, test16 and strides4/2/2.
- **Why:** A single unlabeled size would make later reconstruction and interpretation ambiguous.

### RW01h — test_resolution_transfer_report_excludes_reference_nyquist

This test aims to verify that a fine-grid architecture description reports the strict reference cutoff.

Method: `ResolutionWorkflowTests.test_resolution_transfer_report_excludes_reference_nyquist`.

- **Given:** An 8x8 SNO checkpoint described at its 16x16 evaluation grid.
- **When:** Resolve its runtime architecture metadata.
- **Expect:** The spectral branch keeps seven signed vertical bins and four nonnegative horizontal bins.
- **Why:** Reporting all fine-grid bins would claim spectral parameters that were never trained.

### RW01i — test_evaluation_figures_use_the_same_sampled_reference_grid

This test aims to verify that evaluation plots sample the numerical reference at the test stride.

Method: `ResolutionWorkflowTests.test_evaluation_figures_use_the_same_sampled_reference_grid`.

- **Given:** A 32x32 source trajectory and two 16x16 test predictions with stride two.
- **When:** Pass them through the evaluation figure adapter with the renderer mocked.
- **Expect:** The reference pixels equal source frames two and three sliced at every second point.
- **Why:** Comparing fine-grid predictions to an unsampled source would misalign values or fail rendering.

### RW01j — test_evaluation_checks_coordinates_discarded_by_sampling

This test aims to verify that test evaluation validates the entire source geometry before sampling.

Method: `ResolutionWorkflowTests.test_evaluation_checks_coordinates_discarded_by_sampling`.

- **Given:** A stride-two test record whose source x coordinate at discarded index one was changed.
- **When:** Check its compatibility with the saved fit.
- **Expect:** A grid mismatch error although all retained coordinates remain unchanged.
- **Why:** Spatial sampling must not hide an incompatible scientific source grid.

### RW02a — test_selection_rejects_different_validation_grids

This test aims to verify that family ranking rejects scores obtained at different resolutions.

Method: `ResolutionCriterionTests.test_selection_rejects_different_validation_grids`.

- **Given:** Two otherwise identical FNO fits validated at 64x64 and 128x128.
- **When:** Select the family winner by saved validation loss.
- **Expect:** A ValueError identifies incompatible validation criteria.
- **Why:** A lower coarse-grid error must not silently compete with a fine-grid validation score.

### RW03a — test_two_rank_sno_fit_validates_on_the_finer_grid

This test aims to verify that distributed SNO fitting switches to a finer validation grid without replacing its reference buffers.

Method: `DistributedResolutionTests.test_two_rank_sno_fit_validates_on_the_finer_grid`.

- **Given:** Two CPU ranks, four 8x8 training views and two disjoint 16x16 validation trajectories.
- **When:** Run one rollout epoch through the real torchrun CLI and independently replay its selected checkpoint.
- **Expect:** The fit completes with world_size two and its saved validation loss matches native 16x16 predictions.
- **Why:** Single-process grid transfer does not exercise DDP buffer broadcasts or distributed validation aggregation.

## test_spatial_configuration.py

### SRC01a — test_omitted_strides_keep_every_source_point

This test aims to verify that load_experiment_config defaults every role to stride one.

Method: `SpatialConfigurationTests.test_omitted_strides_keep_every_source_point`.

- **Given:** An experiment whose data section omits spatial_stride.
- **When:** Resolve the JSON configuration.
- **Expect:** train, val and test each explicitly contain stride one.
- **Why:** A configuration without spatial sampling must retain its full source grid.

### SRC01b — test_explicit_role_strides_are_preserved

This test aims to verify that load_experiment_config preserves different train and evaluation strides.

Method: `SpatialConfigurationTests.test_explicit_role_strides_are_preserved`.

- **Given:** An eight-point source with train stride two and validation/test stride one.
- **When:** Resolve the JSON configuration.
- **Expect:** The saved mapping remains train=2, val=1 and test=1.
- **Why:** Resolving one role must not silently apply its resolution to the other roles.

### SRC01c — test_stride_mapping_is_owned

This test aims to verify that _spatial_stride_settings owns the resolved role mapping.

Method: `SpatialConfigurationTests.test_stride_mapping_is_owned`.

- **Given:** A caller dictionary with train stride two and both evaluation strides one.
- **When:** Resolve it and then change the caller's training stride to four.
- **Expect:** The resolved training stride stays two.
- **Why:** Later request edits must not silently change the data used by an existing fit.

### SRC01d — test_supplied_mapping_requires_every_role

This test aims to verify that load_experiment_config rejects an omitted role in a supplied stride mapping.

Method: `SpatialConfigurationTests.test_supplied_mapping_requires_every_role`.

- **Given:** The explicit mapping is missing train, val or test.
- **When:** Resolve each JSON configuration.
- **Expect:** ValueError names the missing data.spatial_stride setting.
- **Why:** An explicitly configured transfer must declare the resolution of every role.

### SRC01e — test_unknown_stride_role_is_rejected

This test aims to verify that load_experiment_config rejects misspelled spatial roles.

Method: `SpatialConfigurationTests.test_unknown_stride_role_is_rejected`.

- **Given:** A complete stride mapping also contains validation=1.
- **When:** Resolve the JSON configuration.
- **Expect:** ValueError identifies the unknown data.spatial_stride setting.
- **Why:** Ignoring a misspelled role could evaluate on an unintended grid.

### SRC01f — test_stride_section_requires_an_object

This test aims to verify that load_experiment_config refuses nonmapping spatial strides.

Method: `SpatialConfigurationTests.test_stride_section_requires_an_object`.

- **Given:** spatial_stride is null, two, a string or a three-item list.
- **When:** Resolve each JSON configuration.
- **Expect:** TypeError requires data.spatial_stride to be a JSON object.
- **Why:** A scalar or positional list cannot explicitly identify each scientific role.

### SRC01g — test_each_stride_requires_an_integer

This test aims to verify that load_experiment_config does not coerce role strides into integers.

Method: `SpatialConfigurationTests.test_each_stride_requires_an_integer`.

- **Given:** Each role in turn receives True, 2.0, '2' or null.
- **When:** Resolve each JSON configuration.
- **Expect:** TypeError names that role's stride.
- **Why:** Sampling indices must have an explicit integer interpretation.

### SRC01h — test_each_stride_must_be_positive

This test aims to verify that load_experiment_config refuses zero or negative spatial strides.

Method: `SpatialConfigurationTests.test_each_stride_must_be_positive`.

- **Given:** Each role in turn receives zero or minus one.
- **When:** Resolve each JSON configuration.
- **Expect:** ValueError names that role's stride.
- **Why:** Empty or reversed spatial sampling is not a supported role grid.

### SRC01i — test_generated_grid_must_be_divisible_for_every_role

This test aims to verify that load_experiment_config rejects uneven sampling before simulation.

Method: `SpatialConfigurationTests.test_generated_grid_must_be_divisible_for_every_role`.

- **Given:** An eight-point generated grid with stride three for one role.
- **When:** Resolve each role's request without preparing data.
- **Expect:** ValueError identifies the stride that does not divide grid size eight.
- **Why:** Periodic subsampling must have equal spacing across its wrap boundary.

### SRC01j — test_existing_source_can_defer_dimension_checks_until_loading

This test aims to verify that load_experiment_config accepts strides before an imported grid is read.

Method: `SpatialConfigurationTests.test_existing_source_can_defer_dimension_checks_until_loading`.

- **Given:** A data path without a generation request and explicit strides 2/1/1.
- **When:** Resolve the JSON configuration.
- **Expect:** The role mapping is preserved without reading or creating the source.
- **Why:** Imported field dimensions are unavailable to the configuration-only API.

### SRC01k — test_portable_settings_preserve_role_strides

This test aims to verify that saved_experiment_config retains every role's sampling declaration.

Method: `SpatialConfigurationTests.test_portable_settings_preserve_role_strides`.

- **Given:** A resolved experiment with strides 2/1/1.
- **When:** Save portable settings and load them again from the temporary directory.
- **Expect:** All three strides equal their original values.
- **Why:** Moving an experiment must not change the resolution of its saved training or evaluation task.

### SRC02a — test_campaign_declares_training_and_evaluation_resolutions

This test aims to verify that expand_benchmark retains the campaign's 64-to-128 role grid declaration.

Method: `SpatialBenchmarkTests.test_campaign_declares_training_and_evaluation_resolutions`.

- **Given:** Canonical size 128 with strides 2/1/1, or narrow-ridge size 256 with strides 4/2/2.
- **When:** Expand every case, family and fold.
- **Expect:** Each run retains its declared strides, giving grids 64/128/128 for train/val/test.
- **Why:** Fine-grid evaluation must not silently reuse the training stride.

### SRC02b — test_campaign_fixed_models_use_the_training_grid

This test aims to verify that expand_benchmark builds fixed spectral banks at the training resolution.

Method: `SpatialBenchmarkTests.test_campaign_fixed_models_use_the_training_grid`.

- **Given:** Source size 128 with training stride two, or ridge size 256 with training stride four.
- **When:** Inspect every expanded fixed-grid model declaration.
- **Expect:** Each size is [64,64], independently of the fine validation and test grids.
- **Why:** A training reference bank must not be constructed at an unseen evaluation resolution.

### SRC02c — test_campaign_fno_does_not_receive_a_fixed_size

This test aims to verify that expand_benchmark leaves native FNO resolution handling explicit.

Method: `SpatialBenchmarkTests.test_campaign_fno_does_not_receive_a_fixed_size`.

- **Given:** The campaign's FNO fits train on spatially sampled 64-by-64 fields.
- **When:** Inspect their public constructor settings.
- **Expect:** No size argument is passed to FNO.
- **Why:** Deriving a reference bank for other families must not invent an unsupported native FNO argument.

### SRC02d — test_omitted_benchmark_strides_preserve_source_resolution

This test aims to verify that expand_benchmark defaults an omitted role stride declaration to one.

Method: `SpatialBenchmarkTests.test_omitted_benchmark_strides_preserve_source_resolution`.

- **Given:** A small benchmark with an eight-point source and no spatial_stride setting.
- **When:** Expand its two history configurations.
- **Expect:** Both runs explicitly retain train=val=test=1.
- **Why:** Existing explicit source grids must not be reduced by an unrelated campaign example's defaults.

### SRC02e — test_benchmark_strides_must_divide_the_canonical_grid

This test aims to verify that expand_benchmark rejects a nondividing role stride before creating runs.

Method: `SpatialBenchmarkTests.test_benchmark_strides_must_divide_the_canonical_grid`.

- **Given:** Source size eight and stride three assigned to each role in turn.
- **When:** Expand the benchmark without preparing arrays.
- **Expect:** ValueError identifies the offending role and grid size.
- **Why:** A campaign dry run should reject inconsistent sampling before expensive generation begins.

### SRC02f — test_benchmark_rejects_an_incomplete_role_mapping

This test aims to verify that expand_benchmark applies the explicit three-role stride contract.

Method: `SpatialBenchmarkTests.test_benchmark_rejects_an_incomplete_role_mapping`.

- **Given:** A benchmark provides only train stride two.
- **When:** Expand its configuration.
- **Expect:** ValueError reports missing data.spatial_stride roles.
- **Why:** A campaign must not silently choose evaluation resolutions omitted from an explicit mapping.

### SRC02g — test_role_strides_do_not_change_the_canonical_source

This test aims to verify that expand_benchmark keeps spatial sampling outside scientific generation.

Method: `SpatialBenchmarkTests.test_role_strides_do_not_change_the_canonical_source`.

- **Given:** Identical small requests with no stride declaration or explicit strides 2/1/1.
- **When:** Compare their expanded Datum generation settings.
- **Expect:** Source parameters, scientific population and fold request are identical.
- **Why:** Coarse training must slice one canonical experiment instead of generating another physical dataset.

### SRC02h — test_expanded_stride_mappings_do_not_share_mutable_state

This test aims to verify that expand_benchmark gives each fit its own stride mapping.

Method: `SpatialBenchmarkTests.test_expanded_stride_mappings_do_not_share_mutable_state`.

- **Given:** Two histories expanded from a request with strides 2/1/1.
- **When:** Change the first fit's training stride to four.
- **Expect:** The second fit's data settings remain unchanged.
- **Why:** A per-fit override must not alter another model's scientific sampling.

### SRC02i — test_dry_run_prints_resolved_training_grid_without_execution

This test aims to verify that the benchmark dry-run CLI exposes resolved multiresolution settings.

Method: `SpatialBenchmarkTests.test_dry_run_prints_resolved_training_grid_without_execution`.

- **Given:** The checked-in campaign and a selected anisotropic-diffusion case; execution fails if called.
- **When:** Invoke main with --dry-run and capture its JSON output.
- **Expect:** Sixteen fits contain canonical size 128, role strides 2/1/1 and fixed model size 64.
- **Why:** Users must be able to inspect the coarse-to-fine workflow without launching simulation or GPUs.

### SRC03a — test_campaign_dense_ridge_sources_retain_their_required_grid

This test aims to verify that expand_benchmark keeps the two narrow-ridge sources at size 256.

Method: `SpatialBenchmarkTests.test_campaign_dense_ridge_sources_retain_their_required_grid`.

- **Given:** The campaign's bent-ridge and anisotropic-ridge cases declare a denser canonical source.
- **When:** Expand those cases without generating fields.
- **Expect:** Every source has N=256 while its resolved model training size remains 64.
- **Why:** Meeting the samplers' minimum width resolution must not change the declared model comparison grid.

### SRC03b — test_other_campaign_sources_retain_the_common_grid

This test aims to verify that expand_benchmark leaves all other campaign sources at size 128.

Method: `SpatialBenchmarkTests.test_other_campaign_sources_retain_the_common_grid`.

- **Given:** Thirteen campaign cases do not request a denser source grid.
- **When:** Inspect their expanded Datum requests.
- **Expect:** Each source retains N=128.
- **Why:** A ridge-specific sampling exception must not silently increase every simulation's cost.

### SRC03c — test_case_grid_override_uses_its_own_stride_mapping

This test aims to verify that expand_benchmark resolves a case's grid and sampling together.

Method: `SpatialBenchmarkTests.test_case_grid_override_uses_its_own_stride_mapping`.

- **Given:** Common N=8, but one case requests N=16 with train/val/test strides 4/2/2.
- **When:** Expand the case with a fixed-grid SNO model.
- **Expect:** The saved source stays size 16, role strides stay 4/2/2, and the model size is [4,4].
- **Why:** Deriving model size from the common grid would construct a different training operator.

### SRC03d — test_case_grid_override_inherits_shared_strides_when_omitted

This test aims to verify that expand_benchmark inherits the common sampling mapping for a source-size override.

Method: `SpatialBenchmarkTests.test_case_grid_override_inherits_shared_strides_when_omitted`.

- **Given:** Common strides 2/1/1 and one case overriding N=8 with N=16 without its own mapping.
- **When:** Expand the case with a fixed-grid SNO model.
- **Expect:** The model uses size [8,8] and the run retains strides 2/1/1.
- **Why:** A source-size override must still derive the training grid from the resolved role sampling.

### SRC03e — test_case_strides_must_divide_the_overridden_source_grid

This test aims to verify that expand_benchmark checks divisibility against the actual case source.

Method: `SpatialBenchmarkTests.test_case_strides_must_divide_the_overridden_source_grid`.

- **Given:** A case overrides N=8 with N=10 and declares training stride four.
- **When:** Expand its configuration.
- **Expect:** ValueError reports that stride four does not divide source size ten.
- **Why:** Validating only the common grid would accept uneven sampling of the actual generated field.

### SRC03f — test_case_stride_override_requires_all_roles

This test aims to verify that expand_benchmark rejects a partial case-specific sampling mapping.

Method: `SpatialBenchmarkTests.test_case_stride_override_requires_all_roles`.

- **Given:** A case overrides only its train stride and omits val and test.
- **When:** Expand the configuration.
- **Expect:** ValueError identifies the missing data.spatial_stride roles.
- **Why:** An exception must declare its complete sampling contract instead of mixing implicit role resolutions.

### SRC03g — test_explicit_null_case_stride_is_rejected

This test aims to verify that expand_benchmark rejects null as an explicit case sampling mapping.

Method: `SpatialBenchmarkTests.test_explicit_null_case_stride_is_rejected`.

- **Given:** A case includes spatial_stride=null.
- **When:** Expand the JSON configuration.
- **Expect:** TypeError requires a data.spatial_stride object.
- **Why:** Omitting an optional mapping and supplying an invalid mapping must have distinct meanings.

### SRC03h — test_campaign_uses_a_new_resolution_named_output_root

This test aims to verify that expand_benchmark places the changed campaign in its own output tree.

Method: `SpatialBenchmarkTests.test_campaign_uses_a_new_resolution_named_output_root`.

- **Given:** The checked-in campaign changes population, source grids and role sampling.
- **When:** Resolve its run output paths.
- **Expect:** Every path belongs to all-problems-rollout-kfold-64-to-128.
- **Why:** Changed scientific settings must not collide with an existing campaign's data or checkpoints.

## test_spatial_sampling.py

### SS01a — test_pairs_take_point_samples_in_every_history_channel

This test aims to verify that trajectory_pairs samples the same spatial points in every input and target channel.

Method: `SpatialSamplingTests.test_pairs_take_point_samples_in_every_history_channel`.

- **Given:** Values 1000*time + 100*channel + 10*x + y on a 4-by-6 grid and history two.
- **When:** Read the first pair with spatial_stride two.
- **Expect:** Each frame contains points [[0,2,4],[20,22,24]] plus its time and channel offsets.
- **Why:** Averaging pixels, swapping axes or applying different views to targets would train a different operator.

### SS01b — test_rollout_samples_each_consecutive_target_frame

This test aims to verify that trajectory_rollout retains all forecast frames while sampling their spatial grid.

Method: `SpatialSamplingTests.test_rollout_samples_each_consecutive_target_frame`.

- **Given:** A six-frame trajectory, history two, horizon three and spatial_stride two.
- **When:** Read the first training rollout.
- **Expect:** Targets have shape (3,2,2,3) and contain frames two, three and four at the declared coarse points.
- **Why:** A spatial stride must never skip temporal observations or shorten the forecast.

### SS01c — test_view_description_retains_exact_source_point_coordinates

This test aims to verify that trajectory_pairs reports coordinates of the actual sampled points.

Method: `SpatialSamplingTests.test_view_description_retains_exact_source_point_coordinates`.

- **Given:** Source coordinates x=[0,1/4,1/2,3/4] and y=j/6 on a 4-by-6 grid.
- **When:** Request spatial_stride two.
- **Expect:** View shape (2,2,3), packed input shape (4,2,3), x=[0,1/2] and y=[0,1/3,2/3], while the dataset retains source shape (2,4,6).
- **Why:** Regenerating endpoint-inclusive coordinates would change the physical locations of training values.

### SS01d — test_spatial_sampling_preserves_temporal_lineage

This test aims to verify that trajectory_rollout keeps record identities and physical times unchanged by spatial sampling.

Method: `SpatialSamplingTests.test_spatial_sampling_preserves_temporal_lineage`.

- **Given:** The same six-frame record selected with spatial strides one and two.
- **When:** Compare its rollout sample_info dictionaries.
- **Expect:** Both report record a, group-a, input frames [0,1] and target frames [2,3,4] with identical physical times.
- **Why:** Coarse views must remain attached to their original scientific group and forecast interval.

### SS01e — test_stride_one_preserves_native_values

This test aims to verify that an explicit spatial_stride one preserves native pair and rollout tensors.

Method: `SpatialSamplingTests.test_stride_one_preserves_native_values`.

- **Given:** Identical records with spatial_stride omitted or explicitly one.
- **When:** Read the first sample from both public slicing functions.
- **Expect:** Input and target tensors are exactly equal in both cases.
- **Why:** Introducing coarse views must not alter the default native-grid training path.

### SS01f — test_stride_requires_an_integer

This test aims to verify that both trajectory slicers reject noninteger spatial strides.

Method: `SpatialSamplingTests.test_stride_requires_an_integer`.

- **Given:** spatial_stride values True, 2.0, '2' and None.
- **When:** Construct pairs and rollouts for each value.
- **Expect:** TypeError names spatial_stride.
- **Why:** Implicit coercion could silently change the sampling grid.

### SS01g — test_stride_must_be_positive

This test aims to verify that both trajectory slicers reject zero and negative spatial strides.

Method: `SpatialSamplingTests.test_stride_must_be_positive`.

- **Given:** spatial_stride zero or minus one.
- **When:** Construct pairs and rollouts.
- **Expect:** ValueError names spatial_stride.
- **Why:** Empty or reversed spatial selections do not describe the configured forward grid.

### SS01h — test_stride_must_divide_both_spatial_dimensions

This test aims to verify that trajectory sampling rejects a stride that does not divide both source dimensions.

Method: `SpatialSamplingTests.test_stride_must_divide_both_spatial_dimensions`.

- **Given:** A 4-by-6 source grid and strides three, four or eight.
- **When:** Construct pairs and rollouts.
- **Expect:** ValueError states that spatial_stride must divide both source grid dimensions.
- **Why:** Uneven endpoint coverage must not be presented as an exact integer grid reduction.

### SS01i — test_unselected_roles_are_not_read_when_sampling

This test aims to verify that spatial sampling reads only the explicitly selected scientific role.

Method: `SpatialSamplingTests.test_unselected_roles_are_not_read_when_sampling`.

- **Given:** Readable validation record b and train/test records that raise on any field access.
- **When:** Construct validation pairs with spatial_stride two.
- **Expect:** Four validation pairs are returned without accessing either unselected record's fields.
- **Why:** Spatial transformation must happen after identity-based role selection.

### SS01j — test_discarded_source_coordinates_still_must_agree

This test aims to verify that trajectory sampling compares source coordinates before discarding spatial points.

Method: `SpatialSamplingTests.test_discarded_source_coordinates_still_must_agree`.

- **Given:** Two training records differ only at source x coordinate one, which spatial_stride two would omit.
- **When:** Construct their coarse training pairs.
- **Expect:** ValueError reports different grid coordinates.
- **Why:** Equal retained points do not establish that trajectories share the same complete source geometry.

### SS01k — test_returned_samples_do_not_mutate_source_or_later_samples

This test aims to verify that coarse trajectory samples own writable tensors independently of their source.

Method: `SpatialSamplingTests.test_returned_samples_do_not_mutate_source_or_later_samples`.

- **Given:** A coarse training pair and an unchanged copy of its canonical source values.
- **When:** Overwrite the returned input and target tensors.
- **Expect:** The source remains identical and a fresh sample retains its original values.
- **Why:** A strided NumPy view must not expose shared scientific storage to a training transform.

### SS01l — test_description_helper_returns_owned_metadata

This test aims to verify that _spatial_description does not share mutable metadata with its source description.

Method: `SpatialSamplingTests.test_description_helper_returns_owned_metadata`.

- **Given:** A canonical description and its stride-two view.
- **When:** Change the view's first x coordinate and first channel name.
- **Expect:** The canonical coordinate remains zero and its first channel remains u.
- **Why:** Saving or annotating a view must not change the original scientific metadata.

### SS02a — test_runtime_train_and_validation_batches_use_declared_grids

This test aims to verify that TrajectoryData loads coarse training and native validation tensors in one fit.

Method: `SpatialRoleDataTests.test_runtime_train_and_validation_batches_use_declared_grids`.

- **Given:** Canonical 128-by-128 fields, train stride two, validation stride one, history two and horizons three/two.
- **When:** Read one batch from each loader after setup.
- **Expect:** Training shapes (1,4,64,64)/(1,3,2,64,64); validation shapes (1,4,128,128)/(1,2,2,128,128).
- **Why:** A shared description or transform must not force validation onto the training grid.

### SS02b — test_summary_distinguishes_source_and_each_role_grid

This test aims to verify that TrajectoryData records the canonical geometry and all declared role views.

Method: `SpatialRoleDataTests.test_summary_distinguishes_source_and_each_role_grid`.

- **Given:** Canonical 128-by-128 fields with train stride two and native validation/test views.
- **When:** Inspect setup's data summary.
- **Expect:** Source shape (2,128,128), train shape (2,64,64), validation/test shapes (2,128,128), exact strides and no rollout-only keys in field descriptions.
- **Why:** Evaluation and checkpoint reconstruction need explicit grids rather than treating the training view as the source.

### SS02c — test_sampling_metadata_uses_each_roles_actual_tensor_shapes

This test aims to verify that TrajectoryData names tensor shapes from the selected role's spatial view.

Method: `SpatialRoleDataTests.test_sampling_metadata_uses_each_roles_actual_tensor_shapes`.

- **Given:** Training stride two with horizon three and validation stride one with horizon two.
- **When:** Inspect sampling metadata after setup.
- **Expect:** Train target_shape is [3,2,64,64] and validation target_shape is [2,2,128,128].
- **Why:** Reusing training metadata would misdescribe native-grid validation batches.

### SS02d — test_pretraining_derives_heldout_metadata_without_field_access

This test aims to verify that train-only setup derives role grids without reading held-out scientific fields.

Method: `SpatialRoleDataTests.test_pretraining_derives_heldout_metadata_without_field_access`.

- **Given:** Readable canonical training data and validation/test records that raise on field access.
- **When:** Set up transport pretraining with train stride two.
- **Expect:** Four coarse train windows, no other dataset, and declared native 128-by-128 validation/test descriptions.
- **Why:** Recording evaluation settings must not make held-out data part of transport pretraining.

### SS02e — test_different_role_strides_do_not_hide_source_coordinate_mismatch

This test aims to verify that role-specific views still require the same original physical grid.

Method: `SpatialRoleDataTests.test_different_role_strides_do_not_hide_source_coordinate_mismatch`.

- **Given:** Train and validation fields differ at a source x coordinate omitted by the coarse train stride.
- **When:** Set up both role datasets with different spatial strides.
- **Expect:** ValueError reports different grid coordinates before fitting.
- **Why:** Allowing different view resolutions must not allow unrelated source domains or grids.

### SS02f — test_different_source_resolutions_are_not_treated_as_role_views

This test aims to verify that TrajectoryData rejects independently sized source grids in one preparation.

Method: `SpatialRoleDataTests.test_different_source_resolutions_are_not_treated_as_role_views`.

- **Given:** A canonical 128-by-128 training record and a 64-by-64 validation record.
- **When:** Set up declared train/validation views.
- **Expect:** ValueError reports different source grids.
- **Why:** Spatial stride defines views of a common source geometry, not independent simulations at arbitrary resolutions.

### SS02g — test_spatial_views_preserve_saved_role_memberships

This test aims to verify that spatial views preserve the original saved record and group membership.

Method: `SpatialRoleDataTests.test_spatial_views_preserve_saved_role_memberships`.

- **Given:** Train record a/group-a, validation b/group-b and test c/group-c with differing role strides.
- **When:** Inspect the data summary and selected sample identities.
- **Expect:** Memberships remain unchanged and only a and b contribute fitting/validation samples.
- **Why:** Changing grid resolution must never reshuffle trajectories or admit a related held-out view into training.

### SS02h — test_coarser_validation_grid_is_rejected_before_pretraining

This test aims to verify that TrajectoryData rejects a validation view smaller than the model's reference grid before training.

Method: `SpatialRoleDataTests.test_coarser_validation_grid_is_rejected_before_pretraining`.

- **Given:** A 64-by-64 reference model, validation stride four on a 128-by-128 source, and unreadable held-out fields.
- **When:** Set up only the training windows for transport pretraining.
- **Expect:** ValueError identifies the val view (32,32) as coarser than the reference, without accessing held-out fields.
- **Why:** An unsupported later validation grid must fail before any optimizer updates occur.

### SS02i — test_coarser_test_grid_is_rejected_before_pretraining

This test aims to verify that TrajectoryData rejects an unsupported test grid even though test data is never used for fitting.

Method: `SpatialRoleDataTests.test_coarser_test_grid_is_rejected_before_pretraining`.

- **Given:** A 64-by-64 reference model, test stride four on a 128-by-128 source, and unreadable held-out fields.
- **When:** Set up only the training windows for transport pretraining.
- **Expect:** ValueError identifies the test view (32,32) as coarser than the reference, without accessing held-out fields.
- **Why:** Completing training must not leave a configured evaluation grid that the saved model cannot accept.
