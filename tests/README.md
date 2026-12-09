# Correctness tests

The suite has 1,470 test methods across 56 files. Each describes one observable behavior with a
concrete Given / When / Expect / Why rationale. Parameter tables vary inputs
for the same rule. Spectral tolerances reflect float32 FFT roundoff; transport
tolerances account for interpolation arithmetic in the tested dtype. Native
model, state, gradient and RNG comparisons require exact equality in the same
environment.

| File | Methods | What it establishes |
| --- | ---: | --- |
| `test_resolution_transfer.py` | 27 | Signed-mode transfer, strict reference Nyquist cutoff, shared basis and parameter identity, checkpoint replay, fine-grid models and physical smoothing widths |
| `test_spatial_sampling.py` | 21 | Exact sampled pixels and coordinates, preserved identities and times, source-grid checks, train-only pretraining and separate role descriptions |
| `test_spatial_configuration.py` | 28 | Explicit role strides, divisibility, 1,024 total trajectories, 50 frames, reference model sizes, all problem samplers and ridge source-grid exceptions |
| `test_resolution_workflow.py` | 12 | Real four-family coarse-training/fine-validation fits, independent saved score replay, native test forecasts, sampled inspection references, geometry checks and architecture artifacts |
| `test_architecture_metadata.py` | 31 | Resolved modules and defaults, applied activations, U/IU sharing, Fourier support, shear schedules, normalization, transport settings, parameter counts and reporting without model/RNG mutation |
| `test_architecture_artifacts.py` | 11 | Real standalone, benchmark and pretraining reports, JSON/checkpoint equality, stage trainability and portable prediction replay |
| `test_linear_lifting.py` | 9 | Analytical affine outputs and gradients, pointwise Conv2d equivalence, shared family/predictor lifting, U/IU preservation and incompatible old-checkpoint rejection |
| `test_backbone.py` | 41 | Explicit construction, native computation, coordinate opt-out, standalone/nested state replay, ownership, supported inputs and layer-factory integration |
| `test_backbone_normalization.py` | 24 | No-normalization defaults, both-choice native computation/gradients, independent spatial statistics, explicit checkpoint choices, nested replay and native import guards |
| `test_fno.py` | 11 | Fourier-specific public builder, native predictions and gradients, RNG, checkpoints and representative shared guards |
| `test_fourier_backend.py` | 3 | Analytical Fourier modes, bandwidth truncation and an independent input derivative |
| `test_shearlet_bank.py` | 51 | Log-radius windows, cone seams, four analytical basis terms, empty bands, grid parity, defaults and ownership |
| `test_sno.py` | 73 | SNO analytical modes, channel mixing, gradients, state/configuration, layer protocol and native model integration |
| `test_transport.py` | 53 | Periodic interpolation, map order, velocity exponentiation, gradients, ownership and finite arithmetic |
| `test_transport_predictor.py` | 49 | Periodic features, Gaussian filtering, centered curls, native FNO prediction, initialization, gradients and checkpoint configuration |
| `test_lagrangian.py` | 46 | Full LSNO composition, analytical source lookups, one bicubic field warp, residual selection, diagnostics, gradients and checkpoint configuration |
| `test_lfno.py` | 27 | Native Fourier correction, paired LSNO transport, equal-seed predictor initialization, gradients, mode counts, ownership and checkpoint configuration |
| `test_unet.py` | 50 | Periodic local branch, independent U and shared IU equations, all four enhanced families, gradients, ownership and checkpoint configuration |
| `test_loss_curves.py` | 27 | Exact sparse CSV observations, train-only curves, loss labels, ambiguous/invalid input rejection and headless PNG rendering |
| `test_visualization.py` | 29 | Frequency-plane reconstruction, raw coverage, candidate IDs, rendering, ownership and explicit plotting inputs |
| `test_objective.py` | 12 | Per-example relative-L2 values and gradients, zero-target rejection, rescaling, precision boundaries, exact-match subgradients, layout and ownership |
| `test_training.py` | 48 | Supervised loss and gradient answers, explicit batch contracts, AdamW ownership, real Lightning fits, relative-L2 learning/reload, weighted metrics, checkpoint restoration and independent saved configuration |
| `test_transport_training.py` | 31 | Independent transport reductions and gradients, explicit channel selection, disabled terms, coefficient contracts, real predictor gradients, persisted component metrics and checkpoint replay |
| `test_rollout_objective.py` | 38 | Predicted-frame feedback, temporal loss sums, analytical recurrent gradients, future-target isolation, transport components, checkpoint recomputation and real-model gradient parity |
| `test_rollout_training.py` | 25 | Explicit Lightning dispatch, horizon guards, summed/per-step metrics, analytical optimizer updates, four model families, one-step validation and exact checkpoint resume |
| `test_rollout_validation.py` | 25 | Independent validation mode/horizon, analytical recursive means, predicted-only feedback, no gradient graph, transport terms, finite means despite overflowing sums, ranking reversal and saved-protocol guards |
| `test_rollout_validation_data.py` | 25 | Independent configuration, early frame-budget checks, exact 512/256/256 campaign roles and frames 10–39 at times 0.10–0.39, initial validation history, fixed origins, group separation, unselected test fields and role-specific metadata |
| `test_rollout_validation_run.py` | 15 | Real FNO/LFNO fits, independently recomputed saved rollout scores, train-only pretraining, held-out field isolation, checkpoint/early-stop/plateau consumers and two-rank validation aggregation |
| `test_rollout_configuration.py` | 17 | Strict rollout settings, portable replay, relative-L2 JSON/plots, four disjoint 512/256/256 campaign folds, once-per-role rotation, published fold selection and early horizon guards |
| `test_rollout_run.py` | 20 | Role-specific datasets and provenance, real standalone/shared fits, train-only one-step pretraining, validation-based checkpoint selection, saved metrics and two distributed launch paths |
| `test_transport_configuration.py` | 21 | Model-specific JSON defaults, explicit overrides, invalid settings, shared benchmark ownership, portable replay and real saved LSNO/LFNO objectives |
| `test_transport_model.py` | 13 | Shared transport-only computation, core bypass and state preservation, history input, gradients and explicit mapping/input contracts |
| `test_pretraining_configuration.py` | 15 | Model-specific pretraining budgets, explicit zero/overrides, residual requirements, portable settings and ten-frame examples |
| `test_pretraining_module.py` | 30 | Unit field coefficient, velocity reduction, predictor-only Adam, raw logging, checkpoint stage/recipe validation and actual training |
| `test_pretraining_run.py` | 20 | Real two-stage LSNO/LFNO fits, train-only windows, core preservation, fresh joint optimizer, distinct artifacts, one preparation, failure cleanup and both two-process launcher paths |
| `test_optimizer_settings.py` | 28 | Explicit optimizer/scheduler settings, Adam selection, selective decay with numerical updates and independent plateau observations |
| `test_decay_policy.py` | 20 | Adam/AdamW all/selective policies, independent coupled and decoupled updates, shared/frozen ownership, JSON and saved-run provenance, exact checkpoint continuation and changed-policy rejection |
| `test_step_scheduler.py` | 20 | Explicit step settings, epoch learning-rate sequence, no validation dependency, accumulation, exact resume and a fresh clock after transport pretraining |
| `test_training_distributed.py` | 8 | Two-process CPU Gloo fits, sampler sharding, parameter broadcast and synchronization, native complex updates, step counts and global validation totals and component means |
| `test_experiment.py` | 40 | Strict JSON configuration, file-relative paths and positive input-history settings |
| `test_trajectory_pairs.py` | 58 | Exact adjacent/window samples, default history ten, channel packing, role and group separation, per-sample ownership, lineage and scientific field contracts |
| `test_trajectory_rollout.py` | 46 | One initial-history sequence per record, explicit horizon, future-frame ordering, all-role leakage rejection before field access, held-out independence, copies and physical lineage |
| `test_experiment_storage.py` | 16 | Owned scientific copies, source independence, portable settings, relocation with checkpoint replay and incomplete-run preservation |
| `test_experiment_run.py` | 32 | Real configured fits, owned generation/import, failure preservation, all model families, checkpoints, CSV losses, saved plots and portable run metadata |
| `test_prediction_inspection.py` | 18 | Deterministic sample selection, time/channel unpacking, original coordinates, recursive forecasts, best-checkpoint restoration, RNG preservation and channel rendering |
| `test_prediction_inspection_run.py` | 10 | Real standalone and benchmark PNG/GIF exports, independent best-checkpoint forecasts, role horizons, test-field exclusion, completion failures and two-rank publication |
| `test_execution_settings.py` | 43 | Node/device selection, CUDA visibility, automatic and explicit environments, rank consistency, cyclic Slurm placement and failure before generation |
| `test_experiment_distributed.py` | 15 | Real local and torchrun CLI launches, simulated node ranks, rank-zero generation, execution metadata, exact validation means and launch mismatch refusal |
| `test_benchmark.py` | 46 | All 240 case/model/history/fold configurations with relative L2, explicit shared shearlet schedule, numerical recipes and models, shared preparation, fold rotation and mismatched-data refusal |
| `test_benchmark_run.py` | 20 | Sixteen real scalar/wave fits, shared folds, pair isolation, checkpoint relocation, saved losses/plots, worker isolation and local/external two-rank launches |
| `test_rollout.py` | 7 | Multichannel autoregressive feedback, inference mode, nonfinite forecasts, Euclidean and absolute errors, windowed SSIM and degenerate references |
| `test_rollout_plots.py` | 3 | Numerical fields and signed errors on shared scales, grid orientation, PNG snapshots and GIF frame timing |
| `test_evaluate.py` | 13 | Held-out checkpoint rollouts, identical predictions alone or alongside other histories, pre-inference interval guards, actual physical times, validation-based selection, shared references, comparison media, inference devices and case indices |
| `test_rollout_evaluation.py` | 15 | Fixed API/CLI origin and horizon defaults and overrides, independent test/validation horizons, exact final-frame boundary, incompatible score/origin rejection, deterministic family selection and saved forecast protocol |
| `test_modules.py` | 2 | Optional dependency boundaries and independence of reusable layers from complete models |
| `test_package.py` | 32 | Models, banks, transport, U/IU updates, coverage plots, Lightning optimization and benchmark expansion from installed wheels and rebuilt source archives, including optional dependency metadata and test documentation |

| Test family | Methods | Scope |
| --- | ---: | --- |
| RST01–RST03 | 27 | Analytical reference modes, high-mode suppression, immutable bank state, supported grids, all-family forward/backward and smoothing-reference checkpoints |
| SS01–SS02 | 21 | Point sampling, source geometry, record/group isolation, time/coordinate ownership, independent role shapes and early rejection of unsupported held-out grids |
| SRC01–SRC03 | 28 | Complete stride mappings, exact divisibility, canonical versus model grids, ridge overrides and all-case sampler compatibility |
| RW01–RW03 | 12 | Four-family real fits, independently replayed validation and test scores, native plot grids, canonical geometry, architecture reports and two-rank SNO transfer |
| PI01 | 18 | Smallest-record/earliest-window selection, single-sample reads, preserved time/channel order, metadata ownership, channel labels/scales, analytical feedback, test isolation and checkpoint loading |
| PI02 | 9 | Real wave and benchmark artifacts, role-specific horizons, numerical/reference comparisons, held-out guards, nonzero-rank no-op and refusal to complete after rendering failure |
| PI03 | 1 | One rank-zero prediction writer and readable artifacts after a real two-process CPU fit |
| ARM01 | 25 | Actual widths, applied activations, skips, spectral support, shear schedules, predictor/core separation, U/IU replacements, same-shaped semantic differences, JSON round trips and reporting side effects |
| ARM02 | 11 | Actual fit artifacts, checkpoint reports, frozen/restored core counts, relocation and identical predictions |
| ARM03 | 3 | Hand-counted complex, shared and frozen parameters with buffers excluded |
| ARM04 | 3 | Rank-zero publication, in-memory reports on other ranks and refusal to overwrite existing files |
| BL01 | 9 | One biased affine lift without GELU, native Conv1d/Conv2d equivalence, analytical derivative, all-model inheritance, retained projection/blocks and incompatible two-layer state |
| RV01–RV05 | 25 | Validation settings, recursive loss means, numerical range, feedback isolation, no gradients, epoch weighting, ranking reversal and checkpoint protocol |
| RVD | 25 | Validation configuration and saved-role sequence construction, explicit frame budgets, exact campaign forecast interval, fixed histories and independent train/validation selection |
| RVI01–RVI05 | 15 | Real configured validation and distributed mean verification, saved selection protocol and train-only pretraining |
| RE01–RE02 | 15 | Explicit API/CLI intervals, comparable validation criteria, exact endpoint and saved evaluation origins/horizons |
| B01 | 14 | Constructor boundaries, coordinate selector, lifting channels, default depth and mode-list ownership |
| B02 | 14 | Native parameter/output/gradient/RNG parity, standalone/nested state replay and input ownership |
| B03 | 13 | Forward contract and compatible layer factories |
| BN01 | 11 | Inherited no-normalization defaults, selector guards, both-choice native parameters/forward/gradients, spatial instance-normalization formula and absence of affine/running state |
| BN02 | 13 | Standalone/nested replay, changed or missing normalization rejection, native imports and explicit owned configuration |
| N01 | 11 | Public FNO construction, computation, state and guarded input contract |
| N02 | 12 | Public SNO model construction, native predictions and gradients, state, RNG and reference-grid contract |
| F01 | 3 | Independent analytical Fourier answers |
| P01 | 3 | Actual package builds and installations |
| P02 | 2 | Public FNO builder from direct and source-rebuilt installations |
| P03 | 2 | Log-radius bank landmarks and basis values from installed artifacts |
| P04 | 4 | SNO identity layer and complete native-model predictions from both installed artifacts |
| P05 | 2 | Known periodic translation through installed transport functions from both artifacts |
| P06 | 2 | Initial zero velocities from the predictor installed through both artifacts |
| P07 | 2 | Explicit LSNO residual channels from direct and source-rebuilt installations |
| P08 | 2 | Native Fourier correction and explicit LFNO residuals from both installed artifacts |
| P09 | 2 | Analytical U/IU constant-branch updates from both installed artifacts |
| P10 | 3 | Unit-coverage plots from both installed artifacts and optional Matplotlib dependency metadata |
| P11 | 3 | Real Lightning optimization from direct and source-rebuilt installations, plus optional Lightning and distributed PyTorch dependency metadata |
| P12 | 4 | Configured generation and training from installed artifacts, optional Datum dependency and shipped JSON example |
| P13 | 1 | Complete benchmark matrix expansion from direct and source-rebuilt installed packages |
| M01 | 2 | Optional dependency isolation and layer-to-model boundaries |
| Q01 | 11 | SNO size/shear validation, allocation budget and finite-coverage guards |
| Q02 | 17 | Log-radius landmarks, directional seams, normalization, empty bands and grid parity |
| Q03 | 14 | Four basis terms, independent radial/angular statistics, isotropy and degenerate bands |
| Q04 | 9 | SNO defaults, CPU precision, determinism, RNG and ownership |
| C01 | 29 | Layer channels, full-grid modes, unsupported backend options, inputs, precision and device checks |
| C02 | 16 | Single-mode responses, identity, channel mixing, real-FFT projection, equivariance and derivatives |
| C03 | 16 | Learned state, initialization, ownership, skip identity, checkpoint compatibility and dense backend settings |
| T01 | 11 | Endpoint-free grid coordinates, signed period-two shifts, seam interpolation, refinement, defaults and minimum grid sizes |
| T02 | 7 | Noncommuting map order, identity composition, zero/constant/shear velocities, the initial Euler step and consistent displacement units across resolutions |
| T03 | 23 | Tensor, shape, dtype, finite-value, device, mode, scaling-count and arithmetic-overflow contracts |
| T04 | 12 | Caller ownership, independent batch storage, gradients and deterministic RNG-free operations |
| V01 | 8 | Rectangular periodic coordinates and independent Gaussian smoothing answers |
| V02 | 6 | Analytical discrete curls, stream independence, divergence and derivative nullspaces |
| V03 | 10 | Smoothing settings, finite arithmetic, ownership and helper derivatives |
| V04 | 10 | Native FNO wiring, initial zero velocities, learning paths and predictor composition |
| V05 | 15 | Serialized state, configuration ownership and supported model inputs |
| L01 | 9 | Network wiring, fixed output coordinates, residual mapping, additive correction and differentiable diagnostics |
| L02 | 8 | Shared channel maps, one final bicubic sampling, noncommuting flow order, source-pixel answers, unwrapped displacement and batch independence |
| L03 | 11 | Initial and activated learning paths, correction-only initial gradient limit, complete checkpoint replay and configuration rejection |
| L04 | 18 | Residual indices, integration bounds, reference-grid inputs, precision, finite predictions, ownership, RNG and diagnostic selector |
| A01 | 9 | LFNO native core, independent mode counts, coordinates, LSNO transport parity, predictor initialization and residual behavior |
| A02 | 10 | Nonzero LFNO checkpoint replay, core/mode/grid/architecture compatibility and gradient paths |
| A03 | 8 | Fourier mode declaration, ownership, rejection of coarser input resolution and rejection of shearlet settings |
| U01 | 15 | Local branch geometry, periodic seams, odd pooling/cropping, architecture, float32 contract, gradients and standalone replay |
| U02 | 7 | U/IU analytical updates, one spectral evaluation, shared recurrence derivative and independent versus shared parameters |
| U03 | 10 | All-family integration, source ownership, evaluation mode, preserved transport and initialization, active gradients and checkpoint replay |
| U04 | 7 | Checkpoint rejection of changed updates, iteration counts, steps, branch dimensions, Fourier modes and SNO grids |
| U05 | 11 | Variant selection, explicit IU settings, numerical bounds, supported models, repeated conversion, model precision and reference-grid limits |
| LC01 | 21 | Raw loss curves, sparse rows, exact epoch/value coordinates, CSV validation, lazy imports and headless rendering |
| LC02 | 6 | Train-only CSV plots without fabricated validation observations, exact values and strict metric/selector checks |
| D01 | 8 | Independent odd/even frequency arrays, asymmetric Nyquist samples, raw coverage, masked holes, candidate-ID panels and singleton axes |
| D02 | 7 | Frequency coordinates, PNG rendering, tensor/gradient/RNG ownership, lazy imports and explicit display |
| D03 | 14 | Bank, grid, window, ID and selection contracts, including finite squared coverage |
| TR01 | 8 | Model, objective, optimizer-number, parameter-dtype and Trainer-precision contracts |
| OB01 | 12 | Independent relative-L2 ratios and derivatives, finite exact-match subgradients, explicit zero-target errors, extreme finite fields and float32 output limits |
| TR02 | 9 | Model, tensor and RNG ownership, delegated inference, analytical MSE/MAE gradients, relative-L2 selection, logging declarations and scalar hyperparameters |
| TR03 | 12 | Explicit two-field batches, BCHW shape, float32 precision, paired examples, device agreement, finite values and loss overflow |
| TR04 | 14 | Unique AdamW parameters, actual MSE/relative-L2 learning, weighted validation, model and optimizer replay, relative-L2 checkpoint selection, independent checkpoint configuration and load-override rejection |
| TR05 | 5 | Plateau resume at both checkpoint timings, nested settings ownership, scheduler override rejection and learning-rate logging |
| TT01 | 14 | Coefficient types/bounds, supported models, explicit channel mapping, velocity shape/precision/device/finiteness and output overflow |
| TT02 | 9 | Hand-calculated totals/raw logs, shared loss selection, ordered/repeated channels, velocity derivatives, zero-weight equivalence, independent switches and one forward |
| TT03 | 8 | Real LSNO/LFNO predictor gradients, correction exclusion, unchanged inference, coefficient checkpoint replay/refusal and persisted CSV components |
| RLO01 | 16 | Complete sequence shape, channel, precision, device and finite-value contracts before forward, prediction failures and temporal overflow |
| RLO02 | 12 | Recursive predictions, temporal sums, per-frame relative L2, multichannel history, target isolation, transport reductions, ownership and caller-controlled mode/backward |
| RLO03 | 10 | Analytical parameter/input gradients, horizon-one equivalence, actual model/checkpoint parity, dropout RNG, no-grad behavior and recomputation settings |
| RLT01 | 6 | Mode, horizon and checkpoint-setting contracts and owned saved recipe |
| RLT02 | 10 | Training dispatch, horizon agreement, checkpoint forwarding, sum/mean logs and preserved one-step validation |
| RLT03 | 3 | Analytical actual update, trajectory-weighted epoch metrics and four-family Lightning fits |
| RLT04 | 6 | Saved rollout settings, exact resumed state and rejection of changed or missing recipe settings |
| RLC01 | 10 | Explicit/default configuration, invalid mode/horizon/checkpoint settings, portable replay and relative-L2 configuration/plot values |
| RLC02 | 7 | Campaign rollout settings, four saved 512/256/256 folds, within-fold group separation, once-per-role test/validation rotation, published fold indices and pre-generation horizon bounds |
| RLR01 | 6 | Train sequence versus validation window semantics, test exclusion, held-out independence, group conflicts and cross-role field consistency |
| RLR02 | 8 | Real update counts, role-specific provenance, exact saved identities, sum/mean CSV components, independent validation selection, pretraining and replay artifacts |
| RLR03 | 2 | Stage-mode restoration after failure and impossible forecast rejection before generation |
| RLR04 | 1 | Shared-data benchmark worker performs rollout optimization |
| RLR05 | 3 | Two-process Lightning/torchrun update counts, equal model replicas and one rank-zero preparation |
| TC01 | 16 | LSNO/LFNO and U/IU coefficient defaults, FNO/SNO zeros, independent overrides, type/value/model/mapping errors, portable replay and benchmark ownership |
| TC02 | 5 | Four real configured fits proving coefficient checkpoint snapshots, CSV weighted totals, active/disabled auxiliaries and JSON metadata persistence |
| PTM01 | 13 | Transport equality, core bypass, gradients, unchanged core state, history conditioning, selected channels and input contracts |
| PC01 | 15 | Pretraining epoch defaults/overrides, unsupported model/settings guards, ownership and ten-frame runnable configurations |
| PTP01 | 9 | Supported model/mapping, positive learning rate, velocity coefficient, trainable predictor and precision contracts |
| PTP02 | 10 | Unit field weight, raw velocity reduction, differentiable terms, chosen field objective, one transport call and no correction |
| PTP03 | 4 | Predictor-only Adam, no scheduler/decay, ownership and delegated transport inference |
| PTP04 | 6 | Saved stage/recipe identity and rejection of mismatched checkpoints |
| PTP05 | 1 | Real train-only Lightning fit persists raw field, velocity and total losses |
| PR01 | 12 | Train-only windows and metadata, core preservation, predictor updates, fresh optimizer, stage artifacts and preparation reuse |
| PR02 | 3 | Disabled-stage behavior, completed-run preservation and shared benchmark preparation |
| PR03 | 3 | Real Lightning-owned and torchrun two-rank preparation, stage transition and synchronized model parameters |
| PR04 | 2 | Restoration of core trainability flags and role selection after a stage failure |
| OP01 | 18 | Adam/AdamW and plateau configuration defaults, invalid settings and nested configuration ownership |
| OP02 | 10 | Actual Adam/AdamW types, selective real/complex decay, model requirements and plateau scheduler observations |
| OP03 | 5 | Decay policy and coefficient guards, portable JSON and campaign propagation |
| OP04 | 15 | Coupled Adam moments, real/complex updates, all/selective membership, shared/frozen ownership, zero/absent-gradient behavior, exact continuation and saved recipe/update counts |
| ST01 | 12 | Required positive integer interval, finite decay factor, caller ownership, native StepLR selection and Python/JSON/benchmark settings |
| ST02 | 8 | Actual epoch rates, train-only operation, accumulation, exact resume at three checkpoint scenarios, changed-policy rejection and separate transport/joint clocks |
| TD01 | 8 | Two-rank sampler coverage, initial broadcast, synchronized updates, complex weights, optimizer counters, validation totals/component means and finite fitted parameters |
| EX01 | 40 | Configuration defaults, strict JSON/schema/argument settings, explicit numeric boundaries and path resolution |
| TP01 | 27 | Exact chronological windows, default history ten, role isolation, whole-record boundaries, sample ownership and physical lineage |
| TP02 | 31 | History/role arguments, saved record/group identity, disjoint memberships, field semantics, time intervals and float32 representability |
| TQ01 | 21 | One prefix per record, default history ten, forecast-time shape, role isolation, target/input separation, owned tensors and metadata, DataLoader collation |
| TQ02 | 25 | Explicit positive horizon, history/role guards, short records, all-role identity checks before field access, representative scientific contracts and unavailable indices |
| ES01 | 16 | Owned generated/imported preparations, byte preservation, source removal, relative settings and moved-folder model replay |
| EX03 | 32 | Owned generation/import/refusal, checkpoint learning, CSV selection scores, loss artifacts, portable provenance and configured model families |
| EX04 | 43 | Hardware-independent parsing, runtime GPU selection, node counts, launcher/environment policy and external rank checks |
| ED01 | 7 | Rank-zero generation, two-rank fitting, unique-pair validation scores and padding rejection |
| ED02 | 8 | Explicit Lightning environment, actual torchrun, simulated nodes, execution metadata, once-only generation and pre-generation launch mismatch refusal |
| BM01 | 36 | Zero-based case selection, batch size and patience, all 240 requested relative-L2 configurations, explicit shear schedule, actual sampling/model construction, channel/residual contracts and pre-generation guards |
| BM02 | 10 | Once-per-case generation, disjoint 30/10/10 roles, validation and test coverage over five folds, portable settings, verified reuse and refusal of changed/corrupt shared data |
| BM03 | 11 | All model/history scalar/wave fits, actual updates, shared scientific files and memberships, pair lineage, metrics/plots and relocation without prediction changes |
| BM04 | 9 | Shared output roots for case array tasks, explicit worker subprocesses, failure propagation, preparation-only operation, coordinator guards, dry-run and actual local/torchrun two-rank fits |
| RO01 | 3 | Autoregressive updates across histories and channels, inference context and nonfinite forecasts |
| RO02 | 4 | Independent L2, relative L2, MAE and local SSIM answers, including zero references and small grids |
| RP01 | 3 | Rectangular field orientation, fixed color scales, timed GIF frames and shape validation |
| EV01 | 12 | Checkpoint restoration, test-only scoring, invariant forecasts across discovered histories, pre-inference interval guards, cross-model references, paired media and API/CLI device and case selection |
| EV02 | 1 | Saved physical times with a nonzero time origin and a known recursive forecast |

## Run

Install PyTorch, the package's pinned backend and its optional visualization and
training dependencies, then run from the package directory:

```sh
python -m pip install /path/to/datum '.[visualization,training]'
python -B -m unittest discover -s tests -v
```

Use `-p test_backbone.py` to check the shared construction unit, or
`-p test_fno.py` to check the Fourier-specific builder. Use
`-p test_shearlet_bank.py` for SNO windows and basis terms, and
`-p test_sno.py` for the trainable layer and neuralop model. Use
`-p test_transport.py` for periodic sampling and map operations, and
`-p test_transport_predictor.py` for stream prediction and its numerical helpers.
Use `-p test_lagrangian.py` for the shared Lagrangian assembly and LSNO,
or `-p test_lfno.py` for the Fourier-core builder and paired ablation checks.
Use `-p test_unet.py` for the periodic local branch, U/IU equations and all four
enhanced model families. Use `-p test_visualization.py` for the frequency-space
debug plots, `-p test_training.py` for the Lightning adapter and checkpoint
contracts, and `-p test_training_distributed.py` for two-process CPU Gloo fits.
Use `-p test_optimizer_settings.py` for optimizer configuration, selective decay
and plateau scheduling.
Use `-p test_objective.py` for relative-L2 mathematics and numerical boundaries.
Use `-p test_transport_training.py` for optional penalties, gradients, separate
component logging and coefficient checkpoint replay.
Use `-p test_rollout_objective.py` for differentiable feedback, temporal sums,
analytical gradients and activation checkpointing.
Use `-p test_rollout_training.py` for Lightning dispatch and checkpoint resume,
`-p test_rollout_configuration.py` for the JSON/campaign settings, and
`-p test_rollout_run.py` for real saved-role fits and both distributed launch paths.
Use `-p test_transport_configuration.py` for configured transport defaults,
overrides, benchmark propagation and persisted real-run evidence.
Use `-p test_modules.py` for optional dependency and layer-to-model boundaries.
Use `-p 'test_experiment*.py'` for the configured runner, including its distributed
CLI; use `-p test_experiment.py` for configuration alone and
`-p test_trajectory_pairs.py` for role-isolated frame/window slicing.
Use `-p test_trajectory_rollout.py` for initial-history and multi-frame target
sequences, including checks that unrelated fold roles cannot supply observations.
Use `-p test_experiment_storage.py` for owned data copies and moved-experiment
replay, and `-p test_loss_curves.py` for plotted CSV observations and headless rendering.
Use `-p test_execution_settings.py` for device selection and launcher settings.
Use `-p 'test_benchmark*.py'` for the generated-case comparison matrix, including
small real fits and its two-process launch checks. `-p test_benchmark.py` selects
configuration and preparation only; its constructor test uses the requested
256-by-256 grid but performs no full-grid training or PDE evolution.
The distributed tests launch two local workers through Lightning or torchrun and
require loopback networking; they do not require a GPU. Release tests
also require setuptools and wheel. They build in temporary copies, install
with `--no-index --no-deps`, and run outside the checkout. Their subprocesses
use one CPU thread so tiny numerical checks do not incur large thread overhead.
No network access is needed after dependencies are installed.

Run the rollout, metric, rendering and evaluator checks from the package directory.

```sh
python -B -m unittest discover -s tests -p 'test_rollout*.py' -v
python -B -m unittest discover -s tests -p test_evaluate.py -v
```

## Resolution-transfer verification — 9 December 2026

The four new files contain **88 focused tests**. Their exact inputs, expected
answers and leakage rationale are recorded in `CASES.md`.

```sh
PYTHONPATH=src:../datum/src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -B -m pytest -q tests/test_resolution_transfer.py \
  tests/test_spatial_sampling.py tests/test_spatial_configuration.py \
  tests/test_resolution_workflow.py
```

Analytical Fourier modes check signed-frequency placement, reference Nyquist
exclusion and suppression of higher spectral modes. Separate tests check
parameter/buffer identity, reference checkpoint replay and physical smoothing
widths. Data tests verify exact point-sampled values and coordinates, unchanged
times and identities, membership checks before field access, train-only
pretraining, and source-coordinate mismatches even at discarded points.

Real small CPU fits cover FNO, SNO, LSNO and LFNO with 8×8 training views and
16×16 validation/test views from canonical 32×32 fields. Independent recursive
predictions reproduce selected validation losses and held-out errors. Inspection
tests capture the numerical grids passed to plotting. A separate real two-rank
CPU SNO run checks DDP reference-buffer handling and the globally aggregated
fine-grid validation score. Local sockets must be permitted for that test.

The campaign checks expand all 240 fits, verify 1,024 total groups and
512/256/256 per-fold roles, inspect 50-frame budgets, and run each of the fifteen
initial-condition samplers at its declared source grid. The two ridge sources
remain 256×256 with strides 4/2/2; other sources use 128×128 with strides 2/1/1.
These sampler checks do not evolve the complete campaign.

A separate CPU comparison of the seven-level 64→128 SNO multiplier against the
reference implementation measured maximum absolute differences of 1.19e-7 in
outputs, 5.46e-12 in input gradients and 6.98e-10 in coefficient gradients.
The reference comparison mapped retained bands explicitly; empty reference
bands contributed zero. All eight U/IU variants also produced finite 128×128
outputs from 64-reference constructors without replacing parameters.

These checks establish implementation behavior, not forecast accuracy or solver
convergence. Uniform data strides are point sampling without filtering; they do
not implement cell averaging or a low-pass observation operator. Eight-GPU
CUDA/NCCL execution, full 1,024-trajectory PDE campaigns and cross-resolution
prediction quality remain unverified.

Recorded runs used Python 3.12.16, PyTorch 2.10.0+cpu, neuraloperator 2.0.0 and
Lightning 2.6.1, with one OpenMP/MKL thread. The broad regression run completed
in 416.33 seconds with 1,465 passing methods and five failed assertions across
three existing tests (four were parameterized subtests). Those assertions
still expected combined role loading, validation metadata without a grid, or
the previous grid error message. After updating these expectations, all
**48 tests and 66 subtests** in the three affected files passed in 48.88 seconds.
The final evaluation/geometry batch passed **60 tests and 57 subtests**;
the final spatial-workflow batch, including its two-rank fit, passed
**33 tests and 39 subtests**. All 88 new focused cases passed across their
respective runs. No failing checks remain. An AST audit confirms 1,470 unique
documented test methods across 56 files and a matching case catalog.

```sh
PYTHONPATH=src:../datum/src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -B -m pytest -q tests
# Focused rerun after updating the old expectations:
PYTHONPATH=src:../datum/src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -B -m pytest -q tests/test_pretraining_run.py \
  tests/test_rollout_validation_run.py tests/test_transport_model.py
```

## Relative-L2 implementation verification — 9 December 2026

From the package directory, using Python 3.12.16, PyTorch 2.10.0+cpu,
Lightning 2.6.1 and neuraloperator 2.0.0 in `/tmp/spectralop-review-env`:

```sh
MPLCONFIGDIR=/tmp/spectralop-review-mpl OMP_NUM_THREADS=1 /tmp/spectralop-review-env/bin/python -B -m unittest discover -s tests -p test_objective.py -v
MPLCONFIGDIR=/tmp/spectralop-review-mpl OMP_NUM_THREADS=1 /tmp/spectralop-review-env/bin/python -B -m unittest discover -s tests -p test_training.py -v
```

All **12 objective tests passed** in 0.007 seconds; all **48 training tests
passed** in 0.971 seconds. The latter include the existing MSE/MAE, model-family,
checkpoint and scheduler regressions, plus relative-L2 adapter selection,
twenty-epoch scalar learning and checkpoint restoration. Timings exclude process
startup/imports. This is a focused CPU result, not a full-suite or GPU/DDP
verification. No numerical performance or generalization improvement is claimed.
JSON loss selection and automatic plot-label integration are still pending.

## Transport-penalty implementation verification — 9 December 2026

Using the same Python 3.12.16, PyTorch 2.10.0+cpu, Lightning 2.6.1 and
neuraloperator 2.0.0 environment, from the package directory:

```sh
MPLCONFIGDIR=/tmp/spectralop-review-mpl OMP_NUM_THREADS=1 /tmp/spectralop-review-env/bin/python -B -m unittest discover -s tests -p test_training.py -v
MPLCONFIGDIR=/tmp/spectralop-review-mpl OMP_NUM_THREADS=1 /tmp/spectralop-review-env/bin/python -B -m unittest discover -s tests -p test_transport_training.py -v
MPLCONFIGDIR=/tmp/spectralop-review-mpl OMP_NUM_THREADS=1 /tmp/spectralop-review-env/bin/python -B -m unittest discover -s tests -p test_training_distributed.py -v
```

All **48 adapter tests**, **31 transport tests**, and **8 distributed tests**
passed. The adapter tests took 1.149 seconds. The transport tests took 0.575
seconds, including one-epoch LSNO and
LFNO fits with actual CSV logging. The distributed tests took 9.394 seconds
and exercised six model families on two CPU/Gloo workers, enabling both
penalties for LSNO, LFNO and IU-LSNO. An initial sandbox attempt could not
open local synchronization sockets; the passing run used permitted loopback
access. These are focused CPU results, not a full-suite, CUDA, eight-GPU,
performance or generalization claim. JSON coefficients were pending at that
adapter review and are covered by the configuration verification below;
automatic component plots remain pending.

## Independent answers and evidence limits

### Configured transport verification — 9 December 2026

From the package directory, using Python 3.12.16, PyTorch 2.10.0+cpu,
Lightning 2.6.1 and neuraloperator 2.0.0:

```sh
PYTHONPATH=src:../datum/src MPLCONFIGDIR=/tmp/spectralop-review-mpl OMP_NUM_THREADS=1 /tmp/spectralop-review-env/bin/python -B -m unittest discover -s tests -p test_experiment.py -v
PYTHONPATH=src:../datum/src MPLCONFIGDIR=/tmp/spectralop-review-mpl OMP_NUM_THREADS=1 /tmp/spectralop-review-env/bin/python -B -m unittest discover -s tests -p test_experiment_run.py -v
PYTHONPATH=src:../datum/src MPLCONFIGDIR=/tmp/spectralop-review-mpl OMP_NUM_THREADS=1 /tmp/spectralop-review-env/bin/python -B -m unittest discover -s tests -p test_transport_configuration.py -v
```

All **40 configuration tests** passed in 0.064 seconds, **32 experiment tests**
in 4.004 seconds and **21 configured-transport tests** in 1.327 seconds. The
new tests expand the checked-in mixed-model benchmark and perform four tiny
CPU fits: LSNO and LFNO with default penalties, then both with explicit zeros.
Each saved configuration, runtime record and checkpoint must contain the resolved
weights. Actual CSV observations must satisfy task + 0.2*alignment +
0.001*velocity for default runs, within `2e-6` relative and `1e-7` absolute
tolerance for float32 reductions. Positive default diagnostics and exact zero
disabled diagnostics are checked separately. A portable custom-weight config
must reload without changing its coefficients. Reusing a shared training
dictionary across LSNO and FNO must not transfer LSNO defaults into FNO.

These are focused CPU results. No new DDP, GPU, speed or accuracy claim is made.
The previously recorded adapter DDP checks remain separate evidence. The full
suite was not rerun; its known obsolete benchmark validation-padding refusal
assertion remains pending. The automatic plot still labels the recorded total
with the base MSE/MAE name; label correction and component plotting are pending.

### Loss mathematics and integration evidence

Transport arithmetic uses two examples with task MSE 4, alignment MSE 5 and
velocities 1 through 8 in shape `(2,2,2,1,1)`. The stream mean squares are
16.5 and 34.5; their sum is 51. With alignment coefficient 0.5 and velocity
coefficient 0.2, the expected total is `4 + 0.5*5 + 0.2*51 = 16.7` and the
velocity derivative is `v/10`. Averaging over streams would fail these checks.
Explicit mappings `(1,0)` and `(0,0)` establish ordered selection and gradient
accumulation, without assuming the final input channels. The selected
MSE/MAE/relative-L2 formula is independently checked for alignment.

Disabled terms must remain unevaluated and log zero; this zero is not a
measured transport diagnostic. Enabled terms share one model forward. Actual
LSNO and LFNO gradients reach the predictor, while auxiliary losses alone
leave correction parameters without gradients. The velocity-gradient fixture
activates the initially zero predictor: a squared norm correctly has zero
gradient at zero velocity. CSV fits establish persisted raw components and
their weighted total. Two-process checks compare logged validation components
with independently reduced full-dataset predictions, including unequal local
batch sizes and without sampler padding. They do not establish exact means
over unique examples when samplers repeat examples.

Separate finite-value tests cover diagnostic values, raw velocity overflow and
weighted-total overflow. Float64 square/reduction arithmetic must preserve a
finite `1e38` mean even when one component's square exceeds float32 range.
Comparisons allow stated float32 rounding; these checks do not guarantee finite
gradients for all representable coefficients or arbitrarily small targets.
Checkpoint tests restore coefficients and computed loss terms, reject changed
coefficients, and refuse to infer coefficients absent from older checkpoints.

Relative-L2 tests use two examples whose target norms are 5 and 12 and whose
error norms are 5 and 24. The expected loss is `(1 + 2) / 2 = 1.5`, and prediction
derivatives are independently calculated from
`error / (batch_size * error_norm * target_norm)`. These tests distinguish
per-example normalization from a batch-global ratio, a squared relative norm,
and independent channel normalization. Float32 comparisons use stated tolerances
up to `2e-6` for representable input/output rounding.

Joint rescaling by `1e-30` or `1e30` retains the relative loss. Opposite fields
of magnitude `3e38` have relative loss 2 despite a subtraction that would overflow
float32. Float64 internal arithmetic must preserve both cases. Separate tests
require explicit zero-target errors, zero loss and a zero subgradient at exact
agreement with nonzero targets, and rejection when the final scalar cannot fit
float32. A tiny-target derivative of `1e30` remains representable; this is not a
guarantee for arbitrarily small denominators or upstream model gradients.

Experiment configuration tests parse actual JSON files. They distinguish
booleans from integer counts, reject repeated keys and nonfinite JSON values,
and check paths against the configuration directory. Pair-selection tests use
hand-built arrays whose values independently encode record, time, channel and
spatial indices. Expected values do not call the selection helper. Poisoning
validation values must leave training pairs unchanged; unreadable test fields must
not be accessed during fitting selection. Changing a sample's target must not
change that same sample's input. A frame may legitimately appear as a target
and later as an input within one role. Separate tests check storage isolation,
chronological multi-channel packing, exact next-frame indices, differing
trajectory lengths and agreement of scientific coordinates, channel order and
units. Record and group identity checks precede slicing, and no window crosses
record boundaries, including same-group fragments. Uniform time intervals use
relative tolerance 1e-10 with zero absolute tolerance to allow normal float64
roundoff without accepting a different physical prediction interval.

Integration tests generate small real diffusion preparations and train actual
models. A deliberately failing generation mock proves that reuse does not
regenerate. Byte snapshots prove imports preserve scientific artifacts without
copying previous training outputs. Editing or deleting the source after import
must leave the experiment's owned data unchanged and usable. A completed
experiment is moved after its source is removed; its relative configuration and
checkpoint must restore exactly the same CPU predictions. Existing destinations,
including dangling output symlinks, are refused. Copy and plot failures must not
publish a completed result marker.
Model parameters are compared with an independently seeded public builder.
Metrics, checkpoint paths, saved memberships and preparation digests are checked
against their source artifacts. All four model families and representative U/IU
enhancements complete fits; this verifies orchestration, not learned PDE accuracy.

Loss-curve tests use explicit CSV values and compare the actual plotted x/y
coordinates exactly. They cover separate train/validation rows, missing epochs,
zero-valued losses and a single epoch, without smoothing or recomputation.
Ambiguous duplicates, malformed columns and invalid numbers are rejected.
An actual PNG is rendered and decoded; plotting must not change the global
backend, register a pyplot figure or save a file implicitly. Configured fits
save a readable PNG and expose its relative path in result.json.

The experiment CLI also runs on two CPU ranks. An observation wrapper records
the rank of every real generation call, establishing exactly one call on rank
zero. A separately rebuilt checkpoint is evaluated on all unique validation
pairs and compared with the distributed selection score. An odd record count
is accepted when its pair count divides evenly across ranks. Pair counts
requiring sampler padding must fail. Further launches exercise an explicit
Lightning environment under inherited Slurm variables, real torchrun workers,
and two node ranks with one worker each on the same host. Each records exactly
one global-rank-zero preparation and the resolved environment and worker layout.
Each launcher also records exactly one plotting call on global rank zero.
The resulting root contains its own data and saved fold CSVs.
A torchrun/configuration world-size mismatch must fail before creating either
data or output. These checks establish CPU/Gloo behavior on one physical host.

Execution-setting tests construct actual Lightning Trainers without fitting to
check automatic Slurm/TorchElastic selection and the explicit Lightning override.
Mocked CUDA visibility establishes selection rules without claiming GPU execution.
Rank checks preserve Slurm's cyclic task ordering and reject invalid rank bounds.
Configuration parsing must not query hardware, runtime resolution must not
change the caller's configuration or environment, and impossible GPU requests
must fail before simulation. Real Slurm allocations, separate physical hosts
and GPU/NCCL correctness remain unverified. Dataset and group declarations cannot establish
independence of scientific relatives that were never assigned the same group.

The native comparison model is constructed separately with explicit architecture
settings, including `lifting_channel_ratio=0`, and the same initial RNG state.
The affine lifting tests also use hand-set channel matrices and analytical
derivatives independent of neuralop. Matching the complete native model establishes faithful
integration, but cannot detect a defect shared by both models. The Fourier tests
therefore use independently known constants, signed plane waves and Nyquist
modes. A full-band unit multiplier must preserve them. A cropped multiplier
must remove an explicitly outside mode. The identity layer's mean-square loss
must have derivative `2*x/x.numel()`.

The FNO builder tests use three input channels, two output channels, width six,
three blocks and unequal mode counts `(5, 7)` on an 8x9 grid. Comparing a seeded
model to an independently declared native FNO detects dropped arguments or
changed architecture. Input and parameter derivatives have separate tests.
Native layer selection and the default four-block depth are also separate cases.
Shared validation remains in the backbone tests; the FNO suite checks width one
and odd height to establish that the public builder retains those guards.

SNO bank checks use known axis, diagonal and oblique frequencies for the
log-radius cosine construction. Independent 2x2 and 3x3 calculations establish
the radial and angular basis statistics, including equal weighting of stored
half-plane points instead of full-spectrum multiplicity. Isotropic angular
terms and single-frequency zero-variance cases are checked separately.
Empty windows are removed before statistics, with retained candidate indices
checked explicitly. Odd and singleton widths exercise the explicit spatial-size
contract. The bank budget is checked before frequency-grid allocation.

SNO layer checks isolate each of the four matrix terms on a cosine wave.
Real coefficients scale the cosine; imaginary coefficients produce a negative
sine. These expected responses are evaluated directly in physical space.
Separate basis tests establish the numerical coefficients used by those layer
tests. With every constant matrix equal to identity and all other terms zero,
the layer must reproduce the input on every grid parity, including singleton
axes. Unequal input/output channels check matrix orientation independently.
Zero and Nyquist columns use analytically averaged paired coefficients; a
fully self-conjugate mode has no independent imaginary response.

Input and weight derivatives are compared separately to centered finite
differences with step 0.002, relative tolerance 0.005 and absolute tolerance
2e-5. These tolerances accommodate float32 cancellation. Single-mode forward
checks use tighter FFT-roundoff tolerances stated in their cases. Linearity
and periodic integer-translation equivariance test the multiplier's structure.
These properties describe the spectral layer; the surrounding nonlinear model
is not required to have them.

The SNO builder is compared to an independently declared native neuralop
architecture. Outputs, input gradients, parameter gradients and RNG state are
separate exact comparisons. The two models share the tested custom layer, so
their agreement establishes integration rather than independently proving
the spectral formula. Layer checkpoint tests reject different shear schedules
and odd/even widths even when their stored tensor shapes coincide.

Transport checks establish the coordinate convention independently of the
interpolation implementation. With width W, a positive x displacement
`2/W` must produce a one-pixel left shift, and a displacement of two must
produce one complete periodic wrap at every resolution. Queries at -1 and +1
must select the same first pixel. Both interpolation modes are checked against
directly indexed expected arrays, including seam crossings. Fractional samples
use explicit corner averages for bilinear interpolation and the half-pixel
weights `(-3,19,19,-3)/32` for bicubic interpolation, including periodic corner
stencils. PyTorch's bicubic coefficient is -0.75; no general polynomial
reproduction or fourth-order convergence is claimed. A fixed quarter-domain
shift of a sinusoid is checked on grids of width 10 and 30; the interpolation
error must decrease under refinement for each mode.

A nonconstant horizontal shear composed after a vertical translation must
evaluate the shear on the shifted row. This distinguishes the declared map
order from its reverse. Zero and constant velocities have known displacement
answers. A horizontal velocity depending only on y also has exact displacement
equal to that velocity, so it checks repeated map squaring without an
independently implemented integrator. Gradient checks use float64 finite
differences away from interpolation knots. The tests establish derivatives of
these discrete operations, not differentiability of every nonsmooth field or
exact preservation of a continuous flow's volume.
Exponentiating the same velocity `(0.5,-0.5)` on two rectangular grids must
shift a known sinusoid by the same quarter-domain amount on both. This checks
that velocity integration and sampling use one resolution-independent convention.

Predictor coordinate tests use explicit quarter-turn and sixth-turn values on
a rectangular grid. An impulse at the periodic corner has an independently
calculated separable Gaussian response, including both seams. A cosine mode's
attenuation equals the product of the two scalar kernel frequency responses.
Different constants in each batch and channel must remain independent. These
checks establish finite, sampled Gaussian convolution, not an exact continuous
Gaussian or a claim that its measured variance always equals the sigma setting.

For a stream `sin(2*pi*(ky*i/H+kx*j/W))`, the independent centered-difference
answer is `v_x=(H/2)*sin(2*pi*ky/H)*cos(phase)` and
`v_y=-(W/2)*sin(2*pi*kx/W)*cos(phase)`. This distinguishes the actual discrete
curl from a continuum derivative, the wrong curl sign, swapped axes or an
endpoint-inclusive grid spacing. Divergence is checked with those same periodic
derivative operators. Float64 finite-difference gradchecks separately establish
the smoothing and curl input derivatives.

Native FNO lifting is inspected to ensure it receives exactly the scientific
input channels plus four periodic features. A prescribed sine stream then
checks predictor smoothing, signed amplitude and curl against the independent
mode formula. At initialization the final projection is zero. A spatially
varying linear output probe must give a nonzero projection-weight gradient;
testing the squared norm of zero output would incorrectly report that this
stage cannot learn. Earlier weights and inputs initially receive zero gradient,
then acquire finite nonzero gradients when the output projection is activated.
The final projection bias is a constant stream offset removed by curl; it is
not required to acquire a nonzero gradient.

Predictor checkpoint replay uses nonzero learned predictions and ordinary
PyTorch state. Configuration checks reject changed smoothing even when tensor
shapes agree, while learned amplitude is restored independently of its initial
value. Shared-backbone checks verify that disabling automatic coordinates
matches native neuralop and that nested operators can be loaded through a
parent module without unprefixed construction-metadata collisions. Standalone
operators retain native metadata behavior.

LSNO assembly tests prescribe a row-dependent horizontal shear and a vertical
one-row translation. The expected source pixel is computed by direct periodic
indexing: output `(i,j)` reads row `i+1` and column `j+shear(i+1)`. Reversing
the map order changes this answer. A pair of half-pixel translations must
preserve an alternating-column field as an integer shift; repeatedly sampling
the field would instead smooth it. A quarter-pixel lookup on that same pattern
has cubic amplitude 0.6875, distinguishing the required final bicubic sampler
from bilinear sampling, which gives 0.5. Float32 interpolation tolerances are
stated separately in each numerical case.

Capturing the correction input verifies that all scientific channels are warped
and four periodic coordinates still describe the output grid. Explicit residual
indices `(2,0)` must preserve that order; duplicate indices intentionally repeat
a channel, while `None` removes the skip. A prescribed final correction bias
gives an independent additive answer. Diagnostics preserve gradients so callers
can define losses on maps or warped fields without recomputing transport.

Both final projections receive nonzero gradients through a spatially varying
prediction loss at initialization when a residual and nonzero scale are present.
Separate tests activate these projections and establish learning paths into the
native Fourier predictor, SNO correction and input. Without a residual, a zero
correction blocks predictor learning initially. Checkpoint replay uses activated
transport and correction, serialized bytes and `weights_only=True`; changed
residual order, integration depth, predictor smoothing or correction depth must
fail. These checks verify differentiable assembly and state restoration, not
convergence on a scientific learning task.

LFNO checks compare its activated correction with an independently declared
native FNO architecture using the same weights and explicit periodic-feature
inputs. The final projection is nonzero during this comparison, so agreement
cannot be explained by zero initialization. Correction mode counts and predictor
mode counts are checked independently. Native spectral layers retain their own
Fourier weights and bias; the transport and surrounding network architecture
remain shared with LSNO.

Paired LSNO and LFNO models with identical nonzero predictor parameters must
produce exactly equal velocities, displacements, source grids and warped fields
on CPU. This verifies that changing the correction core preserves the transport
computation. It does not imply that independently trained models will learn the
same maps, or that their widths match bandwidth or parameter counts. Separate
checks cover LFNO residual selection, gradient paths and nonzero checkpoint
replay. Saved correction mode declarations are checked before loading, including
last-axis counts six and seven that both allocate four real-FFT bins.

U-Net boundary tests put an impulse at a corner and compare the first spatial
convolution with explicitly indexed periodic neighbors. Odd-grid pooling is
checked against four-pixel averages computed with modular indices; decoder
inputs are checked against repeated coarse pixels, cropped to the original
skip shape. These answers distinguish periodic padding from dropping edges,
zero padding or changing the interpolation convention.

The update oracle sets K(v)=2v, W(v)=3v and U(r)=4r. The preactivation must
then reduce to v, giving GELU(v) for U and v+delta*GELU(v) for IU. Separate
checks establish one spectral evaluation per step, independent U weights,
one shared K/W/U for IU and iteration-independent parameter counts. An
independent scalar chain-rule recurrence checks the shared parameter gradient.
No normalization or channel MLP may intervene in these displayed updates.

Every family is exercised with both variants. Activated nonzero Lagrangian
predictors must produce exactly the same velocities, maps and warped fields
before and after enhancement. Learning checks activate final projections so
the initial zero correction cannot conceal a disconnected local branch.
Checkpoint replay uses nonzero predictions and rejects changed update variant,
iteration count, delta, U-Net width/depth, original Fourier mode declarations
or fixed SNO grids. Source copies and training modes are checked separately.
Installed-artifact tests use a constant U-Net output of two and independent
GELU(2)=1+erf(sqrt(2)) to check both updates without relying on checkout imports.

Training tests use a learned scalar to calculate MSE, MAE and their derivatives
independently. For inputs `[1,2,3,4]`, zero targets and multiplier two, MSE and
its scalar gradient both equal 30; MAE equals five and its gradient equals 2.5.
Separate guards reject malformed batches, unsupported precision, shape
broadcasting, nonfinite observations or predictions, and a reduced loss that
overflows even when the prediction is finite. Ownership checks preserve the
supplied model, input tensors and RNG state. Optimizer checks require exactly
the unique trainable parameters, including shared IU parameters, with the
declared AdamW settings.

Optimizer tests use zero gradients to isolate decoupled weight decay. A matrix
weight changes by the known factor `1 - lr * weight_decay`, while bias,
normalization, scalar and vector parameters remain unchanged. Complex weights
receive the same decay factor. Independent validation losses drive plateau
updates with explicit expected rates, including the configured minimum. These
tests check numerical effects rather than only inspecting optimizer dictionaries.

Real Lightning fits establish that automatic backward and optimizer stepping
reduce error on a known scalar mapping and on small FNO, SNO, LSNO and LFNO
fixtures. Validation examples with losses one, one and nine, loaded in batches
of two and one, must produce `11/3`, so a short last batch cannot receive excess
weight. A saved FNO must recover identical CPU predictions when loaded into an
explicitly rebuilt model. Four uninterrupted scalar-training epochs must match
two epochs followed by checkpoint resume exactly in weights, AdamW moments,
optimizer counters and Trainer progress. These deterministic checks do not
promise exact replay for stochastic loaders or accelerator kernels.

Plateau resume checks use constant validation loss to force known learning-rate
reductions. They compare uninterrupted training with a run resumed from an
automatic checkpoint, for both train-epoch-end and validation-end saving.
Learning rates, parameters, optimizer state and scheduler state must agree.
The pending observation is captured before either checkpoint timing and cleared
after the actual scheduler step.

Checkpoint configuration has its own version-one loss/optimizer snapshot, separate from
Lightning's `hyper_parameters`. Its ownership test changes both live settings
and the hyperparameter dictionary and requires the saved snapshot to remain
unchanged. Actual `load_from_checkpoint` calls must reject overrides to loss or
nested optimizer settings even after Lightning merges its keyword arguments.
Separate cases reject mismatched or missing settings, a missing configuration
dictionary and unsupported schema versions. Checkpoints contain no pickled
architecture object; callers supply the matching model explicitly.

Distributed checks fit FNO, SNO, LSNO, LFNO, U-FNO and IU-LSNO on two CPU Gloo
processes. Both ranks call `pl.seed_everything(47, workers=True)`, preserving a
common distributed-sampler seed. Only model initialization uses
`torch.manual_seed(47 + rank)`, making the initial DDP broadcast observable.
The recorded sampler shards must be disjoint and cover all eight examples;
parameter digests must agree after initial broadcast and after four updates.
Native complex Fourier parameters must change, all final parameters must remain
finite, and every initialized AdamW state must count four steps.

Each rank validates batches of sizes three and one. Its synchronized `val_loss`
must agree with the independently calculated error over all eight examples
within relative and absolute tolerances of `3e-6`. Logged epoch means describe
the samples actually visited by the loaders. A distributed sampler that pads
its shards can repeat examples, so this fixture does not establish exact
dataset means for padded validation. Training assumes equal local batch counts
and sizes at every synchronized step. These checks establish CPU Gloo behavior;
GPU collectives, mixed precision, custom unequal-rank batches and physical
multi-host launches remain unverified.

Module-organization tests use fresh interpreters to deliberately block Lightning
and Matplotlib imports while building a model, and separately verify that
importing reusable layers loads no complete model or training module. Tests and
installed-artifact checks use canonical namespaces. Pre-release compatibility
wrappers are not retained; the two tests dedicated to their aliases and old
serialized class names have been removed. Package tests install both a direct
wheel and a source-rebuilt wheel outside the checkout, then require three-epoch
FNO training to reduce error. Their metadata checks keep Lightning `>=2.6,<3`
and PyTorch `>=2.10` conditional on the training extra while preserving the base
PyTorch `>=2.6` requirement. Testing with the installed version does not establish
execution on every supported dependency version.

Visualization checks use explicitly indexed asymmetric half-grid arrays to
distinguish even and odd width completion. Negative horizontal frequencies
must reflect the vertical index too; zero and Nyquist columns remain unchanged.
An asymmetric real bank's Nyquist samples distinguish the raw-window display
from an inverse-FFT projection that would average those samples. Frequencies
sit at integer pixel centers, with the vertical axis increasing upward.

Coverage images must preserve a full-band window's exact unit power, intentional
holes and excess coverage. White masked pixels in the strongest-band map denote
uncovered frequencies; they must not inherit argmax's first-band label. Selected
panels and colorbar labels use original candidate IDs after pruning. These
figures inspect stored window powers, not learned spectral weights or spatial
wavelets. Tests inspect numerical image arrays and render with the Agg backend;
they do not establish compatibility with every notebook or GUI backend.

The odd-height guard protects against the pinned backend's inverse-shift defect.
An independent diagnostic on a constant 9x10 field with a unit multiplier
produced a cosine, with maximum error about 1.94. This is a diagnosed backend
limit, not a valid output expectation. The supported-grid analytical tests
must keep passing before that restriction can be relaxed. Odd widths are tested
separately. The minimum supported 2x1 spatial grid is also checked.

Checkpoint tests serialize actual state bytes and restore a fresh model.
Standalone backend metadata includes Python callables; those tests deserialize
only the bytes they just created, then pass a copy to native `load_state_dict`.
Predictor and both Lagrangian models use tensors and plain constructor configuration,
and their replay tests load with `weights_only=True`.

Model checks establish CPU float32 behavior; bank checks establish CPU
construction with stored float32 windows. Transport and stream-helper checks
establish CPU float32/float64 numerical operations; predictor checks establish
CPU float32 inference and gradient behavior. Complete LSNO/LFNO checks establish
CPU float32 transport/correction composition and state replay. They do not establish training
quality, learned PDE accuracy, GPU correctness, mixed- or double-precision
models, or reproducibility across backend versions. They do not establish
parameter-matched capacity, resolution-transfer accuracy, arbitrary custom-plugin
correctness or matched learned accuracy between LSNO and LFNO. U-Net checks
establish the declared 2D branch and update equations; they do not reproduce
the paper's 3D experiments or establish stable long-term rollout. SNO forward computation,
derivatives and native integration are tested; successful training on a PDE
dataset remains a separate empirical question.

## Recorded verification

### Generation and DataLoader worker API documentation — 2026-12-09

The README now distinguishes campaign `data.workers`, standalone
`data.generate.workers`, and per-rank `loader.num_workers`, including their
defaults and direct Datum calls. The controls already existed; this change
does not alter production code or the supplied worker counts.

```sh
PYTHONPATH=spectralop/src:datum/src MPLCONFIGDIR=/tmp/spectralop-review-mpl \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
/tmp/spectralop-review-env/bin/python -B -m pytest -q \
  spectralop/tests/test_experiment.py spectralop/tests/test_benchmark.py \
  -o cache_dir=/tmp/spectralop-worker-api-pytest --tb=short
```

Result: **86 tests and 814 subtests passed** in 6.26 seconds. Existing checks
cover configuration defaults, integer bounds and campaign expansion. These
checks do not measure worker throughput or exercise a positive-worker
DataLoader iteration; no eight-GPU performance claim follows from this run.

### Relative-L2 group K-fold campaign — 2026-12-09

All **146 focused tests and 1,112 subtests passed**:

- Benchmark expansion/preparation: 46 tests and 694 subtests in 12.08 seconds.
- Rollout configuration, saved-role validation, transport settings, pretraining
  settings and scheduler regressions: 98 tests and 416 subtests in 12.71 seconds.
- Source-archive example inclusion and installed benchmark expansion from direct
  and rebuilt wheels: 2 tests and 2 subtests in 11.82 seconds.

The campaign explicitly selects relative L2 and four seeded group K-fold
partitions. The new objective check inspects every expanded fit. Saved-fold
tests generate 64 tiny diffusion trajectories using the campaign's actual split
request, then independently check 32/16/16 counts in every fold, empty role
intersections, once-per-group test and validation membership across folds, and
the fold index in each published worker configuration. The validation sampler
test uses the resulting partition sizes to establish two unique trajectories
per rank with eight ranks. Generic holdout tests retain explicit holdout
fixtures so both supported policies remain covered.

An actual CLI `--dry-run` resolves 240 fits over 15 cases, folds 0–3, loss
`relative_l2` throughout, and the new `runs/all-problems-rollout-kfold/` root.
No full campaign or GPU training was run. Existing saved holdout data and fits
are unchanged; mismatched preparation/configuration settings remain errors.
The catalog audit covers 1,382 documented methods with unique IDs in 52 files.

Run the focused checks from the workspace root:

```sh
PYTHONPATH=spectralop/src:datum/src MPLCONFIGDIR=/tmp/spectralop-review-mpl \
OMP_NUM_THREADS=1 /tmp/spectralop-review-env/bin/python -B -m pytest -q \
  spectralop/tests/test_benchmark.py spectralop/tests/test_rollout_configuration.py \
  spectralop/tests/test_rollout_validation_data.py \
  spectralop/tests/test_transport_configuration.py \
  spectralop/tests/test_pretraining_configuration.py \
  spectralop/tests/test_step_scheduler.py \
  -o cache_dir=/tmp/spectralop-review-pytest-cache --tb=short

PYTHONPATH=spectralop/src:datum/src MPLCONFIGDIR=/tmp/spectralop-review-mpl \
OMP_NUM_THREADS=1 /tmp/spectralop-review-env/bin/python -B -m pytest -q \
  spectralop/tests/test_package.py \
  -k 'installed_benchmark_expands_the_complete_matrix or source_archive_contains_experiment_example' \
  -o cache_dir=/tmp/spectralop-review-pytest-cache --tb=short
```

### Post-fit train and validation prediction plots — 2026-12-09

All **131 focused tests and 98 subtests passed** across five runs:

- Eighteen new selection, rendering-input and checkpoint tests: 18 tests and
  10 subtests in 4.09 seconds.
- Real wave and benchmark inspections, role isolation and publication failures:
  9 tests and 18 subtests in 8.19 seconds.
- A real two-process CPU fit through torchrun: 1 test and 4 subtests in
  17.07 seconds, with exactly one prediction writer on global rank zero.
- Existing standalone fits, recursive forecasting and plot-renderer regressions:
  42 tests and 13 subtests in 24.75 seconds.
- Existing benchmark, pretraining, rollout-validation and held-out evaluation
  regressions: 61 tests and 53 subtests in 56.27 seconds.

The new tests establish concrete inspection answers. A last-frame-plus-one model
must forecast `[4, 5, 6]` from a history ending in 3 even when future targets are
`[100, 200, 300]`. Reordering catalogs must still select the earliest window of
the smallest record ID. A real two-channel wave fit has three training forecasts
and two validation forecasts, so each GIF must contain the corresponding number
of frames. Renderer inputs must exactly match a separately restored best model
and the selected saved observations after their float32 cast. Deliberately
changing the live model and last checkpoint to outputs 123 and 456 makes using
either wrong weight source detectable. Held-out record sentinels reject field
access; inspection completes using only the already selected role datasets.

Failure and ownership checks ensure that rendering errors propagate without a
completed result, nonzero ranks do no publication, checkpoint loading preserves
the CPU RNG, and saved frame/time metadata remains unchanged. The two-rank test
executes rendering after Lightning's fit teardown and opens the resulting files.
The initial sandbox attempt blocked PyTorch's local sockets; the same test passed
with socket access. A real saved PNG was also visually inspected for field/error
alignment, readable time labels and consistent scales.

Run the new tests from the workspace root:

```sh
PYTHONPATH=spectralop/src:datum/src MPLCONFIGDIR=/tmp/spectralop-review-mpl \
OMP_NUM_THREADS=1 /tmp/spectralop-review-env/bin/python -B -m pytest -q \
  spectralop/tests/test_prediction_inspection.py \
  spectralop/tests/test_prediction_inspection_run.py \
  -o cache_dir=/tmp/spectralop-review-pytest-cache --tb=short
```

The two-rank test requires local communication sockets. These checks establish
CPU execution and artifact correctness; eight-GPU execution and scientific
prediction quality were not tested. The full suite was not rerun. The catalog
audit validates 1,377 documented methods across 52 files with unique test IDs.

### Single linear input lifting — 2026-12-09

All **413 focused tests and 772 subtests passed** across four runs:

- Nine new affine-lifting tests and the existing backbone/FNO/SNO/LFNO suites:
  161 tests and 298 subtests.
- Predictor, Lagrangian, U/IU and normalization regressions: 169 tests and
  395 subtests.
- Architecture reports, artifact replay and real standalone/shared/pretraining
  fits: 77 tests and 79 subtests.
- Six native-parity checks from installed wheels and rebuilt source archives.

The tests independently verify the lifting operation with a hand-set matrix,
including negative outputs and an analytical input derivative. An independent
1x1 Conv2d agrees within float32 roundoff. Family and enhancement checks verify
that one biased map reaches every core and the predictor, while projection and
hidden-block structure remain unchanged. Native parity now explicitly selects
`lifting_channel_ratio=0`; it does not compare against the backend's default
two-layer lift. The old tensor layout is rejected on loading.

Saved architecture reports have direct input-to-hidden channel widths and no
applied lifting activation; multi-layer projection still reports GELU. Real
fits verify report/checkpoint agreement, stage trainability and relocated
prediction replay with the new architecture. All new tests document concrete
Given / When / Expect / Why cases; the catalog audit covers 1,349 methods.

Run the model and training checks from the workspace root:

```sh
PYTHONPATH=spectralop/src:datum/src MPLCONFIGDIR=/tmp/spectralop-review-mpl \
OMP_NUM_THREADS=1 /tmp/spectralop-review-env/bin/python -B -m pytest -q \
  spectralop/tests/test_linear_lifting.py spectralop/tests/test_backbone.py \
  spectralop/tests/test_fno.py spectralop/tests/test_sno.py spectralop/tests/test_lfno.py \
  spectralop/tests/test_transport_predictor.py spectralop/tests/test_lagrangian.py \
  spectralop/tests/test_unet.py spectralop/tests/test_backbone_normalization.py \
  spectralop/tests/test_architecture_metadata.py spectralop/tests/test_architecture_artifacts.py \
  spectralop/tests/test_experiment_run.py::ExperimentRunTests \
  spectralop/tests/test_benchmark_run.py::SharedBenchmarkFits \
  spectralop/tests/test_pretraining_run.py::SharedPretrainingRunTests
```

The six packaging checks are `test_wheel_preserves_native_fno_output`,
`test_source_archive_rebuild_preserves_native_fno_output`,
`test_wheel_preserves_build_fno_output`,
`test_source_archive_rebuild_preserves_build_fno_output`,
`test_wheel_preserves_sno_model_output` and
`test_source_archive_rebuild_preserves_sno_model_output` in
`test_package.py::PackageTests`.

Environment: Python 3.12.16, PyTorch 2.10.0+cpu, Lightning 2.6.1 and
neuraloperator 2.0.0. GPU and distributed execution, the full suite and the
full-size campaign were not rerun for this change. Passing these checks does
not establish accuracy, convergence or training-speed improvements. The user
authorized the backbone and architecture-reporting changes together; other
model-file changes only correct their lifting documentation.

### Resolved architecture artifacts — 2026-12-09

All **78 focused tests and 89 subtests passed** across metadata, real-fit
regressions and distributed checks. Forty new tests document the architecture
report; 35 existing standalone/benchmark/pretraining tests and three existing
two-process tests protect the callback paths.

The new checks compare actual models with explicit expected widths, rFFT bin
counts, shear schedules, coordinate channels, normalization and U/IU sharing.
Reports distinguish changed IU steps and residual selections even when parameter
shapes agree. Hand-counted examples establish the real-scalar count convention.
Poisoned forward methods and separate state/RNG/mode snapshots show that reporting
does not execute or modify the model. Real FNO and LSNO fits establish matching
JSON/checkpoint reports, stage-specific trainability and exact prediction replay
after relocation. The same callbacks remain active in shared-data benchmarks.

Run the new tests and affected existing fit cases from the workspace root:

```sh
PYTHONPATH=spectralop/src:datum/src MPLCONFIGDIR=/tmp/spectralop-review-mpl \
OMP_NUM_THREADS=1 /tmp/spectralop-review-env/bin/python -B -m pytest -q \
  spectralop/tests/test_architecture_metadata.py \
  spectralop/tests/test_architecture_artifacts.py \
  spectralop/tests/test_experiment_run.py::ExperimentRunTests \
  spectralop/tests/test_benchmark_run.py::SharedBenchmarkFits \
  spectralop/tests/test_pretraining_run.py::SharedPretrainingRunTests \
  spectralop/tests/test_pretraining_run.py::DistributedPretrainingRunTests
```

The distributed cases exercise local Lightning and external torchrun launches
with two CPU Gloo workers, including transport pretraining followed by joint
training. They required permission to create local sockets outside the execution
sandbox. The environment was Python 3.12.16, PyTorch 2.10.0+cpu, Lightning 2.6.1
and neuraloperator 2.0.0. The documentation audit checked all 1,338 methods for
unique IDs and complete Given / When / Expect / Why descriptions.

The full suite, GPU execution and the full-size campaign were not run for this
change. Reports are inspection artifacts; these tests do not establish new
checkpoint compatibility enforcement, source-code identity or accuracy of model
comparisons. Existing model loading checks are unchanged.

### Fixed forecast origin and 30-step campaign — 2026-12-09

All **111 focused tests and 228 subtests passed** on CPU in two runs:
28 evaluator tests with 18 subtests (12.12 seconds), and 83 campaign
configuration/data tests with 210 subtests (12.26 seconds). Seven new test
methods document the fixed-interval behavior; existing API and campaign
expectations were updated directly.

The checks establish that:

- A saved FNO produces identical predicted arrays and every held-out metrics row
  when evaluated alone or alongside completed fits with different histories.
- API and CLI default to first forecast frame 10 and horizon 30, and honor
  explicit alternatives. Invalid integer settings fail before evaluation.
- Insufficient history or future frames in either test or comparison records
  fail before model loading. The exclusive endpoint may equal the frame count.
- Physical timestamps come from saved coordinates, including a nonzero time
  origin; they are not reconstructed from frame indices.
- The campaign retains N=256, T=100, dt=0.01 and 64 trajectories split 32/16/16.
  Its actual training and validation sequences observe frames 0–9 and target
  frames 10–39, at physical times 0.10–0.39.

Run the same focused files from the workspace root:

```sh
PYTHONPATH=spectralop/src:datum/src MPLCONFIGDIR=/tmp/spectralop-review-mpl \
OMP_NUM_THREADS=1 /tmp/spectralop-review-env/bin/python -B -m pytest -q \
  spectralop/tests/test_evaluate.py spectralop/tests/test_rollout_evaluation.py \
  spectralop/tests/test_rollout_configuration.py \
  spectralop/tests/test_rollout_validation_data.py spectralop/tests/test_benchmark.py
```

The environment was Python 3.12.16, PyTorch 2.10.0+cpu, Lightning 2.6.1 and
neuraloperator 2.0.0. The documentation audit checked all 1,298 test methods for
unique IDs and complete Given / When / Expect / Why descriptions and refreshed
the case catalog. The full suite, 256² campaign and GPU execution were not run
for this change. Distributed training behavior is unchanged by this evaluator
and campaign-horizon update; earlier distributed evidence remains below.

### Rollout validation and test selection — 2026-12-09

Added **78 documented test methods** across the four validation/evaluation
files. Each records its concrete Given / When / Expect / Why rationale in
`CASES.md`. The selected regression checks passed: **574 local methods with
779 subtests**, plus **33 distributed methods with 88 subtests**. The full
1,291-method suite was not rerun for this change.

The checks establish independently computed MSE/MAE/relative-L2 forecast means,
raw transport components and weighted totals, predicted-only feedback, absence
of a validation gradient graph, fixed validation origins and horizons, and
saved selection settings. A hand-computed recurrence reverses the ranking of
two models between one-step and recursive validation. Large finite means stay
representable even when their temporary temporal sums exceed float32 range.
Real FNO/LFNO fits restore best checkpoints whose validation scores agree with
independent recursive computations. Pretraining sees only training windows;
test fields are inaccessible at the fitting dataset boundary.

Two-rank CPU runs verify the unique-trajectory validation mean when membership
counts divide evenly, together with existing local and external launcher,
pretraining, synchronization and checkpoint checks. The initial sandbox blocked
local sockets; these tests were rerun with permission outside it. One old test
still expected rejection of sampler padding. Its assertion and rationale now
verify the permitted mean over padded visits, including the repeated example;
that corrected case passed separately. No padding restriction was introduced.

From the package directory, run the added cases with:

```sh
PYTHONPATH=src:../datum/src MPLCONFIGDIR=/tmp/spectralop-tests-mpl OMP_NUM_THREADS=1 \
  python -m pytest -q tests/test_rollout_validation*.py tests/test_rollout_evaluation.py
```

The distributed fixture requires local sockets. The tested runtime was Python
3.12.16, PyTorch 2.10.0+cpu, Lightning 2.6.1 and neuraloperator 2.0.0. GPU/NCCL,
eight-GPU execution, the full 256² campaign and physical multi-node execution
remain unverified. All changed production files parse with Python 3.10 syntax;
execution under Python 3.10 was not tested.

### Shared-backbone normalization — 2026-12-09

`build_operator` now accepts `norm=None` (default) and `norm="instance_norm"`.
Existing model builders, Lagrangian correction cores and transport predictors
inherit no hidden normalization. The new selector is currently exposed only
through the shared builder; per-model and JSON selectors are later review units.
An extra-state declaration records the base choice because native instance
normalization has no learned affine parameters or running-statistic buffers.
Matching standalone and nested states restore predictions; a declared different
choice is rejected even with nonstrict loading. Strict loading also rejects a
missing declaration. Native FNO imports require explicit matching metadata.

All **618 selected tests and 1,169 subtests passed**, including **24 new tests**.
The 297 existing model tests cover backbone, FNO, SNO, transport predictor,
LSNO, LFNO and U/IU models. Another 297 checks cover training, rollout objective,
rollout training, transport training, pretraining module, transport model,
experiment configuration/run, evaluation and built packages. Direct wheels and
wheels rebuilt from source archives pass their installed-model checks. The new
normalization cases independently compare parameters, outputs and input/parameter
gradients with native neuralop under each setting. An explicit spatial
mean/variance calculation checks instance normalization separately.

The catalog validates all 1,213 method IDs and Given/When/Expect/Why descriptions.
These are CPU checks, including float32 gradients and checkpoint replay; they do
not establish which normalization choice improves prediction accuracy. No full
campaign, GPU training or distributed launch was run for this change. U/IU
replacement blocks still have no normalization, and their backbone declaration
records base-construction provenance rather than an active replacement norm.

### Explicit optimizer decay policies — 2026-12-09

Both Adam and AdamW now accept `weight_decay` and `decay_policy` (`all` or
`selective`). Adam defaults to all trainable parameters and adds decay to the
gradient before updating its moments. AdamW retains selective grouping and
decoupled decay. Policy selection is saved even when the coefficient is zero.
The all-problems campaign explicitly keeps selective AdamW, 500 joint epochs,
StepLR interval 100 and early-stopping patience 150.

All **337 selected tests and 771 subtests passed** across the optimizer,
decay-policy, epoch-scheduler, training, experiment-configuration, benchmark,
experiment-run, rollout-configuration, rollout-training,
transport-configuration, pretraining-configuration and pretraining-module files.
This includes **20 new tests** in `test_decay_policy.py`. Analytical float64 and
complex128 answers distinguish Adam's coupled update and nonzero moments from
AdamW's separate shrinkage. Parameter identity checks cover both policies,
shared weights and frozen weights. Four deterministic CPU continuations
reproduce weights, optimizer state, scheduler state and update counts exactly.
Changing the policy is rejected on checkpoint load.

A real tiny generated FNO experiment verifies the executed Adam/all recipe in
JSON and checkpoint artifacts, with separate tests for clipping, stopping and
actual optimizer updates. Other selected tests cover rollout wiring and the
unchanged transport-pretraining stage. The test catalog validates all 1,189
documented methods and unique IDs. These checks establish CPU correctness;
they do not measure accuracy, convergence or GPU performance. No full campaign
or distributed launch was run for this change.

### Campaign epoch budget — 2026-12-09

The all-problems configuration now requests up to 500 joint epochs, early-stopping
patience 150 and StepLR with interval 100 and factor 0.5. This preserves five
learning-rate blocks over the full budget. The unchanged 10% pretraining rule
resolves to 50 additional epochs for LSNO/LFNO and zero for FNO/SNO. Pretraining
keeps its constant rate and does not advance the joint scheduler. Patience 150
allows the first learning-rate reduction before early stopping can end a stalled run.

All **80 tests and 240 subtests passed** across `test_step_scheduler.py`,
`test_benchmark.py` and `test_pretraining_configuration.py`. ST01l checks the
configured epoch/decay proportions, BM01ai checks patience in every expanded
fit, and PC01o checks each model family's resolved pretraining budget. Existing
scheduler tests verify actual epoch rates, accumulation independence, checkpoint
resume and the separate pretraining clock. No full 500-epoch campaign or GPU
performance measurement was run. The suite contained 1,169 test methods at that
verification.

### Configured Lightning rollout — 2026-12-09

The adapter, JSON loader, data module and both standalone/shared runners now
connect the differentiable objective to automatic optimization. `training.mode`
defaults to one_step; rollout requires an explicit positive horizon and defaults
to per-step activation checkpointing. Joint training uses one sequence per
training record. Validation stays one-step and determines checkpoint selection;
transport pretraining still uses every training window and no held-out windows.
Metadata records each role's sample unit, frame lineage, shape and axes.

All **58 new tests passed**: 25 adapter checks, 13 configuration checks and
20 slicing/run checks. Analytical updates verify that Lightning differentiates
the summed objective. Real FNO/SNO/LSNO/LFNO fits and exact CPU checkpoint resume
pass. Independent calculations reproduce the validation loss from saved models
on one-step validation windows. Separate tests establish per-step metric scaling,
train-only pretraining, restoration after failure, saved settings, differently
labeled plot reductions and rejection of impossible horizons before simulation.
Actual small Datum generation verifies disjoint 32/12/12 memberships.

Three new distributed tests completed real LFNO pretraining and checkpointed
joint rollout through both Lightning-owned workers and torchrun on two CPU
ranks. They verify one global joint update, identical final parameter digests
and exactly one preparation on rank zero. These checks required local sockets:
initial sandbox network refusals were rerun successfully with socket access.
Two existing benchmark distributed regressions also passed after the same
environment restriction was lifted. No sampler policy or launcher was changed.

In total, **421 distinct tests passed**: 58 new checks and 363 existing
regressions. The existing checks cover objectives and training, configured
experiments, pretraining, schedulers, loss plots, benchmark expansion/fitting,
evaluation and benchmark expansion from both direct and source-rebuilt wheels.
The adapter group passed 142 tests in 7.36 seconds; configuration passed 13 in
4.10 seconds; non-distributed wiring passed 17 as part of the 29-test initial
configuration/run batch. New distributed checks took 28.83 seconds, and the two
existing benchmark launch checks took 37.54 seconds. Evaluation and installed
benchmark checks passed nine tests in 21.91 seconds. These are tiny correctness
fixtures, not training throughput measurements.

The example contains 56 trajectories, one holdout, history ten, horizon 90 and
batch size four per GPU. At eight ranks this means one joint update per epoch,
90 optional transport-pretraining updates and 1,080 unique validation windows
with no padding. Test counts do not establish throughput, memory requirements,
learning quality or GPU/NCCL correctness at the requested 256-by-256 resolution.
The complete 1,169-method suite was not run. Each executable case has a unique
ID and concrete Given/When/Expect/Why documentation in the catalog.

Focused commands from the package directory:

```sh
PYTHONPATH=src:../datum/src python -B -m pytest -q tests/test_rollout_training.py tests/test_rollout_configuration.py tests/test_rollout_run.py
PYTHONPATH=src:../datum/src python -B -m pytest -q tests/test_experiment.py tests/test_transport_configuration.py tests/test_loss_curves.py tests/test_benchmark.py tests/test_experiment_run.py tests/test_pretraining_run.py tests/test_benchmark_run.py tests/test_step_scheduler.py tests/test_pretraining_configuration.py
```

Runtime: Python 3.12.16, PyTorch 2.10.0+cpu, Lightning 2.6.1 and
neuraloperator 2.0.0. The distributed commands require loopback socket access.
Automatic resume of an already-started experiment remains unsupported;
the adapter's checkpoint restoration is tested separately.

### Differentiable rollout objective — 2026-12-09

`OperatorModule.rollout_objective` predicts consecutive frames and feeds each
prediction into the next fixed-length history without detaching it. It sums
the existing task, alignment, velocity and total terms over forecast time.
Per-step nonreentrant activation checkpointing is enabled by default. This
explicit objective does not change automatic training, pretraining or validation.

All **38 new tests and 56 subtests passed in 4.96 seconds** on CPU. For the
scalar model `prediction = a * input`, with `a=2`, initial value 1 and three
zero targets, predictions are `[2,4,8]`, summed MSE is 84, the parameter
gradient is 228 and the input gradient is 168. These independent derivatives
prove that later losses propagate through earlier predictions. Separate tests
establish exact horizon-one equivalence, complete-frame channel updates,
unchanged predictions when future targets change, and each transport sum.

Checkpointed and ordinary execution produce identical forecasts and objective
values for FNO, SNO, LSNO, LFNO, U-FNO and IU-LSNO. Parameter gradients agree
within `rtol=1e-5, atol=1e-7` for float32 FFT and interpolation arithmetic.
Dropout checks establish exact masks, gradients and final RNG-state parity.
Forward-call counts prove that the default actually recomputes during backward
and disabling checkpointing avoids recomputation. Invalid future values fail
before the first model call; incompatible fields and overflowing sums raise.

All **121 existing objective, training, transport-training and pretraining-module
tests and 203 subtests passed in 6.00 seconds**. In total, **159 distinct test
methods passed**. The catalog audit matches all 1,111 methods across 38 files,
with unique IDs and complete Given/When/Expect/Why descriptions. The full suite,
GPU/DDP rollout training and long-horizon memory/performance were not tested.
Scientific role isolation belongs to the sequence tests documented below;
the objective receives tensors without scientific identities.

From the package directory:

```sh
PYTHONPATH=src:../datum/src python -B -m pytest -q tests/test_rollout_objective.py tests/test_objective.py tests/test_training.py tests/test_transport_training.py tests/test_pretraining_module.py
```

Runtime: Python 3.12.16, PyTorch 2.10.0+cpu, Lightning 2.6.1 and
neuraloperator 2.0.0. Automatic rollout training dispatch and JSON persistence
of its settings remain a subsequent implementation unit. Existing one-step
validation and checkpoint selection are unchanged.

### Rollout sequence data — 2026-12-09

`trajectory_rollout` creates one initial history and a required consecutive
target horizon per selected record, with training-only selection by default.
It reuses the existing fold, identity and scientific-field checks. The new
dataset is a standalone API; that implementation unit included no
differentiable model loop or JSON wiring. Existing one-step validation and
checkpoint selection stay active.

All **46 new tests and 39 subtests passed in 3.71 seconds** on CPU. Known arrays
establish chronological channel packing and future-time order independently.
Changing every future target leaves the initial history identical. Replacing
validation or test values leaves every training sequence identical. Deliberately
unreadable fields prove that all-role duplicate, overlap, missing-reference and
changed-group checks run before payload access, and that unselected roles are
not read. Same-group fragments produce separate samples; an insufficient record
raises instead of padding or borrowing another record's observations.

All **107 relevant existing tests passed**: 58 pair tests with 25 subtests in
3.67 seconds, plus 49 configured experiment/pretraining tests with 31 subtests
in 10.94 seconds. These include validation-loss checkpoint selection, existing
one-step sample lineage and train-only pretraining. Three distributed tests
were deliberately deselected from the latter run. In total, **153 distinct
test methods passed**. The complete 1,073-method suite and GPU/distributed
rollout training were not run. All test descriptions and unique IDs were
audited against the catalog.

From the package directory:

```sh
PYTHONPATH=src:../datum/src python -B -m pytest -q tests/test_trajectory_rollout.py tests/test_trajectory_pairs.py tests/test_experiment_run.py tests/test_pretraining_run.py -k 'not distributed'
```

The runtime was Python 3.12.16, PyTorch 2.10.0+cpu, Lightning 2.6.1 and
neuraloperator 2.0.0. Separation is guaranteed for declared record/group
identities; the slicer cannot detect undisclosed relatives or identical content
assigned unrelated IDs. Datum's preparation loader separately verifies all
saved arrays before this API selects fields.

### Epoch StepLR — 2026-12-09

The optional step scheduler is implemented with an explicit positive integer
`step_size` and `gamma=0.5` by default. It advances after each joint-training
epoch and never consumes validation loss. The all-problems example uses period
20 for 100 joint epochs. Transport pretraining retains a constant rate and
starts a new scheduler when joint training begins.

All **20 new tests passed in 5.49 seconds**. Real Lightning fits produced the
independent expected epoch-start rates `[0.1, 0.1, 0.05, 0.05, 0.025]` for period
two. The same sequence held without validation and with gradient accumulation.
Resuming after two epochs matched five uninterrupted epochs exactly in weights,
optimizer state, scheduler state, global steps and rate history, using both
validation-end and train-epoch-end checkpoints, plus a train-only checkpoint.
An actual generated LFNO run logged transport rates `[0.005, 0.005]` and joint
rates `[0.005, 0.005, 0.0025]` across its two stages.

All **182 relevant existing checks passed**: optimizer settings 28, training
48 and experiment configuration 40 in 5.20 seconds; benchmark configuration 45
and transport configuration 21 in 14.36 seconds. This includes the existing
plateau checkpoint-resume checks. The new StepLR branch does not enter the
plateau pending-observation replay. In total, **202 distinct tests passed**
for this change. All were CPU checks; multi-GPU StepLR was not exercised.
The complete 1,027-method suite was not rerun. Test descriptions and unique IDs
were audited against the catalog.

From the package directory:

```sh
PYTHONPATH=src:../datum/src python -B -m pytest -q tests/test_step_scheduler.py tests/test_optimizer_settings.py tests/test_training.py tests/test_experiment.py tests/test_benchmark.py tests/test_transport_configuration.py
```

The runtime was Python 3.12.16, PyTorch 2.10.0+cpu, Lightning 2.6.1 and
neuraloperator 2.0.0. Full experiment restart/resume remains a separate workflow;
these continuation tests use `Trainer.fit(..., ckpt_path=...)` directly.


### Transport-only pretraining and history-ten defaults — 2026-12-09

The new model transport API passed **13** focused tests and **73** existing
LSNO/LFNO regression tests. The dedicated pretraining adapter passed **30**
checks, including a real CPU fit and independently calculated objective
`4 + 0.001 * 51 = 4.051`. These prove a unit field coefficient, the declared
velocity reduction, predictor-only Adam and unchanged correction state.

Configuration/default, pairing, benchmark and loss-plot checks passed **185**
tests: 15 pretraining configuration, 40 existing configuration, 58 pairing,
45 benchmark and 27 loss-curve methods. The supplied campaign now expands to
300 fits with history ten. The obsolete sampler-padding rejection was replaced
by acceptance of the user's padding policy: 900 validation pairs become 904
visits at eight ranks. No divisibility gate was introduced.

All **20** new end-to-end tests passed. Seventeen CPU checks completed in
1.740 seconds using actual two-stage LSNO/LFNO and benchmark fits. Three
checks completed in 23.202 seconds under both explicit Lightning-owned workers
and external torchrun, each using two CPU ranks. The tests establish one
rank-zero preparation, train-only pretraining lineage, every valid ten-frame
window, unchanged pretrained core, predictor updates, a fresh joint optimizer,
separate metrics/checkpoints/plots, zero-epoch skip, failure-state restoration
and synchronized final parameters. Local loopback sockets were allowed for
the distributed verification. No GPU or physical multi-node result is claimed.

Existing experiment, configured-transport and benchmark-run regression suites
also passed all **73** checks. The two launch regressions completed in 38.05
seconds with local sockets enabled. The shared child-process test harness now
adds both package source roots explicitly, so these checks work without an
installed Datum distribution. The first sandbox run was blocked from opening
a socket; the permitted rerun passed.

Another **155** existing U/IU, module-boundary, training, transport-loss, storage
and evaluation tests passed in 19.69 seconds. Five installed-wheel/source-rebuild
checks passed in 22.826 seconds, covering configured training, optional dependency
metadata, shipped examples and history-ten expansion. In total, **554 distinct
methods passed for this change**, including all 85 new tests. The full 1,007-method
suite was not rerun. Environment: Python 3.12.16, PyTorch 2.10.0+cpu,
Lightning 2.6.1 and neuraloperator 2.0.0. Automatic pipeline resume and eight-GPU
execution remain outside this verification.

Focused commands from the package directory (Datum must be importable):

```sh
PYTHONPATH=src:../datum/src python -B -m pytest -q tests/test_transport_model.py tests/test_pretraining_module.py tests/test_pretraining_configuration.py
PYTHONPATH=src:../datum/src python -B -m pytest -q tests/test_pretraining_run.py
```

The catalog audit matches all 1,007 executable test methods, with unique IDs
and concrete Given/When/Expect/Why descriptions. Recorded older campaign counts
below describe their historical configurations, not the current example.


The case-index checks BM01ag–BM01ai, BM04f and BM04i passed on CPU. They
cover all 15 case indices, invalid selections, batch size and patience, a
CLI dry run and two coordinators publishing beneath the same output root.
The launch check records the selected worker commands after real preparation.

### Autoregressive rollout evaluation

On 2026-12-08, all **15 evaluation tests passed on CPU**. Four completed
diffusion fits exercised test-fold selection and checkpoint inference. Direct
recursive predictions reproduced the saved L2 errors. Comparisons used a
saved common test solution when available and a newly seeded solution for
winners from different folds. Pillow opened each reported PNG and all three
frames in each evaluation GIF. Analytical checks covered multichannel
feedback, all four metrics, zero references and constant fields.

### Five-fold all-problems benchmark

On 2026-12-08, the benchmark CLI and both wheel expansion checks produced
600 distinct fits. Reduced CPU preparations for all 15 cases used 50
trajectories each. All 75 folds had disjoint 30/10/10 groups, and every
trajectory appeared once in validation and once in test. A small FNO campaign
completed one CPU epoch on each of five folds. BM04h also completed a
published nonzero fold on two CPU ranks.

Of the 42 benchmark configuration and preparation tests, 41 passed. BM01y
also failed on the prior holdout configuration. It expects expansion to
reject four-rank validation when Lightning would pad the validation sampler.

### Explicit SNO and LSNO shearlet schedule

On 2026-12-07, all **40 benchmark configuration/preparation tests passed in
14.340 seconds** with `shears: [1, 1, 2, 2, 4, 4, 8]` written explicitly for
both SNO and LSNO. BM01ae checks that all expanded SNO/LSNO runs retain that
list; BM01ad constructs all sixteen distinct models at the requested 256-by-256
grid. This pins the existing grid default without changing the numerical bank.
The documentation audit matches all 830 test descriptions and guide counts.

### Shared generated-problem benchmark

On 2026-12-07, the benchmark checks covered all **120 configurations** across
15 cases, four models and two histories. Recipe checks exercise actual initial
condition sampling while intercepting numerical evolution. Constructor checks
instantiate the distinct model configurations at N=256 without fitting.
The **38 configuration/preparation checks passed in 1.213 seconds**; the final
constructor test then passed separately in **13.329 seconds**, constructing
all sixteen distinct actual-grid model configurations. All 39 methods in
`test_benchmark.py` are covered by these results.

The **11 shared-fit checks passed in 3.807 seconds**, exercising sixteen actual
one-epoch CPU fits: all four models, histories one and five, and both scalar
diffusion and two-channel wave data. They verify learned parameter changes,
one preparation per case, unchanged whole-trajectory roles, role-isolated pair
lineage, individual metrics/plots and exact checkpoint predictions after moving
an entire problem folder. A completed fit refuses replacement.

The **eight launch checks passed in 44.381 seconds**. The real local Lightning
coordinator finishes both histories with two CPU ranks and one preparation;
an external torchrun worker consumes published data without generating it.
Only global rank zero plots each fit. The initial sandboxed launch attempt was
blocked by loopback-socket permissions; the successful run allowed local sockets.

The **two changed package checks passed in 12.017 seconds**, confirming that
both installed artifact types expand the complete matrix and the source archive
ships both JSON examples. The **188 existing configuration, storage, fit,
pairing and device checks passed in 4.728 seconds** after adding the benchmark.
The numerical environment is the same as the experiment-folder verification
below. Full-size simulation/training, GPU/NCCL and physical multi-node execution
were not run. The complete suite was not rerun for this additive module; focused
results and the earlier full regression are recorded separately.
The documentation audit matches all 829 test descriptions, catalog entries
and guide counts, and parses 53 source/test files as Python 3.10.

### Self-contained experiment folders and loss plots

On 2026-12-07, the full regression run passed **769 tests in 214.393 seconds**.
After adding the final dangling-output-symlink guard, all **40 configuration
tests passed in 0.066 seconds**, including the new refusal case. That revision
contained **770 documented methods**, all covered by these runs. The environment
was Python 3.12.16, PyTorch 2.15.0+cpu, neuraloperator 2.0.0, Lightning 2.6.6,
NumPy 2.5.5 and Matplotlib 3.11.2.

The 16 storage tests passed separately in 0.686 seconds. They establish exact
scientific artifact copies, independence from source edits/removal, portable
settings, and exact CPU checkpoint predictions after moving a complete
experiment. Copy and plotting failures leave no completed result marker.
The 21 loss-curve tests passed in 1.834 seconds, checking actual plotted values,
sparse metric rows, invalid/ambiguous inputs and headless PNG rendering.
A real five-epoch CPU run also produced a loss PNG that was visually inspected.

All 32 configured-run tests passed separately in 4.159 seconds. The 15
distributed CLI tests passed in 79.023 seconds, including exactly one plotting
call on global rank zero under local and external launchers. Three changed
package checks passed in 14.007 seconds, verifying both installed artifact
workflows and the Matplotlib training dependency. These cases also passed in
the full regression run. GPU/NCCL, real Slurm allocations and separate physical
hosts remain unverified. The documentation audit matches all 770 descriptions,
catalog entries and guide counts, and parses 50 source/test files as Python 3.10.

### Trajectory slicing before self-contained experiments

### Current verification with trajectory histories

On 2026-12-07, all **721 tests passed in 201.534 seconds**. The 57 focused
trajectory-pair tests also passed in 0.038 seconds. They use explicit numerical
arrays and saved memberships to check adjacent pairs, chronological windows,
record/group separation, no cross-record slicing, target exclusion, independent
sample storage, lineage, unchanged RNG states and physical field contracts.
The former fixed-frame tests were replaced by these next-frame contracts.

All 28 real experiment tests passed separately in 1.434 seconds. FNO, SNO,
LSNO and LFNO completed both history-one and history-two fits. Saved pair
counts and every sample's record/group identities, indices and times matched
the original preparation. Both installed-artifact experiment checks passed
in 13.350 seconds with history-two inputs.

The 12 distributed experiment tests passed separately in 75.738 seconds and
again in the complete suite. Independent evaluation over all validation pairs
matched the two-rank selection score. An odd trajectory count with an even
pair count was accepted; a pair count requiring sampler padding was rejected.
Existing launcher, model synchronization and checkpoint checks remain passing.

The environment was Python 3.12.16, PyTorch 2.15.0+cpu, neuraloperator 2.0.0,
Lightning 2.6.6, NumPy 2.5.5, Matplotlib 3.11.2 and Datum 0.1.0.dev0.
GPU/NCCL execution, real Slurm allocations, physical multi-host networking and
the declared minimum dependency versions remain unverified. The documentation
audit confirmed 721 unique complete test descriptions, matching catalog/guide
counts and Python 3.10 syntax for all 47 source/test files. Python 3.10 execution
itself was not tested. These checks enforce declared group identities; they do
not discover unrecorded relationships between trajectories or establish learned
prediction quality.

### Verification with focused training modules before trajectory slicing

On 2026-12-07, all **677 tests passed in 196.491 seconds**. The suite covers
configuration parsing, data preparation, losses, optimizer construction,
callbacks and the configured runner through their current module paths. The
old experiment module and flat optimizer arguments are no longer present.

The 73 focused training/optimizer tests also passed in 0.841 seconds. They
check selective AdamW decay through actual real and complex parameter updates,
Adam selection, plateau observations and independent saved settings. Real
Lightning fits compare uninterrupted training with resumed training at epoch
boundaries, for checkpoints saved at either validation end or training epoch
end. Model parameters, optimizer state, scheduler state and progress agree.
These checks do not establish replay after a mid-epoch interruption.

All 18 distributed tests passed separately in 72.308 seconds and again in the
full suite. Real CPU runs cover automatic and explicit Lightning environments,
torchrun, two simulated nodes on one host, rank-zero generation, synchronized
updates and validation means. The 43 device/environment cases additionally
check Slurm rank placement, device selection and deterministic Trainer settings.
The configured runner also completed a real Adam/plateau fit and saved its
optimizer and scheduler states.

The environment was Python 3.12.16, PyTorch 2.15.0+cpu, neuraloperator 2.0.0,
Lightning 2.6.6, NumPy 2.5.5, Matplotlib 3.11.2 and Datum 0.1.0.dev0.
GPU/NCCL execution, real Slurm allocations, physical multi-host networking and
the declared minimum dependency versions remain unverified. The documentation
audit confirmed 677 unique complete descriptions, matching catalog/guide counts,
distinct implementation basenames and Python 3.10 syntax for all 45 source/test
files. Python 3.10 execution itself was not tested.

### Verification with distributed launch environments before the module split

On 2026-12-07, all **640 tests passed in 197.743 seconds**. This includes 40
device/environment cases and seven additional distributed CLI cases, alongside
the existing numerical, training, package installation and preparation checks.
The 11 focused distributed CLI tests also passed in 64.325 seconds; the final
40 device/environment tests passed separately in 0.072 seconds.

Real CPU launches verified Lightning subprocess discovery, an explicit
LightningEnvironment under inherited Slurm variables, torchrun discovery, and
two simulated nodes on one host. Each distributed fit generated data once on
global rank zero and saved its resolved execution layout. A mismatched external
world size failed before data generation. Mocked scheduler tests also accepted
valid cyclic Slurm rank placement and rejected ranks outside the declared world.

The environment was Python 3.12.16, PyTorch 2.15.0+cpu, neuraloperator 2.0.0,
Lightning 2.6.6, NumPy 2.5.5, Matplotlib 3.11.2 and Datum 0.1.0.dev0.
GPU/NCCL execution, real Slurm allocations, physical multi-host networking and
the declared minimum dependency versions remain unverified. The documentation
audit confirmed 640 unique complete descriptions, matching catalog/guide counts,
and Python 3.10 syntax for all 38 source/test files. Python 3.10 execution itself
was not tested.

### Initial verification with configured experiments

On 2026-12-07, all **593 tests passed in 145.646 seconds**. The 84 added cases
cover JSON configuration, independent frame selection, real generation and
training, safe reuse and refusal, configured optimizer controls, two-process
coordination and installed experiment artifacts. Existing numerical, model,
adapter, distributed and package checks also passed.

The four focused experiment distributed tests passed separately in 24.138
seconds. They invoked the documented module command directly, letting Lightning
launch the second CPU rank. Generation occurred exactly once on global rank
zero; independent evaluation reproduced its unique-record validation mean.
The complete JSON example also generated twelve real trajectories and completed
two CPU epochs, saving four optimizer steps, losses and best/last checkpoints.

The environment was Python 3.12.16, PyTorch 2.15.0+cpu, neuraloperator 2.0.0,
Lightning 2.6.6, NumPy 2.5.5, Matplotlib 3.11.2 and Datum 0.1.0.dev0.
GPU/NCCL and the declared minimum dependency versions remain unverified.
The documentation audit confirmed 593 unique complete test descriptions,
matching catalog and guide counts, and Python 3.10 syntax for all 37 source/test
files. Execution on Python 3.10 itself was not tested.

### Verification with distinct module names before the experiment runner

On 2026-12-07, all **509 tests passed in 112.607 seconds** after renaming the
reusable layers to `sno_convolution.py` and `local_unet.py`, and the shared helper
to `utils.py`. All numerical, training, distributed and installed wheel/source
rebuild checks use the current imports. No compatibility wrappers are retained.

All eleven model, layer and visualization README examples passed with the updated
imports; the plotting example emitted the expected noninteractive Agg warning.
A source scan confirmed distinct implementation filenames apart from standard
`__init__.py` markers, and no obsolete layer imports. The documentation audit
verified matching case descriptions, unique IDs, counts and Python 3.10 syntax.

The environment was Python 3.12.16, PyTorch 2.15.0+cpu, neuraloperator 2.0.0,
Lightning 2.6.6, NumPy 2.5.5 and Matplotlib 3.11.2. GPU/NCCL execution remains
unverified.

### Verification before removing pre-release compatibility wrappers

On 2026-12-07, all **511 tests passed in 110.971 seconds** with Python 3.12.16,
PyTorch 2.15.0+cpu, neuraloperator 2.0.0, Lightning 2.6.6, NumPy 2.5.5 and
Matplotlib 3.11.2. The run included two-process CPU Gloo training, direct-wheel
and source-rebuilt installations, all existing numerical tests, and the new
import-boundary checks. Both installed artifacts successfully optimized the
public FNO through the Lightning adapter. Dependency metadata retained optional
training and visualization requirements.

All twelve runnable CPU README examples passed after updating their imports,
including the complete training script. The plot example emitted the expected
Agg warning for its explicit show call. The two-GPU Trainer example was not
executed because no GPUs are available. The declared
PyTorch 2.10 minimum was not executed; the tested version was 2.15.0+cpu.

### Focused verification

On 2026-12-07, all 40 adapter tests passed, including 90 parameterized subtests,
and all seven distributed tests passed. The adapter run took 5.20 seconds with
Python 3.12.16, PyTorch 2.15.0+cpu and Lightning 2.6.6. Its warnings concerned
dependency deprecations, intentionally omitted validation loaders and the small
fixtures' worker counts. A separate comparison of twelve saved model variants
before and after module organization produced identical results. The expanded
full-suite result is recorded above.

### Historical verification before training and module organization

On 2026-12-07, all 457 tests in the earlier suite passed in 90.368 seconds with Python 3.12.16,
PyTorch 2.15.0+cpu, neuraloperator 2.0.0, NumPy 2.5.5 and Matplotlib 3.11.2.
All 29 focused visualization tests also passed independently in 3.957 seconds,
using the noninteractive Agg backend without warnings.
The full run built and installed a wheel directly and rebuilt a wheel from
the source archive. Both installations passed the public builder, bank,
spectral-layer, periodic-transport, predictor, complete Lagrangian model
and U/IU update checks outside the checkout. Both installations rendered the
known full-band coverage image, and their metadata kept Matplotlib optional.

All eleven README Python examples ran successfully with one CPU thread. The
plotting example rendered under Agg; its explicit plt.show() produced the
expected noninteractive-backend warning. The sample 128 by 128 debug image
was also exported to PNG and visually inspected for readable axes and panels.
The documentation audit confirmed that every test has a unique ID and a
matching Given / When / Expect / Why entry in the case catalog, and that
per-file counts agree with this guide. All package and test files parse with
Python 3.10 syntax; execution on Python 3.10 itself was not tested.
