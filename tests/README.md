# Correctness tests

The suite has 854 test methods. Each describes one observable behavior with a
concrete Given / When / Expect / Why rationale. Parameter tables vary inputs
for the same rule. Spectral tolerances reflect float32 FFT roundoff; transport
tolerances account for interpolation arithmetic in the tested dtype. Native
model, state, gradient and RNG comparisons require exact equality in the same
environment.

| File | Methods | What it establishes |
| --- | ---: | --- |
| `test_backbone.py` | 41 | Explicit construction, native computation, coordinate opt-out, standalone/nested state replay, ownership, supported inputs and layer-factory integration |
| `test_fno.py` | 11 | Fourier-specific public builder, native predictions and gradients, RNG, checkpoints and representative shared guards |
| `test_fourier_backend.py` | 3 | Analytical Fourier modes, bandwidth truncation and an independent input derivative |
| `test_shearlet_bank.py` | 51 | Log-radius windows, cone seams, four analytical basis terms, empty bands, grid parity, defaults and ownership |
| `test_sno.py` | 73 | SNO analytical modes, channel mixing, gradients, state/configuration, layer protocol and native model integration |
| `test_transport.py` | 53 | Periodic interpolation, map order, velocity exponentiation, gradients, ownership and finite arithmetic |
| `test_transport_predictor.py` | 49 | Periodic features, Gaussian filtering, centered curls, native FNO prediction, initialization, gradients and checkpoint configuration |
| `test_lagrangian.py` | 46 | Full LSNO composition, analytical source lookups, one bicubic field warp, residual selection, diagnostics, gradients and checkpoint configuration |
| `test_lfno.py` | 27 | Native Fourier correction, paired LSNO transport, equal-seed predictor initialization, gradients, mode counts, ownership and checkpoint configuration |
| `test_unet.py` | 50 | Periodic local branch, independent U and shared IU equations, all four enhanced families, gradients, ownership and checkpoint configuration |
| `test_loss_curves.py` | 21 | Exact sparse CSV observations, loss labels, ambiguous/invalid input rejection and headless PNG rendering |
| `test_visualization.py` | 29 | Frequency-plane reconstruction, raw coverage, candidate IDs, rendering, ownership and explicit plotting inputs |
| `test_training.py` | 45 | Supervised loss and gradient answers, explicit batch contracts, AdamW ownership, real Lightning fits, weighted metrics, checkpoint restoration and independent saved configuration |
| `test_optimizer_settings.py` | 28 | Explicit optimizer/scheduler settings, Adam selection, selective decay with numerical updates and independent plateau observations |
| `test_training_distributed.py` | 7 | Two-process CPU Gloo fits, sampler sharding, parameter broadcast and synchronization, native complex updates, step counts and global validation means |
| `test_experiment.py` | 40 | Strict JSON configuration, file-relative paths and positive input-history settings |
| `test_trajectory_pairs.py` | 57 | Exact adjacent/window samples, channel packing, role and group separation, per-sample ownership, lineage and scientific field contracts |
| `test_experiment_storage.py` | 16 | Owned scientific copies, source independence, portable settings, relocation with checkpoint replay and incomplete-run preservation |
| `test_experiment_run.py` | 32 | Real configured fits, owned generation/import, failure preservation, all model families, checkpoints, CSV losses, saved plots and portable run metadata |
| `test_execution_settings.py` | 43 | Node/device selection, CUDA visibility, automatic and explicit environments, rank consistency, cyclic Slurm placement and failure before generation |
| `test_experiment_distributed.py` | 15 | Real local and torchrun CLI launches, simulated node ranks, rank-zero generation, execution metadata, exact validation means and launch mismatch refusal |
| `test_benchmark.py` | 45 | Complete case/model/history/fold expansion, explicit shared shearlet schedule, numerical recipe and model construction, shared preparation, saved fold rotation and refusal of mismatched data/settings |
| `test_benchmark_run.py` | 20 | Sixteen real scalar/wave fits, shared folds, pair isolation, checkpoint relocation, saved losses/plots, worker isolation and local/external two-rank launches |
| `test_rollout.py` | 7 | Multichannel autoregressive feedback, inference mode, nonfinite forecasts, Euclidean and absolute errors, windowed SSIM and degenerate references |
| `test_rollout_plots.py` | 3 | Numerical fields and signed errors on shared scales, grid orientation, PNG snapshots and GIF frame timing |
| `test_evaluate.py` | 8 | Held-out checkpoint rollouts, forecast times, validation-based selection, shared references, comparison media, inference devices and case indices |
| `test_modules.py` | 2 | Optional dependency boundaries and independence of reusable layers from complete models |
| `test_package.py` | 32 | Models, banks, transport, U/IU updates, coverage plots, Lightning optimization and benchmark expansion from installed wheels and rebuilt source archives, including optional dependency metadata and test documentation |

| Test family | Methods | Scope |
| --- | ---: | --- |
| B01 | 14 | Constructor boundaries, coordinate selector, lifting channels, default depth and mode-list ownership |
| B02 | 14 | Native parameter/output/gradient/RNG parity, standalone/nested state replay and input ownership |
| B03 | 13 | Forward contract and compatible layer factories |
| N01 | 11 | Public FNO construction, computation, state and guarded input contract |
| N02 | 12 | Public SNO model construction, native predictions and gradients, state, RNG and fixed-grid contract |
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
| L04 | 18 | Residual indices, integration bounds, fixed-grid inputs, precision, finite predictions, ownership, RNG and diagnostic selector |
| A01 | 9 | LFNO native core, independent mode counts, coordinates, LSNO transport parity, predictor initialization and residual behavior |
| A02 | 10 | Nonzero LFNO checkpoint replay, core/mode/grid/architecture compatibility and gradient paths |
| A03 | 8 | Fourier mode declaration, ownership, fixed input resolution and rejection of shearlet settings |
| U01 | 15 | Local branch geometry, periodic seams, odd pooling/cropping, architecture, float32 contract, gradients and standalone replay |
| U02 | 7 | U/IU analytical updates, one spectral evaluation, shared recurrence derivative and independent versus shared parameters |
| U03 | 10 | All-family integration, source ownership, evaluation mode, preserved transport and initialization, active gradients and checkpoint replay |
| U04 | 7 | Checkpoint rejection of changed updates, iteration counts, steps, branch dimensions, Fourier modes and SNO grids |
| U05 | 11 | Variant selection, explicit IU settings, numerical bounds, supported models, repeated conversion, model precision and fixed-grid limits |
| LC01 | 21 | Raw loss curves, sparse rows, exact epoch/value coordinates, CSV validation, lazy imports and headless rendering |
| D01 | 8 | Independent odd/even frequency arrays, asymmetric Nyquist samples, raw coverage, masked holes, candidate-ID panels and singleton axes |
| D02 | 7 | Frequency coordinates, PNG rendering, tensor/gradient/RNG ownership, lazy imports and explicit display |
| D03 | 14 | Bank, grid, window, ID and selection contracts, including finite squared coverage |
| TR01 | 8 | Model, objective, optimizer-number, parameter-dtype and Trainer-precision contracts |
| TR02 | 8 | Model, tensor and RNG ownership, delegated inference, analytical MSE/MAE gradients, logging declarations and scalar hyperparameters |
| TR03 | 12 | Explicit two-field batches, BCHW shape, float32 precision, paired examples, device agreement, finite values and loss overflow |
| TR04 | 12 | Unique AdamW parameters, actual learning, weighted validation, model and optimizer replay, independent checkpoint configuration and load-override rejection |
| TR05 | 5 | Plateau resume at both checkpoint timings, nested settings ownership, scheduler override rejection and learning-rate logging |
| OP01 | 18 | Adam/AdamW and plateau configuration defaults, invalid settings and nested configuration ownership |
| OP02 | 10 | Actual Adam/AdamW types, selective real/complex decay, model requirements and plateau scheduler observations |
| TD01 | 7 | Two-rank sampler coverage, initial broadcast, synchronized updates, complex weights, optimizer counters, validation means and finite fitted parameters |
| EX01 | 40 | Configuration defaults, strict JSON/schema/argument settings, explicit numeric boundaries and path resolution |
| TP01 | 26 | Exact chronological windows, role isolation, whole-record boundaries, sample ownership and physical lineage |
| TP02 | 31 | History/role arguments, saved record/group identity, disjoint memberships, field semantics, time intervals and float32 representability |
| ES01 | 16 | Owned generated/imported preparations, byte preservation, source removal, relative settings and moved-folder model replay |
| EX03 | 32 | Owned generation/import/refusal, checkpoint learning, CSV selection scores, loss artifacts, portable provenance and configured model families |
| EX04 | 43 | Hardware-independent parsing, runtime GPU selection, node counts, launcher/environment policy and external rank checks |
| ED01 | 7 | Rank-zero generation, two-rank fitting, unique-pair validation scores and padding rejection |
| ED02 | 8 | Explicit Lightning environment, actual torchrun, simulated nodes, execution metadata, once-only generation and pre-generation launch mismatch refusal |
| BM01 | 35 | Zero-based case selection, batch size and patience, all 600 requested configurations, explicit SNO/LSNO shear schedule, actual recipe sampling and model construction, channel/residual contracts, independent settings and pre-generation validation |
| BM02 | 10 | Once-per-case generation, disjoint 30/10/10 roles, validation and test coverage over five folds, portable settings, verified reuse and refusal of changed/corrupt shared data |
| BM03 | 11 | All model/history scalar/wave fits, actual updates, shared scientific files and memberships, pair lineage, metrics/plots and relocation without prediction changes |
| BM04 | 9 | Shared output roots for case array tasks, explicit worker subprocesses, failure propagation, preparation-only operation, coordinator guards, dry-run and actual local/torchrun two-rank fits |
| RO01 | 3 | Autoregressive updates across histories and channels, inference context and nonfinite forecasts |
| RO02 | 4 | Independent L2, relative L2, MAE and local SSIM answers, including zero references and small grids |
| RP01 | 3 | Rectangular field orientation, fixed color scales, timed GIF frames and shape validation |
| EV01 | 8 | Checkpoint restoration, test-only scoring, cross-model reference selection, paired image/animation outputs and API/CLI device and case selection |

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
Use `-p test_modules.py` for optional dependency and layer-to-model boundaries.
Use `-p 'test_experiment*.py'` for the configured runner, including its distributed
CLI; use `-p test_experiment.py` for configuration alone and
`-p test_trajectory_pairs.py` for role-isolated frame/window slicing.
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

## Independent answers and evidence limits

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
settings and the same initial RNG state. Matching it establishes faithful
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
