# Spectralop project plan

Spectralop provides reusable spectral layers and model construction with
neuralop as its only operator backend. Models consume PyTorch tensors. Dataset
reading, scientific record assembly, normalization fitting and history packing
remain separate from model computation. The optional training subpackage adapts
existing models to Lightning for supervised optimization and runs JSON experiments
using Datum preparations.

## Implemented architecture

`build_operator` constructs a shared two-dimensional architecture. The default
convolution is neuralop's native Fourier convolution; a compatible layer factory
can replace it. The surrounding lifting, projection, normalization, activation,
channel MLP and skip connections stay the same. This makes the architectural
comparison explicit; it does not match parameter counts automatically.

The model builders' input contract is a nonempty float32 tensor with shape
`(batch, channels, height, width)`. Output has the same spatial shape. Height
must be even because neuraloperator 2.0.0 mishandles the inverse Fourier shift
for odd heights; width may be odd. The initial verification target is CPU
float32. Other precisions, accelerator behavior and output resizing are not
part of this first contract.

The default profile uses grid coordinates on `[0, 1)^2` and one biased pointwise
linear lifting from the augmented input directly to the operator width, without
an activation. Native `lifting_channel_ratio=0` implements this map. Projection
has two layers with intermediate width twice the operator width and GELU. Hidden
blocks use GELU, no hidden normalization, a linear spectral skip and a soft-gated
channel-MLP skip. It uses no padding,
dropout, factorization, resolution scaling or preactivation. The mode counts
follow neuralop's full-spectrum convention, including `m // 2 + 1` retained
bins on the real FFT axis.

All four model families and the transport predictor inherit the linear lift;
U/IU conversion retains it. Their coordinate features and projection/block
structure remain unchanged. This is a supported native configuration rather
than the backend's default two-layer lift. Existing two-layer checkpoints have
incompatible parameter shapes and are rejected without conversion. Constructor
metadata and architecture reports record the new shape, with no applied lifting
activation. Removing a layer also changes initialization RNG consumption; equal
seeds do not promise the old values for later parameters.

The backbone accepts `norm=None` by default and `norm="instance_norm"` for
optional per-sample/channel spatial normalization. The native option has epsilon
1e-5, no affine parameters and no running statistics. It applies before the
spectral skip addition and after the channel MLP plus its skip. The choice is
saved as explicit extra state and checked during standalone and nested loading;
matching tensor keys alone cannot distinguish these architectures. Native FNO
states require an explicit matching choice in construction metadata when imported.
Old development states without the new declaration are rejected.

All current model builders and the transport predictor inherit the new default.
Public per-model and predictor selectors, JSON exposure and U/IU effective-choice
handling remain subsequent review units. U/IU blocks have no normalization;
backbone extra state in those models records base-construction provenance.

`build_operator` accepts `positional_embedding="grid"` or `None`. The default
retains the raw grid. `None` disables automatic coordinates when a caller
supplies its own features, as the periodic transport predictor and Lagrangian cores
do. The FNO and SNO model builders keep the default embedding.

`spectralop.models.build_fno` constructs this architecture with native `SpectralConv`
fixed as the layer. It takes explicit channel counts, hidden width, mode counts
and an optional layer count (default four), then returns the guarded FNO directly.
It reuses construction and validation without adding a parameter namespace,
alternate Fourier implementation or dataset adapter.

Construction, the FNO builder and the guarded forward contract are covered by
focused correctness and packaging tests. The test guide records the complete
results. An arbitrary replacement factory is not certified merely because it
can be passed to `build_operator`.

## Incremental implementation sequence

Complete each agreed implementation scope with its tests and documentation,
then review before starting the next unit. The default scope is one production
file; the complete SNO spectral layer includes its bank, basis and integration.

| Unit | Responsibility | Status |
|---|---|---|
| Shared backbone | Construct the explicit neuralop profile with native Fourier convolution or a supplied layer factory | Implemented and tested; ready for review |
| FNO builder | Expose the shared architecture with native Fourier convolution fixed and native parameter layout preserved | Implemented; correctness checks documented in the test guide |
| Shearlet bank and basis | Build log-radius cosine windows and four fixed frequency basis terms | Implemented in `layers/shearlet_bank.py` |
| SNO convolution and builder | Learn four real channel matrices per band and integrate with the shared neuralop profile | Implemented in `layers/sno_convolution.py` and `models/sno.py` |
| Periodic transport | Sample periodic fields, compose displacements and exponentiate velocities | Implemented in `layers/transport.py`; ready for review |
| Stream-function predictor | Predict periodic stream functions with native FNO and turn their smoothed curls into velocities | Implemented in `models/transport_predictor.py`; ready for review |
| LSNO | Compose predicted transport maps, warp fields once and apply an SNO correction core | Implemented in `models/lagrangian.py`; ready for review |
| LFNO ablation | Reuse the Lagrangian composition with a native FNO correction core | Implemented in `models/lagrangian.py`; ready for review |
| U-Net enhanced models | Apply independent or recurrent U-Net enhanced updates to FNO, SNO, LSNO and LFNO | Implemented in `layers/local_unet.py` and `models/unet.py`; ready for review |
| Shearlet-bank visualization | Show frequency coverage and selected window powers without changing the bank | Implemented in `visualization/shearlets.py`; ready for review |
| Supervised training | Wrap an existing model with MSE/MAE, Adam/AdamW, optional plateau scheduling, epoch metrics and Lightning checkpoints | Implemented in the training subpackage; CPU and two-process Gloo checks |
| Package organization | Separate models, layers, training and visualization with distinct implementation filenames and shared helpers in `utils.py` | Implemented; callers use canonical imports, without pre-release compatibility wrappers |
| Configured experiment | Reuse verified Datum data or generate it if absent; select one saved fold and slice adjacent frame/history pairs; construct and train a model | Implemented in `training/runner.py`; ready for review |
| Transport pretraining | Train only the predictor on saved train windows, then start a fresh joint optimizer | Implemented for LSNO/LFNO, including U/IU variants; history defaults to ten. |
| Trajectory pairing | Slice next-frame samples within saved roles, pack chronological history channels and retain per-sample lineage | Implemented in `training/trajectory_pairs.py` and wired into JSON training; ready for review |
| Rollout sequences | Select one initial history and an explicit consecutive target horizon per saved record | Implemented in `training/trajectory_pairs.py` and wired independently to configured joint training and validation; pretraining retains train-only one-step windows. |
| Differentiable rollout objective | Feed predictions back and sum per-step task/transport losses through the full graph | Implemented with explicit Python evaluation and Lightning dispatch, persisted mode/horizon/checkpoint settings, summed and per-step metrics. |
| Generated-problem benchmark | Prepare each case once and launch each model/history fit on every saved fold in its own process | Implemented in `training/benchmark.py` with `examples/all_problems.json`. Full campaign and GPU execution remain unverified. |
| Evaluation | Score autoregressive rollouts on saved test folds and compare validation-selected checkpoints in PNG and GIF field/error plots | Implemented in `training/evaluate.py` with per-step L2, relative L2, MAE and SSIM. |
| Extended experiment orchestration | Add resume and optional tracking | Planned |

SNO is available as a standalone layer and through `build_sno`. Periodic
transport functions and the stream-function predictor are available
independently. Complete Lagrangian models are available through `build_lsno`
and `build_lfno`. `with_unet` enhances all four model families; `UNet2d` is
also independently reusable.

## Model family and ablations

The model family uses native Fourier or shearlet spectral layers:

| Model | Correction/operator core | Lagrangian transport | U-Net enhancement |
|---|---|---|---|
| FNO | Native Fourier convolution | No | U and IU implemented |
| SNO | SNO convolution | No | U and IU implemented |
| LSNO | SNO convolution | Yes | U and IU implemented |
| LFNO | Native Fourier convolution | Yes | U and IU implemented |

LFNO is the Fourier-core ablation of LSNO. Both models reuse the same transport
predictor, map construction, field sampling, residual convention and surrounding
core architecture. The correction core's spectral layer changes from SNO to
native Fourier convolution. Their input/output contracts stay aligned, including
the reference-grid transfer policy. Report parameter counts and retained bandwidth explicitly,
since equal hidden width does not match them automatically.
Shared transport means shared implementation and configuration; independently
trained models can learn different transport weights and maps.

The U-Net enhancement applies across the model family, including LFNO for a
paired ablation against enhanced LSNO. The branch and hidden updates have one
implementation composed with the selected operator core. Shared code keeps
transport and U-Net behavior aligned across controlled comparisons.

## SNO construction

The SNO spectral layer uses a log-radius shearlet bank and a four-term frequency
basis. The layer has no bank-selection or mixer-selection option. SNO does not
itself warp spatial coordinates.

The selected bank uses integer Fourier frequencies on a periodic grid.
Radial windows are cosine bumps in log2 radius, with a low-frequency plateau
for the first window and a high-frequency plateau for the last. Each
directional radial level has an explicit shear count. Horizontal and vertical
cone interiors are separate; endpoint shear windows join the diagonal seams.
The windows are normalized pointwise so that their squared sum is one.

`build_shearlet_bank(size, shears=None)` returns owned CPU float32 windows,
complex64 basis terms and retained candidate indices. `size=(height,width)`
is explicit; both axes may be odd, even or singleton. Array axes are `(y,x)`
and frequency axes `(ky,kx)`. The default shear counts are `(1,1,2,2,4,4)`
up to 128 on both axes, then `(1,1,2,2,4,4,8)`. An empty schedule gives one
full-band window. Exactly empty windows are removed before computing statistics.
Candidate order is lowpass, then increasing radial level, with horizontal
shears before vertical interiors. Candidate storage is bounded before allocation.

For each window, let \(P_m=\psi_m^2\). The fixed basis terms are

\[
Q_m(\xi)=\left(P_m,\;P_m\delta\ell_m,\;
P_m\delta\theta_m,\;iP_m d_m\right),\qquad
K(\xi)=\sum_m\sum_{b=0}^{3}Q_{m,b}(\xi)M_{m,b}.
\]

Here \(\delta\ell_m\) is centered and scaled log radius,
\(\delta\theta_m\) is a centered and scaled angle modulo \(\pi\), and
\(d_m\) is an odd directional factor aligned with the band. The angular term
is zero for bands classified as isotropic. Each \(M_{m,b}\) is a learned real
input-to-output channel matrix. The convolution applies
\(y=\mathcal F^{-1}[K\mathcal F(x)]\), without learned scale gates or a
spectral-layer bias. Statistics use the stored rFFT points without conjugate
multiplicity weights. Offsets use weighted root-mean-square scaling plus 1e-6;
a doubled-angle mean with magnitude below 0.3 marks an isotropic band. No
conjugate-pair repair is applied. The real inverse FFT averages paired
conjugates on self-conjugate columns, discarding imaginary self-paired values.
Window normalization alone does not establish the enriched multiplier's
correctness; analytical layer tests are required.

`SNOConv2d(in_channels, out_channels, n_modes, *, size, shears=None)` uses
the complete training reference grid at `size`. `n_modes` must equal `size`, including later writes.
Both FFTs use `norm="forward"`. The skip transform is identity on the same
grid. Resizing, truncation, complex spatial data, factorization and precision
changes are rejected. Weight initialization uses the current CPU RNG and
standard deviation `1/(2*in_channels)`. Persistent real/imaginary basis buffers
and configuration metadata support replay; mismatched size or shears fail on
load. Finer-grid evaluation preserves reference basis statistics, retained
bands and parameters. It matches signed integer modes and zeros spectral
output outside `abs(ky)<reference_height/2, kx<reference_width/2`, excluding
reference Nyquist lines on transfer. Same-grid execution is unchanged.
Transfer requires even reference/runtime axes and no coarser runtime axis.
No input or output interpolation is performed; pointwise/residual paths operate
on the supplied grid. Reconstruct the reference configuration for checkpoint
loading, then supply finer-grid tensors to that same model.

`build_sno` fixes this layer in the shared neuralop architecture. It takes
channel counts, hidden width, fixed size, optional shears and layer count,
deriving the full `n_modes` declaration. Each block owns its basis and weights.
The standalone layer supports odd heights; the shared model retains its
even-height guard. CPU float32 is the verified execution target.

## Shearlet-bank visualization

`spectralop.visualization.plot_shearlet_bank(bank, *, size, bands=())` returns
`(figure, axes)`, with `axes` a flat list excluding colorbar axes. The first
panel identifies the strongest squared window at each frequency; the second
shows the raw sum of all squared windows. Each requested original candidate
ID adds one panel
showing that band's squared window, in the supplied order. Candidate IDs from
`bank.band_indices` label the strongest-band colorbar even after empty bands
have been pruned. `bands` is a tuple or list of candidate IDs present in
`bank.band_indices`; requesting an absent candidate is an error.

The plot centers the frequency grid and labels axes in integer cycles per
domain, with horizontal `kx` and vertical `ky`. Complete missing negative
`kx` from the corresponding positive column with simultaneous `ky`
reflection: `P(ky,-kx)=P(-ky,kx)`. Stored DC and Nyquist columns stay as they
are; no real-inverse-FFT projection is applied. An even-width Nyquist column
has the negative frequency label equivalent to its stored positive alias.
`size=(height,width)` is mandatory because the rFFT storage shape cannot
distinguish odd and even original widths.

The strongest-band map discards overlap information. Its white holes indicate
zero coverage, while the raw coverage panel displays zero there and values
above one for excess coverage. The visualizer accepts finite nonnegative
float32 or float64 windows without normalizing them; their summed squared
power must remain finite in float64. A malformed but finite bank can therefore
be inspected. Selected panels show frequency-window powers,
not spatial wavelets, the other basis terms or trained channel multipliers.

Matplotlib is an optional `visualization` extra and is imported lazily.
Install with `python -m pip install 'spectralop[visualization]'`, or use
`'.[visualization]'` from the package directory. The function does not display
or save automatically; callers use `plt.show()` or `figure.savefig(...)` and
close the returned figure when finished. This unit changes no model or
data-generation behavior.

## Periodic transport foundation

`identity_grid(field)`, `periodic_sample(field, grid, mode="bilinear")`,
`compose_displacements(outer, inner)` and `exp_velocity(velocity, steps=7)`
provide the parameter-free transport operations. Fields use BCHW layout;
absolute grids use `(B,H,W,2)` and displacements use `(B,2,H,W)`, both with
components ordered `(x,y)`. The optional `mode` and `steps` arguments are
keyword-only.

The identity grid covers `[-1,1)^2` without duplicating the periodic endpoint:
`x_j=-1+2*j/W`, `y_i=-1+2*i/H`, with `hx=2/W` and `hy=2/H`. Both axes have
period two, independent of resolution. Sampling converts x to pixel index
`((x+1)*W/2) modulo W`, and similarly for y. Sampling is the pullback
`field(grid)`: positive x displacement reads from the right. Domain and
physical time conversions remain explicit caller responsibilities. The
internal `align_corners=True` interpolation setting converts pixel indices
to coordinates of the circularly padded array; it does not define the public
periodic grid.

For displacements `a` and `b`, composition returns `b+a(id+b)`, representing
`(id+a)` applied after `(id+b)`. Periodic bilinear interpolation samples `a`;
displacement values are not wrapped. Stationary-velocity integration starts
with `d=v/2**steps` and repeats `d=d+d(id+d)`. This scaling-and-squaring method
approximates the time-one flow from an initial Euler step. Zero stages return
a copy of `v`. It provides no adaptive error estimate or guaranteed volume
preservation or protection against folded maps.

Final fields support periodic bilinear or bicubic sampling; bicubic uses the
coefficient -0.75 and can overshoot input values. Inputs must be finite float32
or float64 tensors with both spatial axes at least two, matching batch and
spatial dimensions, dtype and device. There is no resizing or broadcasting.
Step counts must be nonnegative Python integers, at most 126 for float32 or
1022 for float64 so the scale remains normal in that dtype. Nonfinite inputs
and overflow fail explicitly. Outputs preserve dtype, device and autograd
without mutating caller storage. CPU is verified; accelerator behavior remains
untested. Gradients are those of the discrete interpolation, including its
nondifferentiable bilinear knots.

### Coordinate convention correction — 2026-12-06

Transport now uses a fixed period of two on both axes. The previous
endpoint-inclusive grid used pixel spacing `2/(W-1)` horizontally and
`2/(H-1)` vertically, giving resolution-dependent periods. The corrected grid
uses spacing `2/W` and `2/H`, so the same displacement describes the same
fraction of the periodic domain at every resolution. Identity construction,
sampling, composition, exponentiation, examples and correctness checks use
this convention together.

Previously stored displacements or velocities require explicit conversion:
multiply x components by `(W-1)/W` and y components by `(H-1)/H`. For an
absolute grid, convert `x_new=(x_old+1)*(W-1)/W-1` and analogously for y.
There is no automatic detection or conversion of old coordinate tensors.

## Stream-function predictor

`StreamFunctionPredictor` consumes a finite float32 BCHW field and returns
velocities shaped `(B,K,2,H,W)`, with components `(x,y)` in period-two coordinate
units. These velocities define an artificial sampling flow rather than an
identified physical PDE velocity. Its keyword-only constructor takes
`in_channels` and defaults to
`hidden_channels=8`, `n_modes=(8,8)`, `n_layers=3`, `n_streams=2`, `sigma=None`
and `scale=20.0`. The predictor does not exponentiate velocities, compose maps,
sample a field, apply a correction or compute losses.

The native FNO `operator` consumes the input field concatenated with four
periodic features. Its automatic raw-grid embedding is disabled. The channel
counts are `in_channels+4` and `n_streams`; the surrounding architecture uses
the shared backbone profile. Mode counts retain neuralop's full-spectrum
meaning, including `m//2+1` bins on the real FFT axis. Width and mode counts do
not by themselves establish matched bandwidth or capacity between operators.

`periodic_coordinates(field)` returns fresh `(B,4,H,W)` features in the order
`sin(2*pi*j/W)`, `cos(2*pi*j/W)`, `sin(2*pi*i/H)`, `cos(2*pi*i/H)`.
Their values depend on grid indices and shape, not the field's values.

`smooth_periodic(field, *, sigma=None)` performs separable Gaussian convolution
with circular padding. Each one-dimensional kernel has radius `ceil(3*sigma)`
and weights proportional to `exp(-offset**2/(2*sigma**2))`, normalized to sum
to one. A zero sigma disables that axis. A scalar gives equal pixel sigmas;
a tuple or list supplies `(sigma_y,sigma_x)`. `None` resolves to `(H/64,W/64)`,
the same standard-deviation parameter `1/32` on both period-two coordinate
axes. Kernel radius must not exceed its axis length. The finite discrete
kernel's measured variance need not equal its Gaussian sigma parameter.
Kernels are computed in float64, then cast to the field dtype for convolution.

After smoothing, a learned scalar amplitude multiplies each stream function.
`stream_velocity(streams)` then returns the periodic centered-difference curl
`(D_y s,-D_x s)`, where

\[
D_xs_{i,j}=\frac W4(s_{i,j+1}-s_{i,j-1}),\qquad
D_ys_{i,j}=\frac H4(s_{i+1,j}-s_{i-1,j}).
\]

The same discrete derivatives give zero divergence up to roundoff because
they commute. Velocity components have zero spatial mean, so this construction
cannot represent constant drift. Constant streams are in the nullspace; the
derivative also vanishes on an even axis's alternating Nyquist mode along that
axis. A discrete curl does not guarantee exact volume preservation or prevent
folding when its velocity is later integrated numerically.

The final FNO projection's weight and bias are initialized to zero. Initial
velocities vanish and their integrated maps would be identity. At this state,
earlier predictor weights, the input and the amplitude scale receive zero
gradients through the velocity path. With a nonzero amplitude scale, a loss
with a nonzero velocity derivative can update the final projection weights.
A constant output bias is a stream gauge and remains invisible to the curl.
The amplitude initialization must be finite in float32 and may be signed or
zero; its value is a learned parameter, not a fixed bound.
At zero amplitude, all velocity-path parameter gradients initially vanish,
so ordinary gradient updates alone cannot make this zero-initialized path learn.

The helper functions accept finite float32 or float64 fields with both spatial
axes at least two. They preserve dtype, device and autograd without mutating
inputs; outputs own their storage. The FNO predictor requires float32, even
height and width at least two. It supports multiple grids satisfying these
rules and the smoothing-radius bound; no cross-resolution accuracy is implied.
CPU is the verified execution target.

The predictor keeps explicit smoothing widths as an immutable tuple or `None`
and stores its constructor architecture and smoothing configuration in extra
checkpoint state. Loading checks that configuration; the learned scale is
saved as a parameter independently of its initial constructor value. Predictor
checkpoints use ordinary PyTorch state and `_extra_state`; no native backend
factory metadata is injected into the nested operator state. Failed loading
is not transactional. Default `None` smoothing resolves from the current grid.
No implicit seeding occurs during construction.

## Lagrangian composition

`spectralop.models.build_lsno` and `build_lfno` implement

\[
v_k=\nabla^\perp s_k,\qquad
\phi=\exp(v_1)\circ\cdots\circ\exp(v_K),\qquad
z=x\circ\phi,\qquad
\widehat y=Rz+C(z,p).
\]

Both public builders take explicit `in_channels`, `out_channels`,
`hidden_channels`, fixed `size` and `residual_channels`. Each returns a PyTorch
module with `.predictor`, `.core`, `.size`, `.steps` and `.residual_channels`.
The `.predictor` is a `StreamFunctionPredictor`; the `.core` is the shared
neuralop backbone with SNO convolution for LSNO or native `SpectralConv` for
LFNO. Both cores include lifting, operator blocks and projection. A spectral
layer is only the core's frequency-mixing component.

Each predicted velocity is exponentiated by scaling and squaring, with seven
stages by default. Maps compose as written, with the rightmost map applied
first. Composition uses bilinear interpolation of displacements. The final
map samples the original scientific field once with bicubic interpolation;
every input channel shares that map. The four periodic features `p` describe
the fixed output grid and are appended after warping. Automatic raw-grid
coordinates are disabled in both the predictor and correction core.

`residual_channels` is a required tuple or list of exactly `out_channels`
Python indices into the input channels, or explicit `None`. The indices define
`R` in their supplied order, with repeats allowed. `None` disables the residual.
The model makes no assumptions about channel meaning or packed time history.
The core consumes `in_channels+4` channels and returns `out_channels`.

Both cores default to `n_layers=4`. LSNO accepts `shears`, using its grid's
default shear schedule when omitted. LFNO instead requires a two-item
`n_modes` tuple or list of positive Python integers for its Fourier correction.
Predictor settings use explicit names: `predictor_hidden_channels=8`,
`predictor_n_modes=(8,8)`, `predictor_n_layers=3`, `n_streams=2`, `sigma=None`
and `scale=20.0`. `steps=7` is a dimensionless integration-stage count and must
be a Python integer from zero to 126. Predictor mode counts retain the native
full-spectrum convention. The fixed SNO core uses its complete grid rather
than a separate mode budget. LFNO's correction `n_modes` also follows the
native full-spectrum convention, with `m//2+1` bins on the final real-FFT axis
and clipping to the available grid. Its correction bandwidth is independent
of `predictor_n_modes`. The Fourier core retains the same reference-grid transfer
guard as LSNO while using native Fourier mode counts. Explicit transport sigma
is measured in reference pixels and scales by runtime/reference axis length;
omitted sigma remains `(H/64,W/64)`. Both preserve physical smoothing width.

Predictor and correction final projections both start at zero. Initially the
sampling map is identity and the correction vanishes; a residual-enabled
model returns the selected input channels up to interpolation roundoff.
With no residual, the initial prediction is exactly zero. The correction's
final projection can learn before its earlier weights receive gradients.
The predictor's final projection can also learn immediately through a
nonconstant residual path with nonzero amplitude. With no residual, the zero
correction projection initially blocks gradients into the predictor. Actual
gradients still depend on the input and loss; initialization does not ensure
that a particular loss can train a parameter.

`model(x)` returns the prediction. `model(x, return_aux=True)` also returns a
dictionary containing `velocities` `(B,K,2,H,W)`, `displacement` `(B,2,H,W)`,
`grid` `(B,H,W,2)`, `warped` `(B,in_channels,H,W)` and `correction`
`(B,out_channels,H,W)`. These tensors retain autograd; no loss, regularization
weight or pretraining schedule is part of forward.

Inputs must be finite float32 BCHW tensors on the configured reference or a supported finer grid, with
the declared input-channel count, even height and width at least two. CPU
float32 is verified; accelerator behavior and mixed precision are not.
Construction uses the current PyTorch RNG without setting a seed and copies
caller configuration lists. Ordinary PyTorch checkpoint state records
residual indices, integration stages and core architecture, including whether
the core is SNO or FNO. LFNO stores its original declared correction `n_modes`
and rejects a different declaration even when the last-axis retained bin count
is equal. Nested predictor and SNO state also validate their configuration.
Nested operators omit native
factory metadata, permitting `weights_only=True` deserialization. The learned
amplitude is restored as a parameter. Reconstruct the same configuration
before loading; loading failures are not transactional.

Transport maps and spatial resampling make this composition Lagrangian. SNO
also operates independently on an unwarped grid. A stream-function
velocity has zero discrete divergence under consistent difference formulas;
numerical interpolation and map integration do not guarantee exact area
preservation, invertibility or absence of map folds. Bicubic sampling can
overshoot. Adding a gradient potential or constant drift would change the
warp model and must be explicit.

The shared assembly has one implementation of prediction, map composition,
sampling, residual selection and diagnostics. Both builders zero the final
correction projection. Native Fourier layers replace only the SNO correction
layers in LFNO; they do not replace the stream-function parameterization.
U-Net enhancement acts on those correction blocks. Alignment losses,
regularization and pretraining remain training responsibilities.

## U-Net enhanced models

`spectralop.models.with_unet` adds a residual U-Net branch to FNO, SNO, LSNO or
LFNO. It returns an independent deep copy of the supplied model, preserving
the source's lifting, projection, spectral layers and pointwise maps. In
Lagrangian models only the correction core is enhanced; the predictor,
integration, map composition, single field warp and explicit output residual
retain their implementation. Parameters and buffers do not share storage
with the source. The copy preserves training/evaluation mode. Construct an
optimizer after conversion so it owns the copied and newly created parameters.

The public API is
`with_unet(model, *, variant="u", unet_channels=None, unet_levels=2,
iterations=None, delta=None)`. It replaces the hidden normalization and channel
MLP with one of these updates:

\[
\begin{aligned}
\mathrm{U}:\quad &v_{j+1}=\operatorname{GELU}
  \bigl(W_jv_j+K_jv_j+U_j(v_j-K_jv_j)\bigr),\\
\mathrm{IU}:\quad &v_{j+1}=v_j+\delta\operatorname{GELU}
  \bigl(Wv_j+Kv_j+U(v_j-Kv_j)\bigr).
\end{aligned}
\]

These follow equations 10–14 of the
[IU-FNO paper](https://arxiv.org/html/2305.10215). U has independent `K`, `W`
and `U` for every source block; `iterations` and `delta` are rejected. IU
requires a source spectral/correction core with exactly `n_layers=1`, a positive
Python integer `iterations` and an optional positive finite float32 `delta`.
Transport predictor depth remains unchanged. The default
`delta=1/iterations` uses one unit of feature evolution. All iterations share
the complete `K`, `W` and `U`, so the learned parameter count is independent
of the recurrence count. The update is evaluated explicitly without an
implicit equation solver. This feature evolution is separate from physical
PDE time and from the Lagrangian map integration. The residual `v-K(v)` is
not guaranteed to be high-pass: a learned `K` need not be a low-pass projection.

`UNet2d(channels, *, hidden_channels=None, levels=2)` supplies the reusable
2D branch. Channel counts and levels are positive Python integers. A missing
base width uses `channels`; `with_unet` instead resolves its branch width from
the operator hidden width when `unet_channels=None`. For level index `j`,
encoder width is `base_width*2**j`, with `base_width*2**levels` at the bottleneck.
Each encoder, bottleneck and decoder stage uses two circularly padded 3x3
convolutions with GELU after each. Before 2x2 average pooling, a single circular
row or column is appended at the bottom or right when that axis is odd.
Nearest-neighbor upsampling by two is cropped to the encoder skip shape,
concatenated with that skip and followed by the decoder convolutions. A final
1x1 convolution restores the input channel count. Output shape equals input
shape, including odd rectangular grids.

The branch accepts finite float32 BCHW tensors with both spatial dimensions
at least `2**levels`. Enhanced models retain their even-height, channel and
reference-grid transfer guards and additionally enforce this U-Net size bound. CPU float32
is verified. The periodic 2D convolution, pooling, upsampling, widths and skip
details are explicit implementation choices, not details prescribed by the
paper's update equations. Its published experiments concern 3D turbulence.
Using these updates with SNO or Lagrangian transport is an extension; numerical
tests do not establish improved accuracy, stability or performance.

New U-Net parameters use the current PyTorch RNG without reseeding it.
Enhancement preserves the Lagrangian correction's zero final projection, so
a freshly initialized model still returns its selected residual channels or
zero with the residual disabled. Standalone FNO/SNO outputs usually change
because their hidden computation changes. Already enhanced models are
rejected to avoid ambiguous repeated conversion.

Rebuild the same source model and apply the same enhancement before loading
a checkpoint. Extra state validates enhancement settings, alongside the
model's existing configuration checks. Standalone FNO/SNO state retains
native factory metadata, requiring trusted `weights_only=False`
deserialization and a dictionary copy when calling native `load_state_dict`.
Lagrangian state supports `weights_only=True`. The native factory metadata
does not by itself reconstruct enhanced blocks. Loading failures are not
transactional. Training loss and optimizer behavior belong to the optional
training adapter; learning-rate schedules remain caller-controlled.

## Module boundaries and supervised training

`models` constructs complete operators. `layers` supplies the shearlet bank,
spectral convolution, periodic transport and local U-Net without importing
complete models. `training` imports Lightning only when the adapter is requested.
`visualization` imports Matplotlib only when rendering. Shared integer and finite-number
validation lives in the neutral `spectralop/utils.py` module. Numerical implementations have
one canonical home and distinct filenames across subpackages. The reusable SNO
convolution and local U-Net live in `layers/sno_convolution.py` and
`layers/local_unet.py`; the model builder and enhancement live in `models/sno.py`
and `models/unet.py`. Only the standard `__init__.py` package markers repeat.
Before the first stable release, API changes update callers, tests and
documentation directly; no compatibility wrappers or legacy import paths are
retained. Backward compatibility for development checkpoints that reference
removed Python module paths is not guaranteed. Future data and evaluation
modules will be introduced with actual tested behavior.

`OperatorModule(model, loss="mse", optimizer={"name": "adamw", "lr": 1e-3, "weight_decay": 0.0})` trains
the supplied model object directly. Batches are explicit finite float32 BCHW
input/target pairs; predictions must match targets exactly. MSE and MAE use mean
reduction. The Python objective and adapter also accept `loss="relative_l2"`:
each example contributes its error norm divided by its target norm over all
channels and spatial entries, then those ratios are averaged. Zero-norm targets
raise an error, even at exact zero agreement; no epsilon or example skipping is
used. Subtraction and norms use float64 internally and return a finite float32
scalar. Exact nonzero agreement has a zero subgradient. This does not guarantee
representable gradients for extremely small target norms. JSON configuration
and automatic loss-plot labels also support relative L2.

`OperatorModule` also accepts `alignment_weight=0.0` and `velocity_weight=0.0`.
Positive coefficients require LSNO/LFNO, including U/IU variants. Alignment
uses the selected supervised loss on `aux["warped"][:, model.residual_channels]`
and targets, requiring an explicit residual mapping. Velocity regularization
is the sum over streams of mean squared velocity components across batch and
space: no mean over streams, physical grid factor or extra one-half factor.
Its units are normalized map coordinates. Both terms preserve predictor gradients;
zero coefficients skip their computation and preserve the supervised objective.

The total is task + alignment_weight*alignment + velocity_weight*velocity.
Velocity reduction and weighted addition use float64 internally and return
finite float32. Both stages log raw `task_loss`, `alignment_loss` and
`velocity_penalty` alongside total `loss`, with `train_`/`val_` prefixes and
sample-weighted distributed epoch means. Disabled components log zero. Validation
selection/scheduling on `val_loss` observes the same weighted total. Coefficients
are checkpointed; changed or missing values are rejected on replay. JSON
configuration now resolves omitted coefficients to 0.2 and 0.001 for LSNO/LFNO
(including U/IU), or zero for FNO/SNO. Explicit values override each independently;
positive non-Lagrangian coefficients and missing alignment mappings fail during
parsing. The direct Python adapter keeps its zero defaults. Resolved coefficients
are passed to training and recorded in saved configuration and checkpoints.
The benchmark resolves them per model and already derives latest-frame residual
indices. Automatic plots still name the base MSE/MAE despite plotting the total;
label correction and separate component plots remain pending. Model inference
and scientific data handling are unchanged.

`OperatorModule.rollout_objective(inputs, targets, checkpoint_steps=True)`
evaluates an explicit future sequence. Inputs are finite float32
`(B,history*C,X,Y)` and targets are finite float32 `(B,horizon,C,X,Y)`. Batch,
grid and device must agree; packed input channels must be a multiple of target
channels. The complete batch is validated before forward. Each step drops the
oldest C input channels and appends the prediction, preserving history length.
Targets never enter the evolving history and predictions retain their graphs.

The return value is `(predictions, terms)`: predictions retain the target-time
axis, and terms contains the summed `loss`, `task_loss`, `alignment_loss` and
`velocity_penalty`. The existing per-step weighted total and raw component
reductions are shared with ordinary one-step training. All terms sum over time
using float64 accumulation and checked float32 outputs. The optional mean
reduction divides before conversion, avoiding overflow of a temporary sum when
the requested mean is representable. Relative L2 normalizes
each example at each frame, not over the whole trajectory. Divide logged sums
by horizon for per-step means. This method performs no backward, optimization,
model-mode change or logging; the caller chooses when to backpropagate.

Optional nonreentrant activation checkpointing recomputes each step's prediction
and loss terms during backward with PyTorch RNG preservation. Inputs need not
require gradients for model parameters to learn. Custom model forwards must
not mutate inputs or persistent state during recomputation; disable checkpointing
for such models. In no-grad contexts, calls run without checkpointing. Full
gradient flow is retained, with no teacher forcing or truncated gradients.
Fold separation belongs to sequence construction, not this tensor-level method.
`training.mode="rollout"` enables this objective in Lightning with a required
positive `training.horizon` and boolean `checkpoint_steps` (default true).
One-step mode remains the default and rejects an unused horizon. Configuration
rejects history+horizon exceeding a declared generated T before simulation.
Loaded records are checked independently. Training metrics retain temporal sums
and add explicit `*_per_step` means; all settings persist in JSON and checkpoints.
`validation_mode="rollout"` and an explicit `validation_horizon` select one
initial-history sequence per validation trajectory independently of training.
Prediction feedback uses no future observations and records no gradient graph.
The per-step mean of the configured weighted objective is `val_loss`, also
logged as `val_rollout_loss`; raw task, alignment and velocity metrics are
time means. Epoch means weight trajectory samples and synchronize across ranks.
Best-checkpoint selection, early stopping and plateau scheduling all read this
`val_loss`. Settings persist in JSON and checkpoints; continuation rejects a
different validation mode or horizon. Explicit one-step validation remains
available, and is the default for standalone API callers. Transport
pretraining temporarily selects train-only one-step windows, then restores the
joint data mode even if its fit raises. Metadata records each role's sample unit,
input/target shape and axes, frame indices, physical times and saved identities.
The input axis declaration is named `input_tensor_axes`. Role target axes include
time only for rollout. Loss plots explicitly distinguish the training temporal
sum from the validation temporal mean. Automatic pipeline resume is not provided.

A nested optimizer object chooses Adam or AdamW, each with a finite nonnegative
weight_decay and a saved decay_policy. Adam uses coupled L2 regularization in
its moments; AdamW applies decoupled weight decay. Policy `all` applies decay to
every trainable parameter. Policy `selective` exempts biases, normalization and
scalar/vector parameters. Adam defaults to `all`; AdamW defaults to `selective`.
Zero decay disables regularization. Frozen parameters are omitted and each
shared trainable parameter appears once. Resume rejects a changed decay policy.
Optional step scheduling multiplies learning rates by `gamma`
(default 0.5) after every explicitly configured positive `step_size` joint
epochs. It runs once per epoch, requires no validation metric and does not
rescale its interval when the epoch budget changes. The 500-epoch campaign
uses `step_size=100` and `gamma=0.5`. Plateau scheduling remains available;
it monitors validation loss and checkpoint resume applies a saved pending
observation exactly once. Step scheduling restores its saved counter and
learning rates without that observation replay. Each unique trainable
parameter appears once. The Trainer owns devices, distributed execution, clipping,
accumulation, checkpoint I/O and logging. Precision is restricted to 32-true.

The optional training dependencies include Datum 0.1.0.dev0, Lightning >=2.6,<3 and PyTorch >=2.10;
the latter includes native complex-parameter DDP support. Fourier weights retain
their native complex layout. Tests cover CPU fits and two-process Gloo updates
for FNO, SNO, LSNO, LFNO, U-FNO and IU-LSNO. GPU/NCCL behavior is unverified.
All ranks must use the same Lightning sampling seed. Standard distributed
sampling provides equal local training workloads; unequal custom-rank batches
are not supported by this adapter's gradient-averaging contract.

Epoch metrics are batch-size-weighted means over visited examples. Distributed
sampler padding may repeat examples. Exact evaluation over each held-out record
once needs an explicit evaluation sampler; use one validation device meanwhile.
A version-1 checkpoint configuration snapshot rejects changes to loss and nested
optimizer/scheduler settings, including overrides passed to load_from_checkpoint.
Checkpoint loading requires a rebuilt architecture; full resume also restores
optimizer state and progress. Seeds, data provenance and stochastic-loader state
are not inferred or promised to replay exactly.

## Transport-only pretraining

Configured LSNO and LFNO runs, including U/IU variants, begin with a train-only
transport stage. FNO/SNO default to zero pretraining epochs. The configuration
accepts `pretraining.epochs`; omission resolves to `max(1, max_epochs // 10)`
for Lagrangian models, and explicit zero disables the stage. Positive budgets
require an explicit residual channel mapping. History defaults to ten in both
JSON configuration and the public pairing API; other positive lengths remain
supported. The supplied benchmark uses history ten.

Select the saved fold's train membership before constructing windows. For a
trajectory of T frames and history H, every start s=0,...,T-H-1 supplies

\[
X_s=[u_s,\ldots,u_{s+H-1}],\qquad y_s=u_{s+H}.
\]

Shuffle these observed windows each epoch. A 50-frame trajectory supplies 40
pairs at H=10, or 20,480 unique pairs from 512 training trajectories. The predictor
reads the entire history; the benchmark's residual mapping selects only the
latest frame for supervision. No window crosses a trajectory or role boundary.
Validation/test supply no optimization samples, gradients, normalization fit or
checkpoint-selection scores during this stage. Loading still verifies saved
arrays and identities in the complete scientific preparation.

The reusable `model.transport(x)` operation computes the existing learned map
and returns selected warped channels plus transport diagnostics. Both full
forward and transport-only forward share the same composition and sampling
implementation. The correction core is bypassed, with its trainability flags
frozen during the distributed stage and restored afterwards. Its parameters and
buffers stay unchanged.

\[
L_{\mathrm{pre}}=\ell(u_{s+H-1}\circ\phi(X_s),y_s)
 +\lambda_v\sum_k\operatorname{mean}_{b,c,x,y}(v_{b,k,c,x,y}^{2}).
\]

The field coefficient is one, independently of the joint alignment coefficient.
The field objective and velocity coefficient come from the training settings;
the configured velocity default is 0.001. Stream penalties are summed, with
components, batch and spatial entries averaged within each stream. A zero
velocity weight skips that term and logs zero. All history frames condition the
map; they are not separate prediction horizons or supervision targets.

The first stage uses Adam on predictor parameters only, at the configured joint
learning rate, with zero decay, no scheduler, no clipping and no accumulation.
It has a fixed epoch budget without validation or early stopping. The joint
stage starts a fresh configured optimizer and scheduler on the retained weights.
The joint scheduler starts at joint epoch one, so the transport stage does not
advance its epoch counter or reduce its starting learning rate.
Fifty pretraining epochs followed by 500 joint epochs are 550 requested epochs;
early stopping can shorten only the joint stage. Both stages use the configured
devices and launcher, with fresh Lightning strategy instances. They reuse one
successfully prepared datamodule instance, but construct pairs for their own
roles. New runs still refuse existing output artifacts.

`pretraining/` contains run metadata, train-pair lineage, a CSV with total,
alignment and velocity terms, a train-only loss plot, the last checkpoint and a
completion result with its epoch/step budget. Checkpoints identify the stage and
save the predictor optimizer state alongside the complete model state. A
pretraining adapter checkpoint rejects a changed loss, learning rate or velocity
coefficient. Joint metrics/checkpoints keep their existing locations, and the
final result points to the completed pretraining result.

The runner does not automatically resume an interrupted experiment or cross a
stage boundary on restart. Full pipeline resume, explicit RNG replay and elapsed
time accounting remain future work; saved optimizer/model state alone is not a
claim of exact stochastic replay.

Correctness coverage includes train-only pair lineage and all starts, core
bypass, unchanged core state, predictor updates, field coefficient one, raw loss
logging, zero-epoch skip, fresh joint optimizer counters, stage artifact
separation, preparation reuse and two-process stage transitions. Each executable
test documents its concrete inputs, expected result and reason.

## Configured experiments

The training implementation uses focused configuration, devices, trajectory data,
objective, optimizers, callbacks, Lightning module and runner files. Configuration
parsing has one function per section. Trajectory pairing separates membership checks, field validation,
physical descriptions, lineage and per-sample copies. Runtime metadata collection is separate
from artifact writing. The runner composes these operations with a short fit
sequence. The training API uses a nested optimizer object; no older module paths
or flat optimizer-argument wrappers are retained.

`training.runner.run_training(config_path)` executes one fresh run from JSON.
`training.configuration.load_experiment_config(path)` checks the schema and resolves paths relative to
the configuration file without generating data or constructing a model.
Unknown settings, duplicate keys and nonfinite numbers are errors. Model settings
use the public FNO/SNO/LSNO/LFNO builders directly; optional U/IU settings use
`with_unet`. The first format is JSON, with schema version 1.

Each single-run experiment folder is also a complete Datum preparation. An explicit
generated-source and split request writes its arrays and fold CSVs directly
inside the new output_dir. An optional data.path imports an existing preparation
with independent copies of data/, preparation.json, split.csv and folds.csv;
unrelated source artifacts are excluded. Without data.path, generation targets
the experiment itself. A missing source plus a generation request also targets
the experiment, leaving the missing source path untouched.
When generation settings are present, their saved source and split requests
must match exactly, including JSON value types; execution worker counts may
differ. Missing files, corruption and mismatches fail without regenerating or
overwriting the preparation. Generation runs once on global rank zero through
Lightning's preparation hook before every rank loads the experiment's own data.
Imports are verified before and after copying. Distinct import and experiment
directories cannot be nested; the experiment path must be new.

The selected saved fold is authoritative. `data.history` counts input frames
and defaults to ten. In one-step mode, each TCXY trajectory of T frames
contributes T − history next-frame samples, sliding by one frame. History one gives frame-to-frame
training. Larger histories flatten time then channel into `history * C` input
channels, with C target channels. Each record is sliced independently after
membership selection. Whole scientific groups retain their saved roles.

`training.trajectory_pairs.trajectory_pairs` constructs train/validation by
default; test pairs require an explicit role request. Catalog identities and
groups must match the saved fold. Each sample exposes record/group IDs, frame
indices and physical times through `sample_info`. Target values never enter
that sample's input; their reuse in later windows within the same role is
expected. Returned tensors have independent writable storage.

`training.trajectory_pairs.trajectory_rollout` constructs one sequence per
selected record, always beginning at frame zero. It requires an explicit
positive integer `horizon`, defaults to `history=10`, and selects only train
unless roles are explicitly supplied. Inputs pack frames `[0:history]` into
`(history*C,X,Y)`; targets retain frames `[history:history+horizon]` in
`(horizon,C,X,Y)`. A record must contain that many frames; no padding, joining,
additional window origins or random sampling occurs. Longer records are allowed.
The description records `horizon` and `target_shape`. `sample_info` records each
record/group identity and all input/target indices and physical times.

Both APIs validate all fold roles and catalog identities before reading any
fields. Unselected fields are not accessed by the slicer. Related fragments
within one role remain separate records, and future targets never enter their
own initial history. Undeclared ancestry and content duplicates under unrelated
identities remain undetectable. Rollout mode uses the sequence API for joint
training; train-only transport pretraining, validation and validation-loss
checkpoint selection continue to use one-step windows.

Channel names, units and spatial grids must agree. Each trajectory has a
uniform observation interval shared across selected records (relative tolerance
1e-10, zero absolute tolerance); no time-step conditioning is implied. Absolute
start times and trajectory lengths may differ. Too-short trajectories raise an
error. Each selected trajectory is copied once to finite float32; windows are
copied on access, without normalization or spatial transposition. The raw
preparation still loads eagerly on every rank, including test integrity checks.
Model input channels equal history times field channels; output channels equal
field channels. LSNO/LFNO residual channel mappings remain explicit.

The runner supports CPU or GPU execution with explicit node and per-node device
counts. GPU selection also accepts visible indices or all visible GPUs. DDP
is selected for more than one total worker. Automatic environment discovery
supports native launchers such as torchrun and Slurm; `lightning_launcher: true`
explicitly selects LightningEnvironment when inherited scheduler variables
should not control worker discovery. External counts and rank assignments must
agree with the configuration before generation. The runner inherits network and
thread environment settings, and remote processes must be launched externally
with shared paths. Tests cover real local launches and simulated node ranks;
physical multi-host networking, Slurm allocations and GPU execution remain unverified.

Training uses 32-true precision, Adam/AdamW, optional step or plateau scheduling, MSE/MAE/relative L2,
accumulation, gradient clipping and optional validation-loss early stopping.
Lightning may pad training or validation samples to balance ranks; repeated
samples contribute to the reported mean. The supplied sixteen validation
trajectories divide evenly across eight ranks. Generation, splitting
and training use separate seeds. Seeds do not guarantee deterministic CUDA
interpolation gradients or replay across environments.

Each new run owns its complete trajectories, scientific provenance and fold CSVs,
and saves resolved configuration, data identity, role memberships,
per-pair frame indices and physical times, dependency versions, resolved distributed layout and a
fixed list of rank-zero launch variables, CSV losses, their PNG plot, the best and last
checkpoints, and a completion summary. The portable configuration uses relative
paths, while request.json records the original resolved request. Moving the
complete folder preserves its data, model configuration and checkpoint lookup.
Global rank zero plots the actual CSV observations after fitting; no smoothing
or loss recomputation is applied. It also restores the best validation checkpoint
and renders one deterministic training and validation sample: the earliest window
of the smallest record ID in each role. Each physical channel has a PNG comparing
truth, predictions and signed errors at the first, middle and last forecast,
plus a GIF of every forecast frame. One-step samples have one forecast; rollout
samples use the role's configured horizon with predicted-frame feedback.
The existing role datasets supply values and original frame/time labels; no test
fields are read. These examples neither update weights nor change checkpoint
selection and are omitted during transport-only pretraining.
The completion summary records selected identities, frame/time lists, checkpoint
and relative media paths under prediction_plots. Standalone and benchmark fits
share this completion step; existing completed fits are not backfilled.
The training extra includes Matplotlib. result.json is written only after all
loss and prediction plots succeed.
Existing outputs are refused; incomplete
outputs remain available for diagnosis. The data identity records metadata
checksums and the preparation digest, not a source-code revision.

Resolved architecture persistence is implemented in the training callbacks.
Each standalone or benchmark fit saves `architecture.json` and embeds the same
report under `resolved_architecture` in its checkpoints. The report reads actual
core and predictor modules after U/IU conversion, including widths, activation,
normalization, coordinates, spectral support, shear schedule, transport settings
and backend versions. Constructor initialization policies are explicitly separate
from learned weights. Real-scalar parameter counts deduplicate shared weights,
count complex entries twice and distinguish total capacity from current
trainability. Fixed buffers are counted separately in bytes.

Transport pretraining saves its own report with the correction core frozen;
joint reporting observes restored trainability. Reporting neither executes the
model nor consumes RNG. Only global rank zero publishes JSON; existing artifacts
are refused. Configuration remains the reconstruction source. These inspection
reports do not add a new checkpoint compatibility guard, infer a source revision,
or backfill existing experiments.

Next units may add normalization fitted only on training members,
config-driven checkpoint resume and a tracking interface such as MLflow.
The benchmark schedules all folds, and a separate evaluation command restores
finished checkpoints for held-out forecasts.

## Generated-problem benchmark

`training.benchmark` composes the existing generation, pairing, models and
Lightning training APIs into a configured campaign. `expand_benchmark` resolves
the matrix without writes or hardware probing. `prepare_benchmark` prepares
each case once and publishes portable per-fit configurations. The coordinator
starts sequential fresh worker processes, so a Lightning worker executes one
fit rather than replaying the campaign. Its shared-data adapter reuses the
ordinary trajectory validation, saved-role selection, history packing and
loaders.

The supplied configuration contains 15 cases: isotropic and anisotropic
diffusion; isotropic and anisotropic waves; Fourier, bent-ridge and anisotropic
ridge advection; inviscid and viscous Burgers; sheared stripes; Navier–Stokes
vorticity; Euler vortex patches; polygonal shocks; spiral shocks; and decaying
turbulence. Four model families, history 10, rollout horizon 30 and four group
K-fold splits produce 16 fits per case and 240 fits in total. Each case saves 1,024 float32 trajectories
at T=50, dt=0.01 and temporal stride=1, covering times 0.00 through 0.49.
The source grid is N=128 with spatial strides train2/val1/test1, except the two
ridge recipes, which require N=256 and explicitly use train4/val2/test2.
All cases therefore train at 64×64 and validate/test at 128×128. Point sampling
occurs after whole-trajectory role selection and also strides coordinates.
It is not a separate low-resolution PDE solve or an antialias filter.
Four seeded partitions of 256 whole-trajectory groups define the folds. Fold i
tests partition i, validates (i+1)%4 and trains on the other two, giving 512/256/256
train/validation/test trajectories per fold. Each trajectory is tested once,
validated once and trained on twice across the campaign. All frames stay within
their trajectory's role for each fit. Joint training uses 512 sequence samples; validation has
256 initial-history sequences with horizon 30. Test evaluation defaults explicitly
to first forecast frame 10 and horizon 30, independently of discovered fits or
saved validation settings. All three stages target frames 10–39. Optional
transport pretraining has 20,480 train windows, all at 64×64.
The task and alignment losses explicitly use relative L2, including transport
pretraining. Velocity regularization retains its squared-velocity reduction.

The evaluation API accepts `first_forecast_frame=10` and `horizon=30`; the CLI
exposes `--first-forecast-frame` and `--horizon`. History ten reads frames 0–9;
history one reads frame 9. Both forecast the same targets regardless of which
other fits have completed. An origin before a model's required history or an
interval extending beyond any scored or illustrated trajectory is rejected
before model inference. Each metric row records the actual saved physical time,
and summaries and comparison metadata retain the origin and horizon. At dt=0.01,
targets span times 0.10–0.39. Fifty frames are saved; transport pretraining uses
all forty history-ten next-frame windows per training trajectory.

Each case root under `runs/all-problems-rollout-kfold-64-to-128/` owns `data/`,
`preparation.json`, `split.csv` and `folds.csv`. Its 16 fits live under
`runs/<model>-history-<H>-fold-<i>` with independent settings, checkpoints, CSV metrics,
loss plots and completion summaries. Scientific arrays are shared within a
case. Model channels are derived from the declared field channels and history;
LSNO/LFNO use the newest frame for their residual. A history-ten wave input has
20 channels, a two-channel output frame and residual indices `[18, 19]`.

Published run configurations use `output_dir: "."` and `data.path: "../.."`;
reload them through benchmark `--worker`, not the standalone runner. Moving
the complete case preserves these paths. Existing preparations must pass
integrity checks and match the requested source and split. Existing run
settings must match exactly. A started fit cannot be resumed or overwritten;
unstarted workers may be launched explicitly, or a new root chosen. The supplied
root separates this campaign from earlier holdout runs; saved holdout settings
and memberships are never rewritten to match a new split policy.

With eight ranks, the 512 joint-training sequences give sixteen global batches and
optimizer updates per epoch at accumulation one. Validation divides into 32
trajectories per rank in eight batches without padding. The shared loader size gives transport
pretraining 640 optimizer updates per epoch. These different update counts must
be considered when comparing epoch budgets. Sequential predicted feedback and
checkpoint recomputation mean fewer updates do not imply lower wall time; GPU
memory, throughput and learning performance require direct measurement.

The example uses up to 500 joint epochs with early-stopping patience 150, eight GPUs,
per-rank batch size four, hidden width 16,
four correction layers, AdamW at learning rate 0.001 with selective weight decay 0.0001,
and four generation workers. FNO/LFNO correction cores use 32 × 32 modes;
SNO/LSNO use the full-grid bank with the same explicit
`shears: [1, 1, 2, 2, 4, 4, 8]` directional schedule. This fixed bank setting
is separate from the Lagrangian transport predictor's Fourier modes.
Neither bandwidth nor parameter count is
matched automatically. Internal `max_step` limits are separate from saved
observation intervals and do not establish numerical convergence.

StepLR halves the joint learning rate after every 100 completed joint epochs,
preserving five learning-rate blocks across the full budget. Validation runs
once per joint epoch, so patience 150 allows the first reduction before early
stopping can end a stalled run. Scheduler reductions do not reset patience.

LSNO/LFNO additionally use fifty transport-only epochs on training windows,
with the same history and learning rate, predictor-only Adam and zero decay.
FNO/SNO skip this stage. Pretraining uses no validation selection or early stop.

History ten initializes a 30-frame forecast on each of 256 validation trajectories.
With eight ranks, each rank receives 32 trajectories without sampler padding.
A single-node coordinator can select one case with
`--case-index "$SLURM_ARRAY_TASK_ID"`. All tasks share the configured
`output_dir`, with separate case directories immediately below it.
The first two indices select turbulence and Fourier Navier–Stokes, followed
by Euler vortex patches, the four Burgers cases and sheared stripes.
To distribute a single fit across nodes, use `--prepare-only` followed by an
external `--worker` launch with matching node and device counts. The full 64-to-128 campaign,
GPU execution and physical multi-node launches remain unverified. Raw fields
alone require approximately 71.875 GiB, with additional artifacts and eager
per-rank memory use.

Saved data metadata distinguishes source geometry from each role's sampled
description and stride. Model dimensions are checked against the training
view; validation and test retain their own grid. Architecture reports and
inspection manifests record these grids. Evaluation loads the original
reference-grid checkpoint and evaluates directly on the configured test view.
Validation-score ranking requires equal validation grids, objectives and
forecast intervals; comparison figures require a common test sampling policy.

The benchmark runs the case/model/history matrix over every group K-fold
partition and also supports single-holdout campaigns. Automatic resume or completed-run skipping,
normalization and external tracking remain
future work. The ordinary single-run runner retains its independent-data
layout and optional U-Net settings; the benchmark example covers the four
base model families.

## Correctness evidence

The shared backbone requires independent checks of native-backend equivalence,
architecture settings, shape and channel contracts, constructor validation,
mode-list ownership, replacement-factory behavior, gradients, checkpoint replay
and installed-package imports. Unsupported dtype and grid cases must fail
clearly. Test results must distinguish CPU evidence from untested devices.

The FNO builder requires native Fourier layers, its declared default depth,
exact native predictions and gradients, native RNG consumption, checkpoint
compatibility, rejection of architecture overrides, and imports from installed
wheels and source rebuilds. Exhaustive shared validation and analytical Fourier
checks stay in the backbone and backend suites rather than being duplicated.

The bank requires analytical frequency landmarks and its declared normalization,
including DC, Nyquist, cone seams and empty bands. The convolution requires
single-mode analytical answers, independent channel-mixing checks, each SNO
basis term, gradients and neuralop integration. A second implementation of the
same formula alone is insufficient evidence.

Visualization checks require independently known plotted values and positions,
simultaneous negative-frequency reflection, preserved DC/Nyquist columns,
original candidate labels after pruning, requested band selection and raw
coverage that exposes gaps and values above one. Figure ownership and optional
dependency loading must remain explicit; plotting must not modify bank data.

Transport requires identity sampling, signed integer shifts, periodic seam
crossings, constant-field preservation, noncommuting map-composition examples,
zero and constant velocity exponentiation, gradients, and caller-input
preservation. Smooth fractional translations need a grid-refinement check.
Predictor checks require analytical periodic coordinate values, normalized
Gaussian kernels and their smoothing response, independent centered-curl
answers, zero divergence and mean constraints, nullspace cases, initial zero
velocities, gradient behavior, native FNO integration, input preservation and
checkpoint configuration replay. A constant stream must not create a velocity,
and a nonzero learned predictor must be tested in addition to its zero state.
LSNO composition checks require the declared noncommuting map order, one
channel-consistent field warp, fixed output-grid coordinate features, explicit
residual selection, initialization, gradients and checkpoint replay. LFNO
checks require native Fourier correction layers and their declared mode budget,
explicit differentiation from predictor modes, unchanged shared transport,
and checkpoint rejection of incompatible core or mode declarations.
LSNO/LFNO ablation checks with identical transport parameters verify that
changing the core leaves the transport path and residual convention unchanged.
U-Net tests exercise each model family, residual-branch input, both update
equations, periodic pooling and skip shapes, source ownership, gradients,
checkpoint replay and declared independent or recurrent parameter sharing. Every
test documents its concrete input, operation, expected result and scientific
or software reason.
