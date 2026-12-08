# Spectralop

Reusable spectral layers and neural-operator composition using `neuralop`.
The package provides 2D FNO, SNO, LSNO and LFNO model builders, a shared neuralop backbone,
and a reusable SNO spectral layer with its log-radius shearlet bank and four
fixed basis terms per band. Each basis term has a learned real channel-mixing
matrix.

Periodic sampling, displacement composition and stationary-velocity integration
are available as reusable transport operations. A native FNO predictor produces
velocities from periodic stream functions. LSNO composes their transport maps,
warps the input once and predicts an SNO correction. LFNO uses the same
composition with a native Fourier correction core. A reusable U-Net branch
enhances all four model families, with either independent blocks or a shared
recurrent block. The SNO layer itself operates on a fixed grid and performs no
spatial warp.

The package consumes PyTorch tensors. Its optional Lightning adapter trains an
existing model with an explicit supervised loss and optimizer. A JSON experiment
runner prepares data through Datum, selects saved fold members and slices
next-frame pairs from individual frames or history windows. Scientific generation
and data selection remain separate from model computation and training steps.

## Install

Install a suitable PyTorch build for your CPU or accelerator, then install this
package with `python -m pip install .`. The initial backend contract pins
`neuraloperator==2.0.0`; changing that pin requires the numerical and integration
checks to pass again. The import name of that dependency is `neuralop`.

## Package organization

| Namespace | Responsibility | Main API |
| --- | --- | --- |
| `spectralop.models` | Complete operators and their composition | `build_fno`, `build_sno`, `build_lsno`, `build_lfno`, `with_unet` |
| `spectralop.layers` | Reusable numerical and neural components | `layers.sno_convolution.SNOConv2d`, `layers.shearlet_bank.build_shearlet_bank`, `layers.transport`, `layers.local_unet.UNet2d` |
| `spectralop.training` | Optional supervised Lightning adapter and configured experiments | `OperatorModule`, `training.runner.run_training` |
| `spectralop.visualization` | Frequency coverage and saved loss curves | `plot_shearlet_bank`, `plot_training_losses` |

Layers do not import complete models. Models do not import the training adapter
or Lightning. Matplotlib loads only when plotting is requested. Shared integer
and finite-number validation live in the neutral `spectralop/utils.py` helper module.
Implementation filenames are distinct across subpackages: `layers/sno_convolution.py`
and `layers/local_unet.py` contain reusable layers, while `models/sno.py` and
`models/unet.py` construct or enhance complete models. Only the standard
`__init__.py` package markers repeat. Import implementations through the current
namespaces, such as `from spectralop.models import build_fno` and
`from spectralop.layers.sno_convolution import SNOConv2d`. Before the first
stable release, API changes update callers directly; no legacy import wrappers
are retained.

## Build an FNO

```python
import torch
from spectralop.models import build_fno

torch.manual_seed(17)
model = build_fno(
    in_channels=2,
    out_channels=1,
    hidden_channels=16,
    n_modes=(12, 12),
    n_layers=4,
)
x = torch.randn(3, 2, 32, 33)
y = model(x)
assert y.shape == (3, 1, 32, 33)
```

The model uses channel-first `(batch, channels, height, width)` tensors.
All counts are positive Python integers. Hidden width is at least two because
the channel MLP has expansion 0.5. `n_modes` accepts a two-item tuple or list;
the last axis uses the backend's real-FFT convention, retaining `m//2+1` bins.
Modes are clipped to the available grid by the Fourier layer. Initialization
uses the current PyTorch RNG; the caller controls seeding.

The architecture is explicit:

| Component | Setting |
| --- | --- |
| Spectral convolution | Native dense `neuralop.layers.spectral_convolution.SpectralConv` |
| Positional coordinates | Grid on `[0,1)^2` appended before lifting |
| Lifting and projection | Two-layer channel MLPs, hidden widths twice the operator width |
| Activation and normalization | GELU and instance normalization |
| Spectral skip | Learned linear pointwise map |
| Channel MLP | Expansion 0.5, soft-gated skip, zero dropout |
| Padding, resolution scaling, factorization, preactivation | Disabled |

These shared settings make the surrounding architecture consistent when the
spectral layer changes. Equal width does not establish equal parameter count,
retained bandwidth, initialization gain or learned behavior.

`build_fno` fixes the spectral layer to native `SpectralConv`. Its five explicit
arguments describe input channels, output channels, hidden width, retained modes
and layer count (default four). It returns the model directly, without adding a
container around its parameters. Extra architecture keywords are rejected.

For layer integration, `spectralop.models.build_operator` additionally accepts
`conv_module`, a layer class or callable factory such as `functools.partial`.
Both builders use the same architecture. The backend constructs one independent layer per block.
Each layer must implement the neuralop 2.0.0 constructor and `forward`,
`transform`, and writable `n_modes` protocol. This is the integration point for
custom spectral layers; arbitrary custom plugins are not automatically certified.
`build_operator` also accepts `positional_embedding="grid"` (the default) or
`None`. Use `None` when supplying coordinate features explicitly; it prevents
the backend from appending its raw grid. The FNO and SNO builders retain the
default grid embedding.
The [versioned FNO implementation](https://github.com/neuraloperator/neuraloperator/blob/2.0.0/neuralop/models/fno.py)
defines the backend computation.

## Supported model inputs and current limits

The standalone FNO and SNO builders support nonempty **float32** tensors with
**even height** and any positive width, including odd widths. They preserve
spatial resolution and accept `model(x)` only. LSNO and LFNO additionally
require both spatial axes to be at least two and use a fixed grid; their
optional diagnostics are described below. CPU float32 is tested; accelerator
behavior and mixed precision need separate validation.

The pinned backend applies `fftshift` on the inverse Fourier path. For odd
height this differs from `ifftshift` and changes physical Fourier modes. An
independent probe of a unit multiplier on a constant 9x10 field produced a
cosine instead of the constant. The public model rejects odd heights before
computation. This restriction is a backend compatibility limit, not a
mathematical restriction of Fourier layers. The backend also allocates
complex64 spectral output in its full-precision path; float64 input is rejected
to avoid implying double-precision computation. See the
[versioned spectral layer](https://github.com/neuraloperator/neuraloperator/blob/2.0.0/neuralop/layers/spectral_convolution.py).

The standalone FNO and SNO builders return an object that subclasses
`neuralop.models.FNO` to validate forward inputs. Fourier computation and
parameter names are unchanged. Keep model
parameters in float32. Native `load_state_dict` removes its `_metadata` entry
from the supplied dictionary; pass a copy if retaining that dictionary. Backend
checkpoint metadata can contain Python callables, so use trusted checkpoints.
No alternate checkpoint format or automatic parameter matching is implemented.

## Build an SNO model

```python
import torch
from spectralop.models import build_sno

torch.manual_seed(17)
model = build_sno(
    in_channels=2,
    out_channels=1,
    hidden_channels=16,
    size=(32, 33),
    shears=(1, 1, 2),
    n_layers=4,
)
x = torch.randn(3, 2, 32, 33)
y = model(x)
assert y.shape == (3, 1, 32, 33)
y.square().mean().backward()
```

Every spectral block uses `SNOConv2d`; the surrounding neuralop architecture
is the same as the FNO builder's. `size` fixes the grid, and the layer uses all
its frequencies. No separate mode budget is exposed. `shears` gives the positive
shear count at each directional radial level. Its default is `(1,1,2,2,4,4)`
when both grid dimensions are at most 128, otherwise `(1,1,2,2,4,4,8)`.
An empty tuple uses one full-band window. Input channels, output channels and
hidden width are independent; hidden width must be at least two. The shared
model requires even height and float32 tensors. Each block owns its weights
and basis buffers. This API constructs a model; it does not train it.

## Reuse the SNO spectral layer

```python
import torch
from spectralop.layers.sno_convolution import SNOConv2d

layer = SNOConv2d(
    in_channels=3,
    out_channels=5,
    n_modes=(15, 17),
    size=(15, 17),
    shears=(1, 2),
)
y = layer(torch.randn(2, 3, 15, 17))
assert y.shape == (2, 5, 15, 17)
```

The standalone layer supports odd, even, rectangular and singleton grids.
Its `n_modes` argument implements the neuralop protocol: the full-spectrum
counts must equal `size`, including on later assignment. `forward` and the
identity skip `transform` accept an optional `output_shape` equal to `size`.
Truncation, resizing, complex spatial input, factorization, mixed precision and
float64 are rejected. Keep parameters and buffers in float32; move the whole
module together when changing devices. Only CPU execution is verified.

The multiplier is

\[
K(\xi)=\sum_m\psi_m(\xi)^2\left[
M_{m,0}+\delta\ell_m(\xi)M_{m,1}
+\delta\theta_m(\xi)M_{m,2}+i\,d_m(\xi)M_{m,3}\right].
\]

Here `weight` stores four real matrices per retained band, with shape
`(bands, 4, in_channels, out_channels)`. There are no spectral gates or bias.
Weights use the current CPU RNG, with normal initialization scaled by
`1/(2*in_channels)`. The fixed radial and angular offsets describe position
within each band; the fourth term is an odd directional frequency factor.
Both real FFTs use `norm="forward"` and the inverse uses the explicit grid size.
The basis can be asymmetric at self-conjugate columns: the real inverse FFT
averages paired conjugates there and discards imaginary values at self-paired
bins. Individual basis terms are not asserted to be real filters.

Real and imaginary basis components are saved as separate real buffers, so a
real dtype conversion cannot silently discard their imaginary contribution.
Layer states record and validate the grid and shear schedule, even if different
configurations would have equal parameter shapes. Reconstruct the same model
configuration when loading. Model checkpoint metadata uses native neuralop's
factory storage and requires trusted deserialization. Cross-resolution weight
transfer is not implemented.

## Inspect the shearlet bank

```python
from spectralop.layers.shearlet_bank import build_shearlet_bank

bank = build_shearlet_bank((32, 33), shears=(1, 1, 2))
assert bank.windows.shape[1:] == (32, 17)
assert bank.basis.shape == (len(bank.windows), 4, 32, 17)
```

The bank uses cosine windows in log2 radius, separate cone interiors and glued
seam bands, with pointwise normalization `sum(windows**2)=1`. Frequency axes
are `(ky, kx)` in integer cycles on a unit periodic domain. Statistics use the
stored rFFT half-grid without full-spectrum multiplicity weights. Empty windows
are removed before computing statistics; `band_indices` retains their original
candidate positions. All outputs are fresh CPU tensors: float32 windows,
complex64 basis and int64 indices. Bank construction consumes no RNG.

Construction rejects candidate windows plus basis storage above 128,000,000
float32 elements (512 MB), before allocating frequency grids. This is an output
bound, not a peak-memory bound. Each model block stores its own basis; memory
therefore also grows with layer count.

## Plot the shearlet bank

Install the optional plotting dependency with
`python -m pip install 'spectralop[visualization]'`, or
`python -m pip install '.[visualization]'` from the package directory.
Matplotlib is loaded when plotting is requested; importing the model package
does not require it.

```python
import matplotlib.pyplot as plt
from spectralop.layers.shearlet_bank import build_shearlet_bank
from spectralop.visualization import plot_shearlet_bank

size = (64, 64)
bank = build_shearlet_bank(size, shears=(1, 1, 2))
fig, axes = plot_shearlet_bank(bank, size=size, bands=(0, 3, 8))
assert len(axes) == 5
plt.show()
```

`plot_shearlet_bank(bank, *, size, bands=())` returns a Matplotlib figure and
a flat list of panel axes, excluding colorbar axes. It neither displays nor
saves automatically: use `plt.show()` to display or `fig.savefig(...)` to
export. Panels appear in this order:

| Panel | Meaning |
| --- | --- |
| Strongest band | The band with the largest squared window at each frequency; white marks frequencies uncovered by every band. |
| Total coverage | The unmodified sum `sum(bank.windows**2)`; a normalized bank is approximately one everywhere, while a hole is zero. |
| Selected bands | One squared-window panel for each original candidate ID in `bands`, in the requested order. |

The strongest-band map shows one winner and hides overlapping windows. Use
the coverage and selected-band panels to inspect their overlap and
normalization. The strongest-band colorbar identifies the original candidate
bands recorded in `bank.band_indices`, even when empty candidates have been
removed. `bands` is a tuple or list of those candidate IDs, rather than
positions in the retained arrays. Requesting a pruned candidate fails clearly.

The display centers zero frequency and uses integer cycles per domain, with
`kx` horizontal and `ky` vertical. Missing negative-`kx` values are completed
by simultaneously reflecting `ky`: `P(ky,-kx)=P(-ky,kx)`. Stored DC and
Nyquist columns remain unchanged; this display applies no real-inverse-FFT
projection. For even width, the Nyquist label is the negative alias of the
stored positive Nyquist frequency. Explicit `size` is required because an
rFFT array's width alone cannot distinguish an odd grid from an even grid.

The visualizer accepts finite nonnegative float32 or float64 windows whose
squared coverage remains finite in float64. It preserves gaps and excess
coverage instead of renormalizing them, so it can show a malformed bank during
debugging. These plots describe frequency-window powers. They do not show
spatial wavelets, the other fixed basis terms or the learned SNO multiplier.
Close the returned figure with `plt.close(fig)` when finished.

## Sample and compose periodic transport

The transport functions operate on fields shaped `(batch, channels, height,
width)`. Sampling grids have shape `(batch, height, width, 2)`, with `(x, y)`
components. Displacements and velocities have shape `(batch, 2, height, width)`,
also in `(x, y)` order.

```python
import torch
from spectralop.layers.transport import (
    compose_displacements,
    exp_velocity,
    identity_grid,
    periodic_sample,
)

field = torch.arange(20, dtype=torch.float64).reshape(1, 1, 4, 5)
grid = identity_grid(field)
velocity = torch.zeros(1, 2, 4, 5, dtype=field.dtype)
velocity[:, 0] = 2 / field.shape[-1]  # One pixel in x coordinates.
displacement = exp_velocity(velocity)
shifted = periodic_sample(field, grid + displacement.permute(0, 2, 3, 1))
torch.testing.assert_close(shifted, torch.roll(field, -1, -1), rtol=0, atol=1e-12)

twice = compose_displacements(displacement, displacement)
shifted_twice = periodic_sample(field, grid + twice.permute(0, 2, 3, 1))
torch.testing.assert_close(
    shifted_twice, torch.roll(field, -2, -1), rtol=0, atol=1e-12,
)
```

`identity_grid(field)` returns fresh coordinates on `[-1, 1)^2`, excluding
the repeated endpoint. Column `j` has coordinate `-1+2*j/width`, and row `i`
has coordinate `-1+2*i/height`. Pixel spacings are `hx=2/width` and
`hy=2/height`; a displacement of two makes a complete periodic wrap on either
axis at every resolution. For width five, the x coordinates are
`[-1, -0.6, -0.2, 0.2, 0.6]`; the next point is `1`, which wraps to `-1`.
A positive x displacement samples from the right and moves a visible feature
left, as the example demonstrates. Physical domain lengths and PDE time
conversions belong to the caller.

`periodic_sample(field, grid, mode="bilinear")` samples every channel on the
same grid. Use `mode="bicubic"` for the final field when desired; its
interpolation can overshoot the input values. Coordinates wrap periodically,
and circular padding supplies the interpolation stencil across each seam.
The internal `grid_sample(..., align_corners=True)` call addresses the padded
array after conversion to pixel indices; it does not change the public
period-two coordinate convention.

`compose_displacements(outer, inner)` returns `inner + outer(id + inner)`,
the displacement of the outer map applied after the inner map. It interpolates
displacements bilinearly and leaves their values unwrapped. Compose the maps
first, then sample the final field once.

`exp_velocity(velocity, steps=7)` approximates a stationary velocity's time-one
displacement by scaling and squaring: start with `d=velocity/2**steps`, then
repeat `d = d + d(id+d)` for the requested number of stages. `steps=0` returns
one Euler step. The function returns a displacement; it does not sample a field.
The step count is a nonnegative Python integer, bounded by 126 for float32 or
1022 for float64 to keep the scale representable. This bound is not an accuracy
guarantee, and the method neither estimates its error nor guarantees exact
volume preservation or absence of map folds.

Transport accepts finite float32 or float64 tensors, with each spatial axis
at least two. Sampling requires matching batch and spatial shapes, dtype and
device; there is no resizing or broadcasting. Operations retain autograd and
do not modify caller tensors. Gradients describe discrete interpolation and
need not be unique at bilinear knots. CPU execution is verified; accelerators
require separate checks. These functions are independently usable; the LSNO
and LFNO builders compose them into models.

## Predict transport velocities

```python
import torch
from spectralop.models.transport_predictor import StreamFunctionPredictor

torch.manual_seed(17)
predictor = StreamFunctionPredictor(in_channels=1)
field = torch.randn(2, 1, 16, 17)
velocities = predictor(field)
assert velocities.shape == (2, 2, 2, 16, 17)
torch.testing.assert_close(velocities, torch.zeros_like(velocities))
```

`StreamFunctionPredictor` appends four periodic coordinate channels, predicts
stream functions with native FNO, smooths them, applies a learned amplitude
scale and takes their discrete curl. The output shape is
`(batch, n_streams, 2, height, width)`, with velocity components `(x,y)` in
the period-two coordinate units used by transport. These learned sampling
velocities describe an artificial time-one flow, not identified physical PDE
velocities.

The defaults are `hidden_channels=8`, `n_modes=(8,8)`, `n_layers=3`,
`n_streams=2`, `sigma=None` and `scale=20.0`. `n_modes` follows neuralop's
full-spectrum convention: eight on the last axis retains five real-FFT bins,
subject to the available grid. The internal `operator` uses the shared FNO
architecture with `in_channels+4` inputs and `n_streams` outputs. Automatic raw
grid embedding is disabled because the periodic features are already present.

The final projection's weight and bias start at zero, producing the zero
velocities shown above. A later flow integration therefore begins at identity.
At initialization, gradients to earlier predictor weights, the input and the
amplitude scale are zero; with a nonzero amplitude scale, a loss with a nonzero
velocity derivative can train the final projection weights first. A spatially
constant stream-function bias has no effect because its curl vanishes.
`scale` is a learned scalar parameter;
its finite float32 initial value may be positive, zero or negative. Starting with
`scale=0` also blocks the final projection gradients, so this all-zero velocity
path cannot leave initialization through ordinary gradient updates alone.

Three parameter-free helpers are also available from
`spectralop.models.transport_predictor`:

| Function | Operation |
| --- | --- |
| `periodic_coordinates(field)` | Return fresh `(B,4,H,W)` channels ordered `sin(x), cos(x), sin(y), cos(y)`, with phases `2*pi*j/W` and `2*pi*i/H`. |
| `smooth_periodic(field, *, sigma=None)` | Apply a separable, normalized Gaussian to each channel using circular padding. |
| `stream_velocity(streams)` | Convert `(B,K,H,W)` stream functions to `(B,K,2,H,W)` velocities `(D_y s, -D_x s)`. |

For smoothing, `sigma=None` uses `(H/64, W/64)` pixels, giving both axes the
same Gaussian standard-deviation parameter of `1/32` in period-two coordinates.
A scalar applies the same pixel width to both axes; a tuple or list supplies
`(sigma_y, sigma_x)`. Zero disables smoothing on that axis. Each finite kernel
uses radius `ceil(3*sigma)` and is normalized to sum to one. A radius exceeding
its axis length is rejected. Kernel weights are computed in float64, then cast
and convolved in the field's dtype. The predictor stores an explicit sigma pair
as a tuple; `None` adapts the pixel widths to each input grid.

The centered periodic differences are
`D_x s=(W/4)*(s[i,j+1]-s[i,j-1])` and
`D_y s=(H/4)*(s[i+1,j]-s[i-1,j])`. Their curl has zero divergence under the same
discrete derivative pair, up to roundoff, and each velocity component has zero
spatial mean. Consequently this parameterization cannot add a constant drift.
Constants lie in the derivative nullspace; on an even axis its alternating
Nyquist mode also has zero derivative along that axis. These discrete
properties do not guarantee volume preservation or prevent folds in a later
numerically integrated map.

The helpers accept finite float32 or float64 tensors with both spatial axes
at least two, preserve dtype and device, return owned storage and retain
autograd without changing inputs. Coordinate features depend on the grid,
not the field's values. The predictor requires finite float32 input, even
height and width at least two; odd widths are supported. CPU is the verified
execution target. One predictor can process different supported grid sizes,
but this does not establish prediction accuracy across resolutions.

Checkpoint state validates the constructor's architecture and smoothing
configuration; the learned scale is restored as a parameter independently of
its constructor value. Reconstruct the same architecture and smoothing
configuration before loading. The predictor uses ordinary PyTorch state with
configuration in `_extra_state`; loading is not transactional if it fails.
The predictor returns velocities only. The LSNO and LFNO models below perform
exponentiation, map composition, field sampling and correction. Losses remain
the caller's responsibility.

## Build an LSNO

```python
import torch
from spectralop.models import build_lsno

torch.manual_seed(17)
model = build_lsno(
    in_channels=3,
    out_channels=2,
    hidden_channels=8,
    size=(16, 17),
    residual_channels=(2, 0),
    shears=(1, 1),
    n_layers=2,
    predictor_hidden_channels=4,
    predictor_n_modes=(4, 4),
    predictor_n_layers=2,
)
field = torch.randn(2, 3, 16, 17)
prediction, auxiliary = model(field, return_aux=True)
assert prediction.shape == (2, 2, 16, 17)
assert auxiliary["velocities"].shape == (2, 2, 2, 16, 17)
assert auxiliary["grid"].shape == (2, 16, 17, 2)
torch.testing.assert_close(
    prediction, field[:, (2, 0)], rtol=1e-5, atol=1e-5,
)
```

`build_lsno` returns a PyTorch module with two learned parts: `.predictor`
produces stream-function velocities with native FNO, and `.core` predicts the
correction with SNO. The forward computation is

\[
\phi=\exp(v_1)\circ\cdots\circ\exp(v_K),\qquad
z=x\circ\phi,\qquad
\widehat y=Rz+C_{\mathrm{SNO}}(z,p).
\]

Composition applies the rightmost map first. Each exponential approximates a
stationary velocity's time-one flow by scaling and squaring. Displacement
composition uses bilinear interpolation; only after the complete map is built
does LSNO sample the original input once, using bicubic interpolation. All
input channels use that same sampling map. `p` contains the four periodic
coordinate features on the fixed **output** grid. They are appended after the
warp, and the core's automatic raw-grid embedding is disabled.

`residual_channels` is required. Pass a tuple or list containing exactly
`out_channels` input-channel indices; their order defines `R`. For example,
`(2, 0)` adds warped channel two to output zero and warped channel zero to
output one. Repeated indices are allowed. Pass `None` explicitly to disable
the residual and return only the learned correction. The model infers no
history layout or channel meaning.

The core uses all frequencies of its fixed `size` and accepts the same shear
schedule as SNO. Its layer count defaults to four. Predictor defaults are
`predictor_hidden_channels=8`, `predictor_n_modes=(8,8)`,
`predictor_n_layers=3`, `n_streams=2`, `sigma=None` and `scale=20.0`.
`steps=7` controls the number of squaring stages, not a physical time step;
it accepts Python integers from zero to 126. Smoothing and amplitude settings
have the predictor semantics described above. Construction consumes the
current PyTorch RNG without setting a seed.

Both final projections start with zero weight and bias. Initial transport is
identity and the initial correction is zero, so the selected residual channels
are returned up to interpolation roundoff. With `residual_channels=None`, the
initial prediction is exactly zero. Earlier correction-core weights initially
receive zero gradients while its final projection can begin learning. A
nonzero residual derivative and nonzero amplitude can also train the
predictor's final projection immediately. Without the residual, the initial
zero correction projection blocks gradients into the predictor until the
correction path changes. These are initialization properties, not guarantees
that a particular loss will produce nonzero gradients.

`model(field)` returns the prediction tensor. `model(field, return_aux=True)`
returns `(prediction, auxiliary)`, where diagnostics retain their computation
graphs and follow these shapes:

| Key | Shape and meaning |
| --- | --- |
| `velocities` | `(B,K,2,H,W)`: predicted stationary velocities in `(x,y)` order |
| `displacement` | `(B,2,H,W)`: the composed map's unwrapped displacement |
| `grid` | `(B,H,W,2)`: absolute source lookup coordinates in `(x,y)` order |
| `warped` | `(B,in_channels,H,W)`: the input sampled on the composed map |
| `correction` | `(B,out_channels,H,W)`: the SNO core output before adding the residual |

The input must be finite float32 BCHW with the declared channels and fixed
`size`, even height and width at least two. The model preserves input storage
and spatial resolution. The period-two coordinate convention applies to all
maps. Numerical integration and interpolation do not guarantee exact area
preservation, invertibility or absence of folded maps; bicubic sampling can
overshoot input values. CPU float32 is verified. Accelerator behavior, mixed
precision and cross-resolution transfer remain unverified or unsupported.

Save and load ordinary PyTorch `state_dict` objects after reconstructing the
same model configuration. Extra state validates the residual channels,
integration stages and core architecture; the predictor and SNO layers also
validate their own configuration. The learned amplitude is restored from its
parameter value. Nested operators do not add native factory metadata, so this
state supports `torch.load(..., weights_only=True)`. Failed loading is not
transactional. Auxiliary outputs make alignment or regularization losses
possible outside the model; forward computes no losses or training schedule.

## Build an LFNO

```python
import torch
from spectralop.models import build_lfno

torch.manual_seed(17)
model = build_lfno(
    in_channels=3,
    out_channels=2,
    hidden_channels=8,
    size=(16, 17),
    residual_channels=(2, 0),
    n_modes=(6, 6),
    n_layers=2,
    predictor_hidden_channels=4,
    predictor_n_modes=(4, 4),
    predictor_n_layers=2,
)
field = torch.randn(2, 3, 16, 17)
prediction, auxiliary = model(field, return_aux=True)
assert prediction.shape == (2, 2, 16, 17)
assert auxiliary["warped"].shape == field.shape
torch.testing.assert_close(
    prediction, field[:, (2, 0)], rtol=1e-5, atol=1e-5,
)
```

LFNO is the Fourier-core ablation of LSNO. `build_lfno` uses the same predictor,
map integration and composition, one bicubic input warp, explicit residual
selection and auxiliary outputs. Its prediction is
\(\widehat y=Rz+C_{\mathrm{FNO}}(z,p)\), or the correction alone when
`residual_channels=None`. The `.core` receives the warped field concatenated
with four periodic output-grid features. It uses native neuralop `SpectralConv`
with the shared lifting, blocks and projection;
automatic raw-grid coordinates are disabled. Both final projections start at
zero, so the initialization and gradient behavior are the same as LSNO's.

The builder requires `n_modes` for the correction core, replacing LSNO's
`shears` setting. This pair of positive Python integers uses neuralop's
full-spectrum convention: `n_modes=(6,6)` declares six modes on each axis and
retains four bins on the last real-FFT axis, subject to available grid size.
`predictor_n_modes` independently sets the stream predictor's bandwidth.
All other arguments and defaults match `build_lsno`, including the required
fixed `size` and `residual_channels`, `n_layers=4` and `steps=7`.

Both Lagrangian builders require finite float32 BCHW input on their declared
grid, even height and width at least two. LFNO retains the fixed-grid contract
for controlled comparison even though its Fourier core can represent other
grids. Equal hidden width does not match the cores' parameter counts or
retained bandwidth. Identical transport parameters produce the same maps;
separately trained models may learn different parameters and transport.

LFNO checkpoints record the core kind and the original `n_modes` declaration,
as well as the shared architecture and transport settings. Loading rejects a
different mode declaration even if the last-axis real-FFT bin count happens
to agree. Caller lists are copied. Reconstruct the same configuration and use
ordinary `state_dict` loading; `torch.load(..., weights_only=True)` is supported.
CPU float32 is verified. The numerical transport limits, lack of guaranteed
invertibility or area preservation, and absence of training logic apply to
both Lagrangian models.

## Add a U-Net branch

`spectralop.models.with_unet` constructs a U-Net enhanced copy of an FNO, SNO,
LSNO or LFNO model. The source model remains unchanged, and the result owns
its parameter and buffer storage. Construct the optimizer **after** this
conversion so it receives the new model's parameters.

```python
import torch
from spectralop.models import build_fno
from spectralop.models import build_sno
from spectralop.models import build_lfno, build_lsno
from spectralop.models import with_unet

torch.manual_seed(17)

def source_models(n_layers):
    common = dict(
        in_channels=2, out_channels=1, hidden_channels=4, n_layers=n_layers,
    )
    transport = dict(
        size=(8, 9), residual_channels=(1,),
        predictor_hidden_channels=4, predictor_n_modes=(4, 4),
        predictor_n_layers=1, steps=3,
    )
    return {
        "fno": build_fno(**common, n_modes=(4, 4)),
        "sno": build_sno(**common, size=(8, 9), shears=(1,)),
        "lsno": build_lsno(**common, **transport, shears=(1,)),
        "lfno": build_lfno(**common, **transport, n_modes=(4, 4)),
    }

u_models = {
    name: with_unet(model, variant="u", unet_channels=4, unet_levels=2)
    for name, model in source_models(n_layers=2).items()
}
iu_models = {
    name: with_unet(
        model, variant="iu", unet_channels=4, unet_levels=2, iterations=4,
    )
    for name, model in source_models(n_layers=1).items()
}

field = torch.randn(2, 2, 8, 9)
for models in (u_models, iu_models):
    for name, model in models.items():
        prediction = model(field)
        assert prediction.shape == (2, 1, 8, 9)
        if name in ("lsno", "lfno"):
            torch.testing.assert_close(
                prediction, field[:, (1,)], rtol=1e-5, atol=1e-5,
            )
```

For hidden features `v`, a spectral operation `K`, a pointwise map `W` and a
U-Net `U`, the two variants compute

\[
\begin{aligned}
\mathrm{U}:\quad &v_{j+1}=\operatorname{GELU}
  \bigl(W_jv_j+K_jv_j+U_j(v_j-K_jv_j)\bigr),\\
\mathrm{IU}:\quad &v_{j+1}=v_j+\delta\operatorname{GELU}
  \bigl(Wv_j+Kv_j+U(v_j-Kv_j)\bigr).
\end{aligned}
\]

These update formulas follow equations 10–14 of the
[IU-FNO paper](https://arxiv.org/html/2305.10215). U uses independent parameters
for every source block. IU shares the complete `K`, `W` and `U` across every
iteration. Its recurrence is evaluated explicitly; it does not solve an
implicit equation. The quantity `v-K(v)` is the declared residual input to
the U-Net. A learned spectral operator is not generally a low-pass projection,
so that residual has no guaranteed high-pass interpretation.

`variant="u"` is the default. It retains the source block count and rejects
`iterations` or `delta`. `variant="iu"` requires a source built with
`n_layers=1` in its spectral/correction core and a positive Python integer
`iterations`; transport predictor depth remains unchanged. This chooses one
learned block unambiguously. `delta=None` gives `1/iterations`. An explicit
`delta` must be positive, finite and representable in float32. It is a feature
update size, not the data's physical time step. Increasing `iterations` does
not add learned parameters.

The conversion retains the source's lifting, projection, spectral operations
and pointwise maps. It replaces the hidden block's normalization and channel
MLP with the displayed update, including its GELU. In Lagrangian models it
enhances only the correction core; predictor parameters, integrated maps,
one-time field sampling, explicit residual and auxiliary outputs retain their
meaning. The zero-initialized correction projection also remains zero. A
fresh Lagrangian model therefore still returns the selected input channels,
or zero with no residual. Standalone FNO/SNO predictions generally change on
conversion because the hidden computation and newly initialized branch change.

`unet_channels=None` uses the operator's hidden width; a supplied positive
integer sets the U-Net's base width. `unet_levels=2` sets two downsampling
stages. The source's training/evaluation mode is preserved. New convolution
parameters use the current PyTorch RNG without reseeding it. Applying
`with_unet` to an already enhanced model is rejected. The finite float32 input
contract still applies, and each spatial axis must additionally be at least
`2**unet_levels`; existing even-height and fixed-grid guards remain in force.

The standalone `UNet2d(channels, *, hidden_channels=None, levels=2)` is also
reusable. It maps a hidden tensor to the same channel count and spatial shape:

```python
import torch
from spectralop.layers.local_unet import UNet2d

branch = UNet2d(channels=4, hidden_channels=6, levels=2)
field = torch.randn(2, 4, 9, 11)
assert branch(field).shape == field.shape
```

For base width `b`, the default encoder widths are `b, 2*b`, followed by a
`4*b` bottleneck. Every encoder, bottleneck and decoder stage has two circular
3x3 convolutions, each followed by GELU. Before 2x2 average pooling, an odd
height or width receives one circularly padded row at the bottom or column
at the right. Decoder stages upsample by nearest neighbor with factor two,
crop to the corresponding encoder shape, concatenate the encoder skip and
apply their two convolutions. A final 1x1 convolution restores `channels`.
The standalone branch accepts odd or even sizes provided both axes are at
least `2**levels`. These are explicit choices for this 2D implementation;
the paper's update equations do not prescribe them. The paper evaluates 3D
turbulence, while the SNO and Lagrangian variants here are extensions requiring
their own empirical evaluation. No accuracy, stability or performance gain
is implied by constructing the model.

For checkpoint replay, reconstruct the same source builder and call
`with_unet` with the same settings before loading. Enhancement configuration
is checked along with the existing model configuration. Standalone FNO/SNO
states retain native factory metadata: deserialize only trusted states with
`torch.load(..., weights_only=False)` and pass a dictionary copy to
`load_state_dict`. LSNO/LFNO states support `weights_only=True`. Native factory
metadata alone does not reconstruct the enhancement. Loading failures are
not transactional. CPU float32 is verified; accelerator execution and mixed
precision require separate checks.

## Train with Lightning

Install the optional training dependencies with
`python -m pip install /path/to/datum '.[training]'` from the Spectralop package
directory. The local Datum package supplies `datum==0.1.0.dev0`; training also
requires `lightning>=2.6,<3` and `torch>=2.10`. Native Fourier parameters
remain complex; the PyTorch minimum includes its
[complex-parameter DDP fix](https://github.com/meta-pytorch/torch-release-notes/blob/main/2.10.0/final.md).
Use a PyTorch build appropriate for the accelerator. Model-only installation
keeps its existing `torch>=2.6` contract and does not require Lightning or Datum.

The following complete script trains a small FNO on synthetic pairs. The arrays
are already model inputs and targets; this example does not define a scientific
split or trajectory-window policy.

```python
import lightning.pytorch as pl
import torch
from torch.utils.data import DataLoader, TensorDataset

from spectralop.models import build_fno
from spectralop.training import OperatorModule


def main():
    pl.seed_everything(17, workers=True)
    model = build_fno(
        in_channels=1, out_channels=1, hidden_channels=4,
        n_modes=(4, 4), n_layers=1,
    )
    inputs = torch.randn(16, 1, 8, 8)
    targets = 0.5 * inputs
    train_loader = DataLoader(
        TensorDataset(inputs[:12], targets[:12]), batch_size=4, shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(inputs[12:], targets[12:]), batch_size=4,
    )
    module = OperatorModule(
        model, loss="mse",
        optimizer={"name": "adamw", "lr": 1e-3, "weight_decay": 0.0},
    )
    trainer = pl.Trainer(
        accelerator="cpu", devices=1, precision="32-true", max_epochs=2,
        logger=False, enable_checkpointing=False,
    )
    trainer.fit(module, train_dataloaders=train_loader, val_dataloaders=val_loader)


if __name__ == "__main__":
    main()
```

`OperatorModule` owns the supplied model itself. Optimizer updates change that
same object. It also accepts SNO, LSNO, LFNO and their U/IU variants. Build any
U-Net enhancement before wrapping the model or constructing an optimizer.
`module(inputs)` delegates to the model's ordinary forward operation.

Each batch is exactly `(inputs, targets)` as a tuple or list of finite,
nonempty float32 tensors shaped `(batch, channels, height, width)`. Their batch
counts and devices must agree. Predictions must match targets exactly in shape,
dtype and device. The adapter does not broadcast, cast, insert channels, normalize
values or select trajectory frames.

`loss="mse"` averages squared errors, and `loss="mae"` averages absolute errors,
over all channels, pixels and examples. The `optimizer` object selects `"adam"`
or `"adamw"`, with positive `lr`. Defaults are AdamW, `lr=0.001` and zero decay.
AdamW applies its nonnegative `weight_decay` to matrix/tensor weights; biases,
normalization parameters and scalar/vector gates receive zero decay. Each unique
trainable parameter appears once. Adam does not accept `weight_decay`.
Nonfinite input, target, prediction or reduced loss raises an error. This check
does not guarantee finite gradients for arbitrary user models.

An optional `optimizer.scheduler` object enables validation-loss plateau decay:

```python
optimizer = {
    "name": "adamw", "lr": 0.001, "weight_decay": 0.0001,
    "scheduler": {
        "name": "plateau", "factor": 0.5, "patience": 20, "min_lr": 0.000001,
    },
}
```

The scheduler observes the synchronized `val_loss`. Its factor must lie strictly
between zero and one, patience is nonnegative, and `min_lr` cannot exceed `lr`.
Omitting `scheduler` disables it. Epoch metrics also include `lr`. When a
validation-end or train-epoch-end checkpoint precedes the scheduler update,
the pending validation observation is saved and applied once on resume.

`train_loss` and `val_loss` are epoch means weighted by batch size and synchronized
across ranks. They average the examples actually visited. A padded distributed
sampler can repeat records when the dataset size is not divisible by the number
of ranks. For an exact mean over unique validation examples, validate on one
device until an explicit padding-free evaluation loader is available. Gradient
averaging assumes equal local batch counts and sizes at each synchronized step;
custom loaders with unequal rank workloads are outside this contract.

For two GPUs, replace the Trainer construction inside `main` with:

```python
trainer = pl.Trainer(
    accelerator="gpu", devices=2, strategy="ddp", precision="32-true",
    max_epochs=100,
)
```

Run distributed training from a Python script with the `__main__` guard. Use the
same `pl.seed_everything(..., workers=True)` seed on every rank so Lightning's
distributed samplers use matching permutations. Let the Trainer distribute the
model and batches. Precision must be `"32-true"`; mixed and double precision
are rejected. Trainer arguments control accumulation, clipping, callbacks and
logging destinations. Strict deterministic CUDA algorithms are not promised,
particularly for interpolated transport gradients.

Lightning checkpoints store model weights, optimizer/scheduler state, progress
and training settings. The adapter also stores a separate version-1 configuration
snapshot so loading cannot silently override the saved loss or optimizer settings.
Rebuild the same model architecture, then use
`OperatorModule.load_from_checkpoint(path, model=rebuilt_model)` to restore the
adapter for inference. For full training resume, construct the adapter with the
same training settings and pass `ckpt_path=path` to `trainer.fit`. Lightning
restores optimizer state and progress. The adapter does not serialize an
architecture factory or infer seeds, loader state or scientific provenance.
Exact replay of stochastic loaders and accelerator kernels is not guaranteed.

CPU optimization, exact deterministic resume from epoch-boundary checkpoints,
and two-process CPU Gloo synchronization are tested. GPU/NCCL execution remains
unverified in the current environment. The experiment runner below selects one saved fold before
creating frame-to-frame or window-to-frame pairs. The rollout evaluator reads
the finished checkpoint and the saved test membership.

## Train from a JSON experiment

Training modules have explicit responsibilities:

| Module | Responsibility |
| --- | --- |
| `training/configuration.py` | Parse JSON and validate each settings section. |
| `training/devices.py` | Resolve devices, worker counts and launch environments. |
| `training/trajectory_data.py` | Generate or import an owned Datum preparation, select saved roles and construct loaders. |
| `training/trajectory_pairs.py` | Slice role-isolated next-frame samples and describe their lineage. |
| `training/objective.py` | Compute the selected supervised regression loss. |
| `training/optimizers.py` | Resolve optimizer settings, parameter groups and optional scheduling. |
| `training/module.py` | Coordinate Lightning prediction, loss, logging and checkpoint state. |
| `training/callbacks.py` | Construct callbacks and save rank-zero provenance. |
| `training/runner.py` | Compose one fit, save its loss plot and publish its completion summary. |
| `training/benchmark.py` | Prepare each problem once and train a matrix of models and histories on its saved split. |
| `training/evaluate.py` | Restore finished checkpoints, score held-out rollouts and compare validation-selected models. |
| `training/rollout.py` | Forecast recursively with the trained history length and compute per-frame errors. |
| `visualization/rollouts.py` | Render numerical fields, predictions and signed errors as PNGs and animated GIFs. |
| `visualization/loss_curves.py` | Plot the actual training and validation observations from a metrics CSV. |

From the package directory, run the supplied configuration:

```sh
python -m spectralop.training.runner examples/diffusion_fno.json
```

The example requests twelve diffusion trajectories, three saved folds, and an
FNO predicting each next frame from its preceding frame. It generates data through
Datum inside `runs/diffusion-fno`, alongside its model settings, fold CSVs,
checkpoints, metrics and loss plot. Choose a new `output_dir` for each experiment;
existing output directories are always refused. Request paths resolve relative
to the JSON file, independently of the working directory. The `training` extra
includes Matplotlib for the automatically saved loss plot.

The same entry point is available from Python. Use a main guard when Lightning
will launch multiple processes:

```python
from spectralop.training.runner import run_training

if __name__ == "__main__":
    run_training("examples/diffusion_fno.json")
```

`spectralop.training.configuration.load_experiment_config(path)` validates JSON and returns a fresh dictionary with
defaults and absolute paths. It creates no files and constructs no model.
Duplicate keys, unknown settings, nonfinite numbers and unsupported schema
versions raise errors. Model arguments use the public builders' names; their
numerical constraints are checked before generation begins. JSON is the supported
configuration format for this first runner.

| Section | Settings and meaning |
| --- | --- |
| Root | `version: 1`, training `seed`, new `output_dir`, and `data`, `model`, `trainer` sections are required. Training seeds are integers from 0 through 2³²−1. |
| `data` | Required zero-based `fold` and `field`. Optional `path` selects a preparation to import and defaults to `output_dir`. Positive `history` defaults to 1 and counts input frames per next-frame sample. |
| `data.generate` | Optional `source` and `split` descriptions, plus execution `workers` (default 1). Omit or use `null` when only existing data is allowed. |
| `data.generate.source` | `provider: "datum"`, `source_id`, problem identifier, `n_records`, `generation_seed`, and numerical `parameters` such as `N`, `T`, `dt`, sampler or viscosity. |
| `data.generate.split` | `policy: "group_kfold"` with `n_splits` and `seed`; or `"repeated_holdout"` with `n_repeats`, `n_val_groups`, `n_test_groups`, `test_policy` (`"fixed"` or `"resampled"`) and `seed`. |
| `model` | Required `name` (`"fno"`, `"sno"`, `"lsno"`, `"lfno"`) and `parameters` accepted by its builder. Optional `unet` uses the arguments of `with_unet`, excluding `model`; omit or set `null` to disable it. |
| `training` | `loss` defaults to `"mse"` (`"mae"` also supported). `optimizer` defaults to `{"name": "adamw", "lr": 0.001, "weight_decay": 0.0}`. Optional `optimizer.scheduler` selects validation-loss plateau decay as described above. |
| `loader` | `batch_size` defaults to 4 and `num_workers` to 0. Training shuffles; validation retains saved order before distributed sharding. |
| `trainer` | Required positive `max_epochs`; `accelerator` defaults to `"cpu"` (`"gpu"` also supported), `devices` to 1, positive `num_nodes` to 1, `lightning_launcher` and `deterministic` to `false`, `accumulate_grad_batches` to 1 and nonnegative `gradient_clip_val` to 0.0. Device and launcher choices are described below. |
| `early_stopping` | Optional object with nonnegative `patience` and `min_delta` (default 0.0), minimizing validation loss. Omit or use `null` to disable it. |

There are three independent seeds: `generation_seed` selects initial conditions,
the split's `seed` selects memberships, and the root `seed` initializes the model
and training order. Reuse reads saved assignments without recomputing them from
the split seed. Training does not change the preparation's arrays or CSVs.
In trajectory recipes, `T` is the saved frame count and `dt * stride` is the
observation interval. A solver's `max_step` is a separate internal integration
limit. Pairing uses consecutive saved frames and their physical time coordinates.

For this single-run entry point, each experiment owns its scientific data.
Omit `data.path` to generate directly
inside the new `output_dir`. If a supplied `data.path` does not exist, an explicit
generation request also writes into `output_dir`; it does not create another
dataset at the missing source path. If that source exists, Datum verifies its
metadata, arrays and memberships, then the runner makes independent file copies
of `data/`, `preparation.json`, `split.csv` and `folds.csv` in the experiment.
The copy is verified before training. Extra files such as a source experiment's
checkpoints, logs or inspection images are not imported.

To train another model on the same data, set `data.path` to the first experiment
and choose a new `output_dir`. Each experiment then remains usable on its own.
If generation settings are also supplied, their source and split settings must
exactly match the saved request, including JSON value types; worker counts may
differ. Incomplete, corrupted or mismatching preparations raise errors without
regeneration. Distinct source and output paths cannot contain one another.
Keep the source unchanged during copying and the owned preparation unchanged
while training. Copies require additional disk space.

Pairing selects whole saved train/validation roles first, then slices each record
independently. Set `data.history` to choose the prediction task:

| `history` | Samples from a five-frame trajectory | Input channels for a field with C channels |
| --- | --- | --- |
| `1` | `u0 → u1`, `u1 → u2`, `u2 → u3`, `u3 → u4` | C |
| `3` | `[u0,u1,u2] → u3`, `[u1,u2,u3] → u4` | 3C |

A trajectory with T saved frames produces T − history samples. In
`[u_(t-h), ..., u_t] → u_(t+1)`, set `history = h + 1`. Windows slide by one
frame. Inputs pack the oldest frame's channels first, then the next frame's
channels. Targets retain the original channel order. Set model `in_channels`
to `history * C` and `out_channels` to `C`; fixed model grids must also match.
For LSNO/LFNO with the latest frame as the transport residual, set
`residual_channels` to `[(history-1)*C, ..., history*C-1]` explicitly.

Each selected record must declare a `(time, channel, x, y)` field with time and
spatial coordinates. Records must agree on channels, units and spatial grid.
Observation intervals must be uniform within each record and agree across
records, with relative tolerance `1e-10` and no absolute tolerance. The model
has no time-step input, so mixing different prediction intervals is rejected.
Trajectory lengths and absolute starting times may differ. Every selected
trajectory must contain at least `history + 1` frames; short records are errors,
not silently discarded.

Inputs and targets are finite float32 tensors without normalization or spatial
axis transposition: model height corresponds to x and model width to y. Each
selected trajectory is copied once; overlapping windows are copied when a
sample is accessed. Returned tensors do not share mutable storage with the
trajectory or other samples. Loading remains eager on each rank.

No sample crosses a record boundary, including fragments assigned to the same
scientific group. Saved group IDs keep known relatives within one role. Window
overlap is allowed within a role; samples are never randomly split after
slicing. A target can become a later sample's input within that same role.
Test records are read by Datum for integrity checks, but their fields supply
no fitting or validation pairs. Unknown relationships or duplicates assigned
different group IDs cannot be inferred automatically.

The pairing API is also usable independently of the runner:

```python
from datum.preparation import load_prepared
from spectralop.training.trajectory_pairs import trajectory_pairs

records, plan = load_prepared("runs/diffusion-fno")
datasets, description = trajectory_pairs(
    records, plan.folds[0], field="state", history=2,
)
inputs, target = datasets["train"][0]
lineage = datasets["train"].sample_info(0)

# Explicit held-out construction for a separate evaluation operation.
test_sets, _ = trajectory_pairs(
    records, plan.folds[0], field="state", history=2, roles=("test",),
)
```

`sample_info` returns record and group IDs, input and target frame indices, and
actual physical times. Samples follow saved record order and then increasing
window start. The builder validates record identities against saved memberships
before reading selected fields. Test pairs require an explicit role request;
the configured training runner only requests train/validation.

`devices` is a positive worker count **per node**. With `accelerator: "gpu"`,
it also accepts `-1` for every visible GPU or a nonempty list such as `[0, 2]`
for explicit visible GPU indices. These indices are relative to
`CUDA_VISIBLE_DEVICES`. Unavailable GPUs raise an error before generation;
the runner never silently switches to CPU. Parsing JSON alone does not inspect
hardware. The runner selects DDP whenever `devices_per_node * num_nodes > 1`,
including one device on each of several nodes. Precision remains `"32-true"`.
`deterministic: true` asks Lightning/PyTorch to require deterministic algorithms;
unsupported operations can raise, including CUDA interpolation backward used by
transport. This does not guarantee identical results across hardware or versions.

For a local two-GPU run, use this trainer section and invoke the module normally:

```json
{
  "max_epochs": 100,
  "accelerator": "gpu",
  "devices": 2,
  "num_nodes": 1,
  "lightning_launcher": false
}
```

With `lightning_launcher: false`, Lightning detects the launch environment.
An ordinary local process uses its subprocess launcher; `torchrun` workers use
`TorchElasticEnvironment`, and a Slurm task launch uses `SLURMEnvironment`.
For example, the same two-device configuration can be started with:

```sh
torchrun --standalone --nnodes=1 --nproc-per-node=2 \
  -m spectralop.training.runner experiment.json
```

For `srun`, allocate one task per selected device, matching `num_nodes`,
`SLURM_NNODES`, `SLURM_NTASKS_PER_NODE` and the total `SLURM_NTASKS`. Every worker
must see the configured per-node GPU selection. The runner checks standard
launcher/Slurm counts and rank assignments before generating files, including
rejecting a multi-worker launch with a single-worker configuration.

Set **`lightning_launcher: true`** to construct DDP with an explicit
`LightningEnvironment`. Use it when inherited Slurm variables should not select
Slurm's worker discovery. This option requires distributed execution. It does
not erase environment variables: an existing `LOCAL_RANK` still indicates an
externally launched process. For manual multi-node launching, start one parent
per node with the same reachable `MASTER_ADDR` and `MASTER_PORT`, distinct
zero-based `NODE_RANK` values, and matching `num_nodes`; Lightning starts that
parent's local workers. It does not start processes on remote machines.

The request, any import source and the experiment path must be shared and resolve
consistently across nodes. Lightning's `prepare_data` hook generates or imports
data on global rank zero. Every rank then loads the experiment's own preparation.
The resulting validation pair count must be divisible by the **total world size**;
otherwise the run fails to prevent repeated validation examples from biasing
checkpoint selection. Losses weight pairs equally, so a longer trajectory
contributes more samples than a shorter one. Training's distributed sampler may repeat examples to
balance ranks, and its loss describes the examples visited. `batch_size` is per
worker; full batches give an effective batch of `batch_size * world_size *
accumulate_grad_batches` (the last update may be smaller). The seed does not
promise bitwise reproducibility of CUDA interpolation gradients. Network and
thread settings such as `NCCL_SOCKET_IFNAME`, `GLOO_SOCKET_IFNAME` and
`OMP_NUM_THREADS` are inherited from the launcher, not overwritten by the runner.

Each experiment folder contains:

```text
request.json         # Resolved original request, including absolute source/output paths
config.json          # Resolved model/training settings; operational paths are relative
run.json             # Data identity, fold members, pair lineage, versions and execution layout
preparation.json     # Datum generation/split settings and metadata checksums
split.csv            # Authoritative fold memberships
folds.csv            # Fold roles and relative paths to saved trajectory fields
data/                # NumPy trajectories, coordinates and scientific manifest
metrics/metrics.csv  # Training loss, validation loss and learning rate by epoch
plots/loss.png       # Training and validation loss curves
checkpoints/         # Lowest-validation-loss checkpoint and last checkpoint
result.json          # Final step count, best loss and relative artifact paths after success
```

The experiment root is directly readable with `datum.preparation.load_prepared`.
Keep or move the whole folder. `config.json` and `run.json` use `"."` for both
the output and preparation paths; `result.json` identifies its checkpoints,
metrics CSV and loss plot with relative paths. `request.json` retains original
absolute locations as provenance. Copying an experiment does not depend on
those original locations to load its saved data and model settings.

After fitting, global rank zero flushes the metrics CSV and saves `plots/loss.png`.
The plot shows the recorded sample-weighted epoch losses at zero-based epochs.
Train and validation observations may occupy separate CSV rows; the plot reads
each series independently, without smoothing or recomputing losses. It uses a
headless figure without changing a notebook's global Matplotlib backend.
To inspect a saved CSV yourself:

```python
from spectralop.visualization import plot_training_losses

figure, axes = plot_training_losses(
    "runs/diffusion-fno/metrics/metrics.csv", loss="mse",
)
# In a notebook, display(figure); use figure.savefig(...) to save another copy.
```

`run.json` records the resolved strategy, cluster environment, collective backend,
node/device/world counts and rank-zero root device. A fixed list of rank,
rendezvous, device-visibility, Slurm, network-interface and thread variables
records rank zero's launch context; absent variables are `null`. It does not
dump the entire environment. Its data section records the pairing settings,
sample counts, and every training/validation pair's record/group IDs, frame
indices and physical times. The data identity includes the preparation
description and its SHA-256 digest;
the description references saved metadata checksums. It is an artifact identity,
not a source-code revision. A direct source import without installed Spectralop
metadata records its package version as `null`. Failures may leave an inspectable output folder;
`result.json` is written only after successful fitting and loss-plot saving.
This runner starts fresh fits. Use `training.benchmark` for all-fold execution
and `training.evaluate` for held-out rollouts after fitting.

## Train all generated problem cases

The all-problems benchmark trains FNO, SNO, LFNO and LSNO at input histories
1 and 5 on every fold of a five-fold group split. That gives **40 fits per
case and 600 fits across 15 cases**. All 40 fits share one Datum preparation
for their case. [Benchmark configuration](examples/all_problems.json)
The coordinator prepares a case, launches its fits sequentially in separate
processes, then continues to the next case. It stops at the first failure.

From the package directory, inspect the resolved run configurations first:

```sh
python -m spectralop.training.benchmark examples/all_problems.json --dry-run
```

This reads and validates the configuration without writing files, generating
data, building models or probing GPUs. Start the complete campaign, or select
one case, with:

```sh
python -m spectralop.training.benchmark examples/all_problems.json
python -m spectralop.training.benchmark examples/all_problems.json --case diffusion_isotropic
```

`--case` may be repeated. To select one case by its zero-based position in the
JSON `cases` list, use `--case-index`. For example, `--case-index 0 --dry-run`
prints just the 40 turbulence fit configurations.

The Python API accepts the same index through `case_index`.

```python
from spectralop.training.benchmark import run_benchmark

run_benchmark("examples/all_problems.json", case_index=0)
```

| Index | Case | Problem and variant |
| ---: | --- | --- |
| 0 | `turbulence` | Decaying Navier–Stokes turbulence with an energy-spectrum sampler and viscosity 0.0001. |
| 1 | `navier_stokes` | Navier–Stokes vorticity with Fourier initial conditions and viscosity 0.001. |
| 2 | `euler_vortex_patches` | Euler vortex patches with periodic remapping. |
| 3 | `burgers_inviscid` | Burgers with Fourier initial conditions and viscosity 0. |
| 4 | `burgers_viscous` | Burgers with Fourier initial conditions and viscosity 0.02. |
| 5 | `polygonal_shocks` | Inviscid Burgers with angular-sector initial conditions. |
| 6 | `spiral_shocks` | Burgers with spiral-front initial conditions and viscosity 0.0005. |
| 7 | `sheared_stripes` | Shear advection of sampled stripes. |
| 8 | `diffusion_isotropic` | Diffusion, tensor eigenvalue ratio 1. |
| 9 | `diffusion_anisotropic` | Diffusion, tensor eigenvalue ratio 8. |
| 10 | `wave_isotropic` | Wave displacement and velocity, tensor eigenvalue ratio 1. |
| 11 | `wave_anisotropic` | Wave displacement and velocity, tensor eigenvalue ratio 8. |
| 12 | `advection_fourier` | Constant-velocity advection of a sampled Fourier field. |
| 13 | `advection_bent_ridge` | Constant-velocity advection of a bent ridge. |
| 14 | `advection_anisotropic_ridge` | Constant-velocity advection of an anisotropic ridge. |

To pass an existing zero-based Slurm array ID to the benchmark, run the
following command from the package directory.

```sh
python -m spectralop.training.benchmark examples/all_problems.json \
  --case-index "$SLURM_ARRAY_TASK_ID"
```

All cases use the JSON `output_dir`, resolved relative to the JSON file.
Each task writes to `<output_dir>/<case>/`, with its fits under `runs/`
inside that case folder. Choose a fresh `output_dir` if previous fit
configurations there used different batch-size or early-stopping settings.

All cases save **50 float32 trajectories on a 256 × 256 grid**, with `T: 100`,
`dt: 0.01` and `stride: 1`: frame times run from **0.00 through 0.99**.
Datum uses split seed 43 to create five partitions of ten trajectories each.
Fold `i` uses partition `i` for testing, the next partition (wrapping after
fold 4) for validation, and the remaining three for training. Each trajectory
appears in validation once and in test once. The eight model/history
combinations use identical memberships within each fold. One-step sliding
windows give the following pair counts per fit.

| Input history | Training pairs | Validation pairs | Held-out pairs available for later evaluation |
| --- | ---: | ---: | ---: |
| 1 | 2,970 | 990 | 990 |
| 5 | 2,850 | 950 | 950 |

The campaign trains and validates only. It does not evaluate the held-out pairs
or perform autoregressive rollouts. `dt` is the saved observation interval here;
`max_step`, where supplied, limits internal solver steps. The example's step
limits are configuration choices, not an established accuracy or convergence
guarantee.

Edit the JSON to change the experiment:

| Settings | Meaning and supplied values |
| --- | --- |
| `output_dir`, `seed` | Campaign root relative to the JSON file, and model/training seed 17. |
| `data` | Shared frame/grid settings, trajectory count, generation seed 31, split seed 43 and four generation workers. |
| `cases` | Case directory name, Datum problem identifier, field channel count and problem-specific parameters. Case parameters cannot override common `data.parameters`. |
| `histories` | Input frame counts, `[1, 5]`. |
| `models` | Builder parameters for each requested model; the example uses 16 hidden channels and four correction layers. |
| `training` | MSE with AdamW, learning rate 0.001 and weight decay 0.0001. |
| `loader` | Batch size 32 **per GPU**, giving 256 examples per full eight-GPU training step, with zero loader workers. |
| `trainer` | Up to 100 epochs, eight GPUs on one node, accumulation 1, clipping 0 and `deterministic: false`. |
| `early_stopping` | Patience 30. Each fit stops after 30 consecutive validation checks without an improvement in validation loss. |

The example uses a fixed learning rate. FNO and LFNO use
`n_modes: [32, 32]` in their correction cores, while SNO and LSNO construct
their shearlet banks on the full grid, both with the explicit directional
schedule `shears: [1, 1, 2, 2, 4, 4, 8]`. This schedule controls the bank's
frequency scales and directions; it is fixed throughout training. The LSNO
transport predictor uses its separately configured Fourier modes.
These settings do not match spectral
bandwidth or parameter budgets. The JSON also exposes the Lagrangian predictor
and transport parameters.

The coordinator derives model input channels as `history * C`, output channels
as `C`, and fixed grids from `N`. It sets LSNO/LFNO residual channels to the
newest input frame. Scalar history-five inputs therefore use five channels and
residual index `[4]`. Wave trajectories contain displacement and velocity;
history five uses **10 input channels, 2 output channels and residual indices
`[8, 9]`**. Do not set these derived model parameters manually in this file.

To generate the data and publish all per-fit configurations without training:

```sh
python -m spectralop.training.benchmark examples/all_problems.json --prepare-only
```

Each case then has this layout:

```text
runs/all-problems-kfold/<case>/
  preparation.json
  split.csv
  folds.csv
  data/                         # One scientific manifest, trajectory .npy files and coordinates
  runs/<model>-history-<H>-fold-<i>/
    config.json                 # Published before training
    request.json                # Written when this fit starts
    run.json                    # Pair lineage, data identity and runtime metadata
    checkpoints/
    metrics/metrics.csv
    plots/loss.png
    result.json                 # Written after successful fitting and plotting
```

Fold indices run from 0 through 4. A benchmark configured for a single
repeated holdout uses `runs/<model>-history-<H>/`. To start the published
fold-0 diffusion fit, run the benchmark worker.

```sh
python -m spectralop.training.benchmark runs/all-problems-kfold/diffusion_isotropic/runs/fno-history-1-fold-0/config.json --worker
```

These shared-data configurations belong to `training.benchmark`; use its
`--worker` mode to load them. They are not inputs to `training.runner`, whose
single-run layout owns an independent preparation. Each saved benchmark
configuration uses `output_dir: "."` and `data.path: "../.."`. Keep or relocate
the **entire case directory**, including its preparation and all desired fits.
The shared preparation remains unchanged during training.

Existing preparations are reused only after checksum verification and an exact
source/split settings match. Existing per-fit configurations must also match;
changed settings at the same path are refused. A fit that has started, whether
completed or interrupted, is never resumed or overwritten. To continue after
a failure, launch an unstarted published worker configuration, or select a new
output root for a fresh campaign. There is no automatic skipping of finished fits.

With eight GPUs, Lightning pads the 990 and 950 validation pairs in each fold
to 992 and 952 samples, respectively. The reported validation loss includes
the repeated pairs. With 1, 2, 5 or 10 ranks, both histories divide evenly.

For an external launcher, first run `--prepare-only` once, with matching device
and node counts configured. Then launch a **single published worker**, for
example with `trainer.devices: 2` and `num_nodes: 1`:

```sh
torchrun --standalone --nnodes=1 --nproc-per-node=2 \
  -m spectralop.training.benchmark runs/all-problems-kfold/diffusion_isotropic/runs/fno-history-1-fold-0/config.json --worker
```

For a single fit distributed across multiple nodes by Slurm, launch
`--worker` with one task per configured device and matching node/rank counts.
A case selected with `--case-index` uses the standard benchmark coordinator.

The full example needs approximately **20.75 GiB for raw trajectory fields**:
13 scalar cases and two wave cases with two channels. Coordinates, provenance,
model state, checkpoints and plots add to this. Each training rank eagerly
loads a case and makes train/validation trajectory copies, so RAM use also
grows with rank count. The complete N=256 campaign has not been run, and GPU
execution or physical multi-node launches have not been verified. Inspect and
adjust resources before launching it.

## Evaluate finished models

From the package directory, this command evaluates the completed runs in the
all-problems campaign and writes each case under `runs/rollout-evaluation/`.

```sh
python -m spectralop.training.evaluate examples/all_problems.json \
  --output runs/rollout-evaluation --steps 10 40 95
```

To evaluate one problem, pass the same benchmark JSON and zero-based case
index used for training. Each array task writes its selected case under the
shared evaluation output directory.

```sh
python -m spectralop.training.evaluate examples/all_problems.json \
  --case-index "$SLURM_ARRAY_TASK_ID" --output runs/rollout-evaluation
```

For example, `--case-index 0` selects turbulence. The Python API accepts
`evaluate("examples/all_problems.json", case_index=0)`.

The input can also be a campaign directory, a case directory or a single
finished fit. Use `--case diffusion_isotropic` to select one case,
`--device cuda:1` to choose a specific visible GPU, `--horizon 20` for a shorter forecast,
and `--fps 6` for a slower animation. Snapshot steps are one-based forecast
leads and must fit the horizon. With no step selection, long rollouts show
steps 10, 40 and 95. Short rollouts show early, intermediate and final steps.
The GIF includes every forecast step. By default, evaluation runs model inference
on the first CUDA GPU visible to PyTorch (`cuda:0`) and uses CPU when CUDA is
unavailable. The evaluator prints its selected device at startup. Use `--device cpu`
to request CPU inference explicitly. Metric calculations and image rendering use the CPU.

**Test rollouts.** Each completed fit restores its checkpoint with the lowest
saved validation loss. The evaluator verifies the preparation identity and
fold membership recorded during training and scores every trajectory in that
fold’s test set. All fits in a case start forecasting at the same frame,
immediately after the longest configured history among completed fits. For
histories 1 and 5, that makes frame 5 the first target. Both models observe
through frame 4, and each receives only its own history length. Each subsequent
step feeds the model’s own predicted state back into its history.

| Output within a case | Contents |
| --- | --- |
| `runs/<run>/metrics.csv` | One row per test trajectory and forecast step with record and group IDs, physical time, frame index and all four metrics. |
| `runs/<run>/channel-<i>.png` and `.gif` | One pair of figures per field channel for the lexicographically first test record. The numerical solution is the top row. Each field is paired with its signed prediction-minus-reference error. |
| `summary.csv` | Mean of each metric over test record/frame pairs for each fit, with record and frame counts. |
| `comparison/` | One combined PNG and GIF per channel, per-step metrics for the illustrated trajectory, and `selection.json` with the winning checkpoints, reference origin and unfinished runs. |

**Combined comparison.** Within each case, the lowest saved validation loss
across completed histories and folds selects one run per model family. Ties
use the run directory name. All rows use the same numerical trajectory,
forecast origin and color scales. When the selected folds share a test record,
the comparison uses their first common test ID. When the winners have
disjoint test sets, Datum solves the same problem once using the original
generation seed plus one. The evaluator checks that the new group and record
IDs are absent from the prepared population. Scores for this additional
trajectory appear only in the comparison directory.

**Metrics.** For each full multichannel frame, L2 is the discrete Euclidean
norm of prediction minus reference, relative L2 divides it by the reference
norm, and MAE averages the absolute pointwise error. A perfect zero-field
prediction has relative L2 zero. A nonzero error against a zero reference
leaves that CSV value empty, and the summary counts the defined values.
SSIM averages local spatial scores over channels with a fixed per-channel
intensity range taken from the entire numerical trajectory. It uses uniform
7 × 7 windows, sample covariance, and constants 0.01 and 0.03. Smaller grids
use the largest fitting odd window. Zero-range reference channels use the
continuous zero-range limit.

Each case publishes its results when evaluation finishes. A nonfinite forecast
stops that case and identifies the fit, trajectory and failing step. For
another evaluation of a completed case, choose a fresh output directory.

## Verification

Install the test dependencies with
`python -m pip install /path/to/datum '.[visualization,training]'`,
then run `python -B -m unittest discover -s tests -v` from the package directory.
The distributed tests launch two local processes and require local socket access.
Tests document their concrete input, operation, expected result and rationale.
They compare predictions and input/parameter gradients against native FNO,
check checkpoint replay and independent Fourier values and derivatives, and
exercise installed package artifacts. Bank tests check analytical frequency
landmarks, normalization and boundary behavior. SNO tests also check each basis
term, analytical layer responses, derivatives, checkpoint configuration and
neuralop integration. Transport checks cover periodic sampling, map composition,
velocity integration, gradients and input preservation. Predictor checks cover
periodic coordinates, Gaussian kernels, analytical curls, initialization,
gradients, native FNO integration and checkpoint configuration. LSNO checks
cover map order, a single shared field warp, output-grid coordinates, explicit
residual channels, initialization, gradients and checkpoint replay. LFNO checks
also verify the native Fourier core, independently specified correction modes,
checkpoint configuration and unchanged transport when predictor parameters
match LSNO. U-Net checks cover the branch's grid handling, the residual input,
both update equations, independent versus shared parameters, all four model
families, source ownership, gradients and checkpoint replay.
Visualization checks compare plotted arrays with known frequency values,
including negative-frequency reflection, Nyquist columns, candidate labels,
selected candidate IDs and unmodified gaps or excess coverage.
Training checks compare MSE and MAE with manually calculated answers, verify
batch-size weighting, optimize all four model families and restore both model
and AdamW state. Two-process tests check sample shards, synchronized real and
complex updates, and distributed validation means. Import-boundary tests ensure
models work without optional dependencies and layers do not import complete models.
Experiment checks cover strict JSON requests, exact saved-role pair selection,
data isolation, owned generation and independent imports, refusal of
corrupt or mismatched data, real optimizer controls and saved run artifacts.
The direct module command is checked with two CPU ranks, including one shared
generation and validation scores over unique pairs. Launcher checks cover
actual `torchrun`, an explicit Lightning environment under inherited Slurm
variables, and two node ranks simulated on one host. Slurm selection and GPU
visibility rules are checked with mocked environments/hardware; a real Slurm
allocation, separate physical hosts and GPU/NCCL execution remain unverified.
