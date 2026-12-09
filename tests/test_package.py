"""Build and install the package before checking its public numerical result."""

import os
from email import message_from_bytes
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def run_python(code, directory):
    environment = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c", code],
        cwd=directory,
        env=environment,
        capture_output=True,
        text=True,
        timeout=120,
    )
    if result.returncode:
        raise AssertionError(result.stdout + result.stderr)
    return result.stdout


class PackageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="spectralop-release-")
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.directory = Path(cls.temporary.name)
        checkout = cls.directory / "checkout"
        shutil.copytree(
            ROOT,
            checkout,
            ignore=shutil.ignore_patterns("__pycache__", "*.egg-info", "build", "dist"),
        )
        run_python(
            "from setuptools.build_meta import build_wheel, build_sdist\n"
            "build_wheel('dist')\nbuild_sdist('dist')\n",
            checkout,
        )
        cls.wheel = next((checkout / "dist").glob("*.whl"))
        cls.sdist = next((checkout / "dist").glob("*.tar.gz"))
        unpacked = cls.directory / "unpacked"
        with tarfile.open(cls.sdist) as archive:
            # This archive was just built from the temporary package checkout.
            for member in archive.getmembers():
                if member.isfile():
                    destination = unpacked / member.name
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    with archive.extractfile(member) as source:
                        destination.write_bytes(source.read())
        rebuilt = next(unpacked.iterdir())
        run_python(
            "from setuptools.build_meta import build_wheel\nbuild_wheel('dist')",
            rebuilt,
        )
        cls.rebuilt_wheel = next((rebuilt / "dist").glob("*.whl"))

    def install_wheel(self, wheel, label):
        """Install a locally built artifact into an isolated import directory."""
        site = self.directory / label
        result = subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "pip",
                "install",
                "--no-deps",
                "--no-index",
                "--no-cache-dir",
                "--target",
                str(site),
                str(wheel),
            ],
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return site

    def check_installed_output(
        self, wheel, label, *, module="models.backbone", factory="build_operator"
    ):
        site = self.install_wheel(wheel, label)
        run_python(
            f"""
import sys
from pathlib import Path
sys.path.insert(0, {str(site)!r})
import torch
from neuralop.models import FNO
import spectralop.{module}
from spectralop.{module} import {factory}
assert Path(spectralop.{module}.__file__).is_relative_to(Path({str(site)!r}))
options = dict(in_channels=2, out_channels=1, hidden_channels=4,
               n_modes=(4, 4), n_layers=2)
torch.manual_seed(17)
actual = {factory}(**options)
torch.manual_seed(17)
expected = FNO(**options, norm=None, lifting_channel_ratio=0)
x = torch.arange(2*8*9, dtype=torch.float32).reshape(1, 2, 8, 9) / 100
torch.testing.assert_close(actual(x), expected(x), rtol=0, atol=0)
""",
            self.directory,
        )

    def check_installed_bank(self, wheel, label):
        site = self.install_wheel(wheel, label)
        run_python(
            f"""
import sys
from pathlib import Path
sys.path.insert(0, {str(site)!r})
import torch
import spectralop.layers.shearlet_bank
from spectralop.layers.shearlet_bank import build_shearlet_bank
assert Path(spectralop.layers.shearlet_bank.__file__).is_relative_to(Path({str(site)!r}))
# The log-radius lowpass is one at radius 1 and zero at radius 2.
# Its constant basis term is the squared window at both frequencies.
bank = build_shearlet_bank((8, 8), shears=(1,))
expected = torch.tensor([1.0, 0.0])
torch.testing.assert_close(bank.windows[0, 0, 1:3], expected, rtol=0, atol=0)
torch.testing.assert_close(bank.basis[0, 0, 0, 1:3], expected.to(torch.complex64),
                           rtol=0, atol=0)
""",
            self.directory,
        )

    def check_installed_sno_layer(self, wheel, label):
        site = self.install_wheel(wheel, label)
        run_python(
            f"""
import sys
from pathlib import Path
sys.path.insert(0, {str(site)!r})
import torch
import spectralop.layers.sno_convolution
from spectralop.layers.sno_convolution import SNOConv2d
assert Path(spectralop.layers.sno_convolution.__file__).is_relative_to(Path({str(site)!r}))
layer = SNOConv2d(2, 2, (7, 9), size=(7, 9), shears=(1, 2))
with torch.no_grad():
    layer.weight.zero_()
    layer.weight[:, 0] = torch.eye(2)
x = torch.arange(2*7*9, dtype=torch.float32).reshape(1, 2, 7, 9) / 100
torch.testing.assert_close(layer(x), x, rtol=2e-6, atol=5e-7)
""",
            self.directory,
        )

    def check_installed_sno_model(self, wheel, label):
        site = self.install_wheel(wheel, label)
        run_python(
            f"""
import sys
from pathlib import Path
from functools import partial
sys.path.insert(0, {str(site)!r})
import torch
from neuralop.models import FNO
import spectralop.layers.sno_convolution
import spectralop.models.sno
from spectralop.layers.sno_convolution import SNOConv2d
from spectralop.models.sno import build_sno
assert Path(spectralop.layers.sno_convolution.__file__).is_relative_to(Path({str(site)!r}))
assert Path(spectralop.models.sno.__file__).is_relative_to(Path({str(site)!r}))
options = dict(in_channels=2, out_channels=1, hidden_channels=4, n_layers=2)
torch.manual_seed(17)
actual = build_sno(**options, size=(8, 9), shears=(1, 2))
torch.manual_seed(17)
expected = FNO(**options, n_modes=(8, 9), norm=None, lifting_channel_ratio=0,
               conv_module=partial(SNOConv2d, size=(8, 9), shears=(1, 2)))
x = torch.arange(2*8*9, dtype=torch.float32).reshape(1, 2, 8, 9) / 100
torch.testing.assert_close(actual(x), expected(x), rtol=0, atol=0)
""",
            self.directory,
        )

    def check_installed_transport(self, wheel, label):
        site = self.install_wheel(wheel, label)
        run_python(
            f"""
import sys
from pathlib import Path
sys.path.insert(0, {str(site)!r})
import torch
import spectralop.layers.transport
from spectralop.layers.transport import (
    identity_grid, periodic_sample, compose_displacements, exp_velocity,
)
assert Path(spectralop.layers.transport.__file__).is_relative_to(Path({str(site)!r}))
field = torch.arange(80, dtype=torch.float64).reshape(1, 1, 8, 10)
velocity = torch.zeros(1, 2, 8, 10, dtype=torch.float64)
velocity[:, 0] = 2 / 10
displacement = compose_displacements(exp_velocity(velocity), torch.zeros_like(velocity))
grid = identity_grid(field) + displacement.permute(0, 2, 3, 1)
actual = periodic_sample(field, grid, mode='bicubic')
torch.testing.assert_close(actual, torch.roll(field, -1, -1), rtol=0, atol=2e-12)
""",
            self.directory,
        )

    def test_wheel_preserves_native_fno_output(self):
        """This test aims to verify that the installed wheel produces the same values as the declared native FNO architecture.

        Test ID: P01a
        Given: A wheel built from the package, installed outside the checkout, and an index-coded 8x9 input.
        When: Construct spectralop.models.backbone.build_operator and native FNO with one affine lift and no normalization, using seed 17 and identical dimensions.
        Expect: Their outputs are exactly equal when importing only the installed package.
        Why: Source-tree tests cannot detect a wheel missing the public implementation or packaging stale code.
        """
        self.check_installed_output(self.wheel, "wheel-site")

    def test_source_archive_rebuild_preserves_native_fno_output(self):
        """This test aims to verify that a wheel rebuilt from the source archive preserves the public operator's numerical result.

        Test ID: P01b
        Given: The source archive unpacked outside the checkout and rebuilt into an installed wheel.
        When: Compare spectralop.models.backbone.build_operator and native FNO with one affine lift and no normalization, using identical seed, dimensions and an 8x9 input.
        Expect: Their outputs are exactly equal using the rebuilt installation.
        Why: A working direct wheel does not prove the source archive contains everything needed to rebuild it.
        """
        self.check_installed_output(self.rebuilt_wheel, "sdist-site")

    def test_source_archive_contains_policy_and_test_rationales(self):
        """This test aims to verify that the source archive includes the project's correctness documentation and executable checks.

        Test ID: P01c
        Given: The newly built source archive.
        When: Inspect its member paths relative to the archive root.
        Expect: README, project plan, code policy, test guide, case catalog and every test module are present.
        Why: A distributed source release must retain the evidence and rationale needed to review or rerun its checks.
        """
        required = {
            "README.md",
            "PROJECT.md",
            "CODEPOLICY.md",
            "tests/README.md",
            "tests/CASES.md",
        }
        required.update(
            str(path.relative_to(ROOT)) for path in (ROOT / "tests").glob("test_*.py")
        )
        with tarfile.open(self.sdist) as archive:
            names = {
                str(Path(name).relative_to(Path(name).parts[0]))
                for name in archive.getnames()
            }
        self.assertFalse(required - names, required - names)

    def test_wheel_preserves_build_fno_output(self):
        """This test aims to verify that build_fno works from the installed wheel.

        Test ID: P02a
        Given: A wheel installed outside the checkout and an index-coded 8x9 input.
        When: Construct build_fno and native FNO with one affine lift and no normalization, using seed 17 and identical dimensions.
        Expect: Their outputs are exactly equal using spectralop.models.fno from the installation.
        Why: The model module must be included in the wheel and retain its numerical behavior.
        """
        self.check_installed_output(
            self.wheel,
            "fno-wheel-site",
            module="models.fno",
            factory="build_fno",
        )

    def test_source_archive_rebuild_preserves_build_fno_output(self):
        """This test aims to verify that build_fno works after rebuilding the source archive.

        Test ID: P02b
        Given: The source archive rebuilt into a wheel and installed outside the checkout.
        When: Compare build_fno and native FNO with one affine lift and no normalization, using seed 17 and an index-coded 8x9 input.
        Expect: Their outputs are exactly equal using spectralop.models.fno from the rebuilt installation.
        Why: A source release must contain the model module and its dependencies so rebuilding preserves behavior.
        """
        self.check_installed_output(
            self.rebuilt_wheel,
            "fno-sdist-site",
            module="models.fno",
            factory="build_fno",
        )

    def test_wheel_preserves_shearlet_bank_landmarks(self):
        """This test aims to verify that installed build_shearlet_bank retains its log-radius lowpass.

        Test ID: P03a
        Given: A locally built wheel installed outside the checkout.
        When: Build a bank with shears=(1,) on an 8x8 grid.
        Expect: The lowpass window and its constant basis term equal one at radius 1 and zero at radius 2.
        Why: Packaging must preserve the analytical lowpass and the basis used by the spectral layer.
        """
        self.check_installed_bank(self.wheel, "bank-wheel-site")

    def test_source_archive_rebuild_preserves_shearlet_bank_landmarks(self):
        """This test aims to verify that build_shearlet_bank retains its log-radius lowpass after a source rebuild.

        Test ID: P03b
        Given: A wheel rebuilt from the source archive and installed outside the checkout.
        When: Build a bank with shears=(1,) on an 8x8 grid.
        Expect: The lowpass window and its constant basis term equal one at radius 1 and zero at radius 2.
        Why: The source artifact must rebuild the analytical lowpass and its corresponding spectral basis.
        """
        self.check_installed_bank(self.rebuilt_wheel, "bank-sdist-site")

    def test_wheel_preserves_sno_identity(self):
        """This test aims to verify that installed SNOConv2d reproduces an input with identity weights.

        Test ID: P04a
        Given: A directly built wheel installed outside the checkout and a two-channel 7x9 input.
        When: Set every constant-basis matrix to identity and all other matrices to zero.
        Expect: The installed layer returns the input within float32 FFT roundoff.
        Why: A wheel must contain the SNO bank, basis and layer needed for the known identity multiplier.
        """
        self.check_installed_sno_layer(self.wheel, "sno-wheel-site")

    def test_source_archive_rebuild_preserves_sno_identity(self):
        """This test aims to verify that SNOConv2d retains identity behavior after a source rebuild.

        Test ID: P04b
        Given: A source archive rebuilt and installed outside the checkout and a two-channel 7x9 input.
        When: Set each constant-basis matrix to identity and the remaining matrices to zero.
        Expect: The installed layer returns the input within float32 FFT roundoff.
        Why: A source release must rebuild all SNO numerical components, including odd-width handling.
        """
        self.check_installed_sno_layer(self.rebuilt_wheel, "sno-sdist-site")

    def test_wheel_preserves_sno_model_output(self):
        """This test aims to verify that installed build_sno matches an explicitly constructed neuralop model.

        Test ID: P04c
        Given: A directly built wheel, two equally seeded models with SNO layers and an 8x9 input.
        When: Compare build_sno with native FNO configured with the same SNO factory, one affine lift and no normalization.
        Expect: Predictions are exactly equal using the installed package.
        Why: Packaging must preserve the complete public SNO model construction, not just the standalone layer.
        """
        self.check_installed_sno_model(self.wheel, "sno-model-wheel-site")

    def test_source_archive_rebuild_preserves_sno_model_output(self):
        """This test aims to verify that build_sno matches neuralop after rebuilding its source archive.

        Test ID: P04d
        Given: A source-rebuilt installation, two equally seeded SNO models and an 8x9 input.
        When: Compare build_sno with native FNO configured with the same SNO factory, one affine lift and no normalization.
        Expect: Predictions are exactly equal using the rebuilt package.
        Why: Rebuilding a source release must retain the public model factory and its integration settings.
        """
        self.check_installed_sno_model(self.rebuilt_wheel, "sno-model-sdist-site")

    def test_wheel_preserves_periodic_transport(self):
        """This test aims to verify that installed transport functions produce a one-pixel periodic translation.

        Test ID: P05a
        Given: A wheel installed outside the checkout, an index-coded 8x10 float64 field and constant x velocity 2/10.
        When: Exponentiate the velocity, compose with identity displacement and sample bicubically at the resulting map.
        Expect: The installed functions shift every row left by one pixel, wrapping the first column to the last.
        Why: A wheel must include the numerical transport module and preserve its coordinate convention; tolerance 2e-12 allows interpolation roundoff.
        """
        self.check_installed_transport(self.wheel, "transport-wheel-site")

    def test_source_archive_rebuild_preserves_periodic_transport(self):
        """This test aims to verify that a source-rebuilt installation preserves a one-pixel periodic translation.

        Test ID: P05b
        Given: A wheel rebuilt from the source archive, an index-coded 8x10 float64 field and constant x velocity 2/10.
        When: Use the installed exponentiation, composition and bicubic sampling functions to transport the field.
        Expect: Every row shifts left by one pixel with periodic wrapping, within absolute tolerance 2e-12.
        Why: A direct wheel passing does not prove the source archive can rebuild the same transport implementation.
        """
        self.check_installed_transport(self.rebuilt_wheel, "transport-sdist-site")

    def check_installed_predictor(self, wheel, label):
        """Exercise zero-velocity initialization outside the source checkout."""
        site = self.install_wheel(wheel, label)
        run_python(
            f"""
import sys
from pathlib import Path
sys.path.insert(0, {str(site)!r})
import torch
import spectralop.models.transport_predictor
from spectralop.models.transport_predictor import StreamFunctionPredictor
assert Path(spectralop.models.transport_predictor.__file__).is_relative_to(Path({str(site)!r}))
predictor = StreamFunctionPredictor(in_channels=2, hidden_channels=4,
    n_modes=(4, 4), n_layers=1, n_streams=3)
x = torch.arange(2*8*9, dtype=torch.float32).reshape(1, 2, 8, 9) / 100
torch.testing.assert_close(predictor(x), torch.zeros(1, 3, 2, 8, 9), rtol=0, atol=0)
""",
            self.directory,
        )

    def test_wheel_preserves_predictor_zero_velocities(self):
        """This test aims to verify that the installed predictor starts with three zero velocities.

        Test ID: P06a
        Given: A directly built wheel installed outside the checkout and an index-coded two-channel 8x9 field.
        When: Construct StreamFunctionPredictor with three streams and evaluate the field.
        Expect: Its output equals a zero tensor of shape (1,3,2,8,9) exactly.
        Why: The wheel must include the predictor and its dependency changes needed to start subsequent transport at identity.
        """
        self.check_installed_predictor(self.wheel, "predictor-wheel-site")

    def test_source_archive_rebuild_preserves_predictor_zero_velocities(self):
        """This test aims to verify that a source-rebuilt predictor starts with three zero velocities.

        Test ID: P06b
        Given: A wheel rebuilt from the source archive and an index-coded two-channel 8x9 field.
        When: Evaluate a newly constructed three-stream predictor from the installed artifact.
        Expect: Its output equals a zero tensor of shape (1,3,2,8,9) exactly.
        Why: A working direct wheel does not prove the source archive contains the predictor and can rebuild its initialization behavior.
        """
        self.check_installed_predictor(self.rebuilt_wheel, "predictor-sdist-site")

    def check_installed_lsno(self, wheel, label):
        """Exercise explicit residual selection from an isolated installation."""
        site = self.install_wheel(wheel, label)
        run_python(
            f"""
import sys
from pathlib import Path
sys.path.insert(0, {str(site)!r})
import torch
import spectralop.models.lagrangian
from spectralop.models.lagrangian import build_lsno
assert Path(spectralop.models.lagrangian.__file__).is_relative_to(Path({str(site)!r}))
model = build_lsno(in_channels=3, out_channels=2, hidden_channels=4,
    size=(8, 9), residual_channels=(2, 0), shears=(1,), n_layers=1,
    predictor_hidden_channels=4, predictor_n_modes=(4, 4), predictor_n_layers=1)
x = torch.arange(3*8*9, dtype=torch.float32).reshape(1, 3, 8, 9) / 100
torch.testing.assert_close(model(x), x[:, (2, 0)], rtol=2e-6, atol=2e-6)
""",
            self.directory,
        )

    def test_wheel_preserves_lsno_residual_channels(self):
        """This test aims to verify that installed build_lsno starts with the requested residual channels.

        Test ID: P07a
        Given: A directly built wheel installed outside the checkout and a three-channel 8x9 input.
        When: Build an LSNO with two outputs and residual_channels=(2,0), then predict.
        Expect: Output channels equal input channels 2 and 0 within float32 interpolation tolerance 2e-6.
        Why: The wheel must include the complete transport and SNO assembly and preserve the explicit channel convention.
        """
        self.check_installed_lsno(self.wheel, "lsno-wheel-site")

    def test_source_archive_rebuild_preserves_lsno_residual_channels(self):
        """This test aims to verify that a source-rebuilt LSNO retains its explicit residual channels.

        Test ID: P07b
        Given: A wheel rebuilt from the source archive and a three-channel 8x9 input.
        When: Use installed build_lsno with residual_channels=(2,0) and predict before training.
        Expect: Output channels equal input channels 2 and 0 within float32 interpolation tolerance 2e-6.
        Why: A source release must rebuild the complete LSNO and its dependencies with the same observable initialization.
        """
        self.check_installed_lsno(self.rebuilt_wheel, "lsno-sdist-site")

    def check_installed_lfno(self, wheel, label):
        """Exercise native Fourier correction from an isolated installation."""
        site = self.install_wheel(wheel, label)
        run_python(
            f"""
import sys
from pathlib import Path
sys.path.insert(0, {str(site)!r})
import torch
from neuralop.layers.spectral_convolution import SpectralConv
import spectralop.models.lagrangian
from spectralop.models.lagrangian import build_lfno
assert Path(spectralop.models.lagrangian.__file__).is_relative_to(Path({str(site)!r}))
model = build_lfno(in_channels=3, out_channels=2, hidden_channels=4,
    size=(8, 9), n_modes=(4, 6), residual_channels=(2, 0), n_layers=1,
    predictor_hidden_channels=4, predictor_n_modes=(4, 4), predictor_n_layers=1)
assert all(type(layer) is SpectralConv for layer in model.core.fno_blocks.convs)
with torch.no_grad():
    model.core.projection.fcs[-1].bias.copy_(torch.tensor([0.25, -0.5]))
x = torch.arange(3*8*9, dtype=torch.float32).reshape(1, 3, 8, 9) / 100
expected = x[:, (2, 0)] + torch.tensor([0.25, -0.5])[None, :, None, None]
torch.testing.assert_close(model(x), expected, rtol=2e-6, atol=2e-6)
""",
            self.directory,
        )

    def test_wheel_preserves_lfno_fourier_correction(self):
        """This test aims to verify that installed build_lfno adds a native Fourier correction to its explicit residual.

        Test ID: P08a
        Given: A directly built wheel installed outside the checkout and a three-channel 8x9 field.
        When: Build LFNO with residual_channels=(2,0) and set its final correction biases to (0.25,-0.5).
        Expect: The core contains native SpectralConv layers and the prediction equals selected input channels plus those biases within tolerance 2e-6.
        Why: Packaging must expose the Fourier-core builder and preserve its complete residual-correction computation.
        """
        self.check_installed_lfno(self.wheel, "lfno-wheel-site")

    def test_source_archive_rebuild_preserves_lfno_fourier_correction(self):
        """This test aims to verify that a source-rebuilt LFNO retains its native Fourier correction and residual computation.

        Test ID: P08b
        Given: A wheel rebuilt from the source archive and a three-channel 8x9 field.
        When: Use installed build_lfno with residual_channels=(2,0) and correction biases (0.25,-0.5).
        Expect: Its correction layers are native SpectralConv and its prediction equals input channels 2 and 0 plus those biases within tolerance 2e-6.
        Why: A source release must rebuild the Fourier-core Lagrangian model with the same observable behavior as the direct wheel.
        """
        self.check_installed_lfno(self.rebuilt_wheel, "lfno-sdist-site")

    def check_installed_unet(self, wheel, label):
        """Check a constant local correction through the installed U/IU block."""
        site = self.install_wheel(wheel, label)
        run_python(
            f"""
import math
import sys
from pathlib import Path
sys.path.insert(0, {str(site)!r})
import torch
import spectralop.layers.local_unet
import spectralop.models.unet
from spectralop.models.fno import build_fno
from spectralop.models.unet import with_unet
assert Path(spectralop.layers.local_unet.__file__).is_relative_to(Path({str(site)!r}))
assert Path(spectralop.models.unet.__file__).is_relative_to(Path({str(site)!r}))
x = torch.arange(4*8*9, dtype=torch.float32).reshape(1,4,8,9) / 100
for variant in ('u', 'iu'):
    base = build_fno(in_channels=1, out_channels=1, hidden_channels=4,
                     n_modes=(4,4), n_layers=1)
    options = {{}} if variant == 'u' else dict(iterations=3, delta=0.25)
    model = with_unet(base, variant=variant, unet_levels=1, **options)
    blocks = model.fno_blocks
    with torch.no_grad():
        for parameter in blocks.parameters():
            parameter.zero_()
        blocks.unets[0].projection.bias.fill_(2)
    actual = x
    for index in range(blocks.n_layers):
        actual = blocks(actual, index)
    # GELU(2) = 2*Phi(2) = 1+erf(sqrt(2)); no network helper in this answer.
    constant = 1 + math.erf(math.sqrt(2))
    expected = torch.full_like(x, constant) if variant == 'u' else x + 0.75*constant
    torch.testing.assert_close(actual, expected, rtol=2e-6, atol=5e-7)
""",
            self.directory,
        )

    def test_wheel_preserves_unet_updates(self):
        """This test aims to verify that installed with_unet computes the U and IU updates.

        Test ID: P09a
        Given: A directly built wheel installed outside the checkout, zero K/W weights and a U-Net returning constant two.
        When: Evaluate one U update or three IU updates with delta=0.25 on a known hidden field x.
        Expect: U equals GELU(2), and IU equals x+0.75*GELU(2), within tolerance 2e-6 relative and 5e-7 absolute.
        Why: The released module must include the local branch and preserve the documented equations independently of the checkout.
        """
        self.check_installed_unet(self.wheel, "unet-wheel-site")

    def test_source_archive_rebuild_preserves_unet_updates(self):
        """This test aims to verify that source-rebuilt with_unet computes the U and IU updates.

        Test ID: P09b
        Given: A source-rebuilt wheel installed outside the checkout, zero K/W weights and a U-Net returning constant two.
        When: Evaluate one U update or three IU updates with delta=0.25 on a known hidden field x.
        Expect: U equals GELU(2), and IU equals x+0.75*GELU(2), within tolerance 2e-6 relative and 5e-7 absolute.
        Why: The source archive must rebuild the complete enhancement with the same numerical contract as the wheel.
        """
        self.check_installed_unet(self.rebuilt_wheel, "unet-sdist-site")

    def check_installed_shearlet_plot(self, wheel, label):
        """Render a full-band coverage oracle through an installed artifact."""
        site = self.install_wheel(wheel, label)
        run_python(
            f"""
import os
import sys
from pathlib import Path
os.environ['MPLBACKEND'] = 'Agg'
os.environ['MPLCONFIGDIR'] = {str(self.directory / 'mpl-cache')!r}
sys.path.insert(0, {str(site)!r})
import numpy as np
import matplotlib.pyplot as plt
import spectralop.visualization
from spectralop.layers.shearlet_bank import build_shearlet_bank
from spectralop.visualization import plot_shearlet_bank
assert Path(spectralop.visualization.__file__).is_relative_to(Path({str(site)!r}))
bank = build_shearlet_bank((3,5), shears=())
figure, axes = plot_shearlet_bank(bank, size=(3,5))
np.testing.assert_array_equal(axes[1].images[0].get_array(), np.ones((3,5)))
figure.canvas.draw()
plt.close(figure)
""",
            self.directory,
        )

    def test_wheel_plots_unit_shearlet_coverage(self):
        """This test aims to verify that installed plot_shearlet_bank displays a full-band window's unit coverage.

        Test ID: P10a
        Given: A directly built wheel installed outside the checkout and one full-band window on a 3 by 5 grid.
        When: Plot its coverage and render the canvas with the noninteractive Agg backend.
        Expect: Every pixel in the centered coverage image equals one exactly.
        Why: The plotting module must be included in the wheel and preserve the numerical image produced from the bank.
        """
        self.check_installed_shearlet_plot(self.wheel, "plot-wheel-site")

    def test_source_archive_rebuild_plots_unit_shearlet_coverage(self):
        """This test aims to verify that source-rebuilt plot_shearlet_bank displays a full-band window's unit coverage.

        Test ID: P10b
        Given: A source-rebuilt wheel installed outside the checkout and one full-band window on a 3 by 5 grid.
        When: Plot its coverage and render the canvas with the noninteractive Agg backend.
        Expect: Every pixel in the centered coverage image equals one exactly.
        Why: A source release must rebuild the visualizer with the same observable frequency coverage as the direct wheel.
        """
        self.check_installed_shearlet_plot(self.rebuilt_wheel, "plot-sdist-site")

    def test_release_metadata_declares_matplotlib_for_visualization_and_training(self):
        """This test aims to verify that the package requests Matplotlib through its visualization and training extras.

        Test ID: P10c
        Given: The directly built wheel and the wheel rebuilt from the source archive.
        When: Read each artifact's distribution dependency metadata.
        Expect: Matplotlib >=3.8 is conditional on visualization or training, with no unconditional plotting dependency.
        Why: Training runs must be able to save loss plots while model-only installations remain independent of plotting.
        """
        for wheel in (self.wheel, self.rebuilt_wheel):
            with self.subTest(wheel=wheel):
                with zipfile.ZipFile(wheel) as archive:
                    path = next(
                        name
                        for name in archive.namelist()
                        if name.endswith(".dist-info/METADATA")
                    )
                    metadata = message_from_bytes(archive.read(path))
                self.assertIn("visualization", metadata.get_all("Provides-Extra", []))
                requirements = [
                    item
                    for item in metadata.get_all("Requires-Dist", [])
                    if item.startswith("matplotlib")
                ]
                self.assertCountEqual(requirements, [
                    'matplotlib>=3.8; extra == "visualization"',
                    'matplotlib>=3.8; extra == "training"',
                ])

    def check_installed_training(self, wheel, label):
        site = self.install_wheel(wheel, label)
        run_python(
            f"""
import sys
from pathlib import Path
sys.path.insert(0, {str(site)!r})
import lightning.pytorch as pl
import torch
from torch.utils.data import DataLoader, TensorDataset
from spectralop.models.fno import build_fno
from spectralop.training import OperatorModule
import spectralop.training.module
assert Path(spectralop.training.module.__file__).is_relative_to(Path({str(site)!r}))
torch.set_num_threads(1)
torch.manual_seed(31)
model = build_fno(in_channels=1, out_channels=1, hidden_channels=4,
                  n_modes=(4, 4), n_layers=1)
module = OperatorModule(model, optimizer={{"lr": 0.01}})
x = torch.randn(4, 1, 8, 8)
y = 0.5 * x
loader = DataLoader(TensorDataset(x, y), batch_size=2)
before = (module(x) - y).square().mean().item()
trainer = pl.Trainer(accelerator='cpu', devices=1, precision='32-true',
    max_epochs=3, logger=False, enable_checkpointing=False,
    enable_progress_bar=False, enable_model_summary=False, num_sanity_val_steps=0)
trainer.fit(module, train_dataloaders=loader)
after = (module(x) - y).square().mean().item()
assert after < before, (before, after)
""",
            self.directory,
        )

    def test_wheel_supports_lightning_optimization(self):
        """This test aims to verify that the installed training adapter can optimize a model imported from the models subpackage.

        Test ID: P11a
        Given: A directly built wheel installed outside the checkout and four fixed 8x8 input/target pairs.
        When: Train a one-layer FNO with OperatorModule and a CPU Lightning Trainer for three epochs.
        Expect: Mean squared prediction error decreases.
        Why: Packaging must include the organized model and optional training modules needed for actual optimization.
        """
        self.check_installed_training(self.wheel, "training-wheel-site")

    def test_source_rebuild_supports_lightning_optimization(self):
        """This test aims to verify that the source archive rebuild retains the working training adapter.

        Test ID: P11b
        Given: A wheel rebuilt from the source archive, installed outside the checkout, and four fixed 8x8 pairs.
        When: Train the public FNO through OperatorModule on CPU for three epochs.
        Expect: Mean squared prediction error decreases.
        Why: A source release must rebuild the training and model subpackages needed to repeat training.
        """
        self.check_installed_training(self.rebuilt_wheel, "training-sdist-site")

    def test_training_extra_declares_distributed_dependencies(self):
        """This test aims to verify that Lightning and the complex-DDP PyTorch minimum are declared in the optional training extra.

        Test ID: P11c
        Given: The directly built wheel and source-rebuilt wheel.
        When: Read each artifact's dependency metadata.
        Expect: Lightning >=2.6,<3 and torch>=2.10 are conditional on the training extra, while the base torch>=2.6 contract remains.
        Why: Model-only users do not need Lightning, and distributed training must not silently install a backend predating the native complex-parameter fix.
        """
        from packaging.requirements import Requirement

        for wheel in (self.wheel, self.rebuilt_wheel):
            with self.subTest(wheel=wheel):
                with zipfile.ZipFile(wheel) as archive:
                    path = next(
                        name
                        for name in archive.namelist()
                        if name.endswith(".dist-info/METADATA")
                    )
                    metadata = message_from_bytes(archive.read(path))
                requirements = [
                    Requirement(value)
                    for value in metadata.get_all("Requires-Dist", [])
                ]
                lightning = [item for item in requirements if item.name == "lightning"]
                self.assertEqual(len(lightning), 1)
                self.assertEqual(str(lightning[0].specifier), "<3,>=2.6")
                self.assertEqual(str(lightning[0].marker), 'extra == "training"')
                torch_requirements = {
                    (str(item.specifier), str(item.marker))
                    for item in requirements
                    if item.name == "torch"
                }
                self.assertEqual(
                    torch_requirements,
                    {(">=2.6", "None"), (">=2.10", 'extra == "training"')},
                )

    def check_installed_experiment(self, wheel, label):
        site = self.install_wheel(wheel, label)
        run_python(
            f"""
import sys, json
from pathlib import Path
sys.path.insert(0, {str(site)!r})
import spectralop.training.runner as runner
import spectralop.visualization.loss_curves as loss_curves
from datum.preparation import load_prepared
assert Path(runner.__file__).is_relative_to(Path({str(site)!r}))
assert Path(loss_curves.__file__).is_relative_to(Path({str(site)!r}))
root = Path({str(self.directory / label)!r})
config = {{
    "version": 1, "seed": 17, "output_dir": str(root / "run"),
    "data": {{
        "path": str(root / "data"), "fold": 0, "field": "state",
        "history": 2,
        "generate": {{
            "source": {{"source_id": "release-test", "provider": "datum",
                       "problem": "controlled_diffusion", "n_records": 3,
                       "generation_seed": 31,
                       "parameters": {{"N": 8, "T": 4, "ic_max_mode": 2}}}},
            "split": {{"policy": "group_kfold", "n_splits": 3, "seed": 43}},
        }},
    }},
    "model": {{"name": "fno", "parameters": {{"in_channels": 2, "out_channels": 1,
             "hidden_channels": 4, "n_modes": [4, 4], "n_layers": 1}}}},
    "trainer": {{"max_epochs": 1}},
}}
path = root / "experiment.json"
path.write_text(json.dumps(config))
output = runner.run_training(path)
result = json.loads((output / "result.json").read_text())
assert result["status"] == "completed" and result["global_step"] == 1
assert (output / result["best_checkpoint"]).is_file()
assert (output / "preparation.json").is_file()
assert not (root / "data").exists()
records, plan = load_prepared(output)
assert len(records) == 3 and len(plan.folds) == 3
saved = json.loads((output / "config.json").read_text())
assert saved["output_dir"] == "." and saved["data"]["path"] == "."
request = json.loads((output / "request.json").read_text())
assert request["data"]["path"] == str(root / "data")
assert result["metrics_csv"] == "metrics/metrics.csv"
assert (output / result["metrics_csv"]).is_file()
assert result["loss_plot"] == "plots/loss.png"
assert (output / result["loss_plot"]).read_bytes().startswith(bytes.fromhex("89504e470d0a1a0a"))
metadata = json.loads((output / "run.json").read_text())
assert metadata["configuration"] == saved
assert metadata["data"]["pairing"]["history"] == 2
assert metadata["data"]["sample_counts"] == {{"train": 2, "val": 2}}
""",
            self.directory,
        )

    def test_wheel_runs_configured_generation_and_training(self):
        """This test aims to verify that an installed wheel generates missing data and completes configured training.

        Test ID: P12a
        Given: A directly built wheel installed outside the checkout and a JSON request for three 8x8 diffusion trajectories.
        When: Run the installed experiment runner for one FNO epoch with a saved fold and two-frame histories over all four frames.
        Expect: One self-contained bundle contains a loadable preparation, portable settings, one optimizer step, a best checkpoint, metrics and a PNG loss plot.
        Why: Source-tree tests cannot detect a release missing the experiment runner or its model/data imports.
        """
        self.check_installed_experiment(self.wheel, "experiment-wheel-site")

    def test_source_rebuild_runs_configured_generation_and_training(self):
        """This test aims to verify that rebuilding a source archive retains the working experiment runner.

        Test ID: P12b
        Given: A wheel rebuilt from the source archive and a JSON request for three diffusion trajectories.
        When: Run the rebuilt installation for one FNO epoch with two-frame histories over all four trajectory frames.
        Expect: The rebuilt runner writes a self-contained preparation, portable settings, one-step result, best checkpoint, metrics and PNG loss plot.
        Why: A source release must contain the implementation needed to reproduce a configured experiment.
        """
        self.check_installed_experiment(self.rebuilt_wheel, "experiment-sdist-site")

    def test_training_extra_declares_datum_dependency(self):
        """This test aims to verify that Datum is required only by the optional training extra.

        Test ID: P12c
        Given: Directly built and source-rebuilt wheel dependency metadata.
        When: Read each Requires-Dist entry for datum.
        Expect: Exactly one datum==0.1.0.dev0 requirement conditional on the training extra.
        Why: The configured runner needs the tested preparation API while model-only installations must remain independent of data generation.
        """
        from packaging.requirements import Requirement

        for wheel in (self.wheel, self.rebuilt_wheel):
            with self.subTest(wheel=wheel):
                with zipfile.ZipFile(wheel) as archive:
                    path = next(
                        name
                        for name in archive.namelist()
                        if name.endswith(".dist-info/METADATA")
                    )
                    metadata = message_from_bytes(archive.read(path))
                requirements = [
                    Requirement(value)
                    for value in metadata.get_all("Requires-Dist", [])
                ]
                datum = [item for item in requirements if item.name == "datum"]
                self.assertEqual(len(datum), 1)
                self.assertEqual(str(datum[0].specifier), "==0.1.0.dev0")
                self.assertEqual(str(datum[0].marker), 'extra == "training"')

    def test_source_archive_contains_experiment_example(self):
        """This test aims to verify that the source archive ships the documented JSON experiment examples.

        Test ID: P12d
        Given: The source archive built from this package.
        When: Read its examples/diffusion_fno.json and examples/all_problems.json members.
        Expect: Their bytes match the documented source examples exactly.
        Why: The published single-fit and benchmark commands need their configurations after unpacking a source release.
        """
        with tarfile.open(self.sdist) as archive:
            for name in ("diffusion_fno.json", "all_problems.json"):
                member = next(
                    item for item in archive.getmembers()
                    if item.name.endswith(f"/examples/{name}")
                )
                with archive.extractfile(member) as source:
                    self.assertEqual(source.read(), (ROOT / "examples" / name).read_bytes())

    def test_installed_benchmark_expands_the_complete_matrix(self):
        """This test aims to verify that installed benchmark modules can resolve the complete example matrix.

        Test ID: P13a
        Given: A direct wheel and a source-rebuilt wheel installed outside the checkout.
        When: Import each installed benchmark module and expand all_problems.json.
        Expect: Each installation resolves 240 relative-L2 runs sharing fifteen problem preparations, four folds and ten-frame histories.
        Why: The training entry point and its internal composition imports must survive packaging.
        """
        for index, wheel in enumerate((self.wheel, self.rebuilt_wheel)):
            with self.subTest(wheel=wheel):
                site = self.install_wheel(wheel, f"benchmark-site-{index}")
                run_python(
                    f"""
import sys
from pathlib import Path
sys.path.insert(0, {str(site)!r})
from spectralop.training import benchmark
assert Path(benchmark.__file__).is_relative_to(Path({str(site)!r}))
runs = benchmark.expand_benchmark({str(ROOT / 'examples' / 'all_problems.json')!r})
assert len(runs) == 240
assert len({{run['data']['path'] for run in runs}}) == 15
assert all(run['data']['history'] == 10 for run in runs)
assert {{run['data']['fold'] for run in runs}} == {{0, 1, 2, 3}}
assert all(run['training']['loss'] == 'relative_l2' for run in runs)
""",
                    self.directory,
                )


if __name__ == "__main__":
    unittest.main()
