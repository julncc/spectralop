"""Independent Fourier oracles for the pinned neuralop dependency."""

import math
import unittest

from neuralop.layers.spectral_convolution import SpectralConv
import torch


def unit_multiplier(shape, n_modes=None):
    layer = SpectralConv(1, 1, n_modes or shape, bias=False)
    with torch.no_grad():
        layer.weight.tensor.fill_(1)
    return layer


def plane_wave(height, width, kx, ky):
    x = torch.arange(height, dtype=torch.float32)[:, None] / height
    y = torch.arange(width, dtype=torch.float32)[None, :] / width
    return torch.cos(2 * math.pi * (kx * x + ky * y))[None, None]


class FourierBackendTests(unittest.TestCase):
    def test_full_band_unit_multiplier_preserves_known_modes(self):
        """This test aims to verify that native SpectralConv preserves known Fourier modes when all coefficients equal one.

        Test ID: F01a
        Given: Constant, signed oblique and Nyquist waves on 8x10 and 8x11 grids, with a full-band unit multiplier and no bias.
        When: Apply the native Fourier layer to each wave.
        Expect: Every output equals its supplied analytical wave within float32 roundoff.
        Why: Native-model equality alone could reproduce a backend frequency-shift bug; these values have an independent physical answer.
        """
        for shape in ((8, 10), (8, 11)):
            modes = [(0, 0), (1, 2), (-2, 1), (4, 0)]
            if shape[1] % 2 == 0:
                modes.append((0, shape[1] // 2))
            layer = unit_multiplier(shape)
            for kx, ky in modes:
                with self.subTest(shape=shape, mode=(kx, ky)):
                    x = plane_wave(*shape, kx, ky)
                    torch.testing.assert_close(layer(x), x, rtol=2e-6, atol=2e-6)

    def test_cropped_multiplier_removes_an_outside_mode(self):
        """This test aims to verify that native SpectralConv removes a wave beyond the declared Fourier bandwidth.

        Test ID: F01b
        Given: A retained (1,1) wave plus an outside (3,1) or (1,3) wave on an 8x11 grid, with n_modes=(3,5).
        When: Apply a unit multiplier restricted to that bandwidth for each outside wave separately.
        Expect: Only cos(2*pi*(x+y)) remains within float32 roundoff.
        Why: Each spatial axis must enforce its declared bandwidth; excluding a wave outside both axes would not detect a missing crop on one axis.
        """
        retained = plane_wave(8, 11, 1, 1)
        for kx, ky in ((3, 1), (1, 3)):
            with self.subTest(outside_mode=(kx, ky)):
                outside = plane_wave(8, 11, kx, ky)
                actual = unit_multiplier((8, 11), (3, 5))(retained + 0.4 * outside)
                torch.testing.assert_close(actual, retained, rtol=2e-6, atol=2e-6)

    def test_identity_multiplier_has_the_analytical_input_gradient(self):
        """This test aims to verify that native SpectralConv differentiates the full-band identity map correctly.

        Test ID: F01c
        Given: An 8x11 plane wave and a unit multiplier with no bias.
        When: Differentiate the mean squared output with respect to the input.
        Expect: The input gradient equals 2*x divided by the number of input entries.
        Why: A finite gradient alone does not establish the derivative needed to learn spectral layers.
        """
        x = plane_wave(8, 11, 1, 2).requires_grad_()
        unit_multiplier((8, 11))(x).square().mean().backward()
        torch.testing.assert_close(
            x.grad, 2 * x.detach() / x.numel(), rtol=2e-6, atol=2e-6
        )


if __name__ == "__main__":
    unittest.main()
