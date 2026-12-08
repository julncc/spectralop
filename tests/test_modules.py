"""Check optional dependencies and the direction of module imports."""

from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(ROOT))


class ModuleOrganizationTests(unittest.TestCase):
    def run_isolated(self, code):
        result = subprocess.run(
            [
                sys.executable,
                "-I",
                "-B",
                "-c",
                f"import sys\nsys.path.insert(0, {str(ROOT)!r})\n" + code,
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_model_imports_work_without_optional_dependencies(self):
        """This test aims to verify that importing and constructing models does not require Lightning, Datum or Matplotlib.

        Test ID: M01b
        Given: A fresh interpreter whose import finder raises ImportError for lightning, pytorch_lightning, datum and matplotlib.
        When: Import the public model builders and construct a small FNO.
        Expect: Construction succeeds and spectralop.training has not been imported.
        Why: Optional training, data generation and plotting must not become dependencies of reusable model construction.
        """
        self.run_isolated("""
import importlib.abc
class BlockOptional(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('lightning', 'pytorch_lightning', 'datum', 'matplotlib'):
            raise ImportError('optional dependency blocked: ' + fullname)
sys.meta_path.insert(0, BlockOptional())
from spectralop.models import build_fno, build_sno, build_lsno, build_lfno, with_unet
model = build_fno(in_channels=1, out_channels=1, hidden_channels=4, n_modes=(4, 4), n_layers=1)
assert 'spectralop.training' not in sys.modules
""")

    def test_layer_imports_do_not_load_models(self):
        """This test aims to verify that reusable layers do not import complete Spectralop models.

        Test ID: M01c
        Given: A fresh interpreter with no Spectralop modules loaded.
        When: Import the shearlet bank, SNO convolution, periodic transport and local U-Net modules.
        Expect: No spectralop.models or spectralop.training module appears in sys.modules.
        Why: Reusing a layer must not depend on an unrelated complete model or training adapter.
        """
        self.run_isolated("""
from spectralop.layers import shearlet_bank, sno_convolution, transport, local_unet
assert not any(name == 'spectralop.models' or name.startswith('spectralop.models.')
               or name == 'spectralop.training' or name.startswith('spectralop.training.')
               for name in sys.modules)
""")


if __name__ == "__main__":
    unittest.main()
