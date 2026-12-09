"""Real two-process Lightning fits verify sharding, updates and epoch reductions."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

_FAMILIES = ("fno", "sno", "lsno", "lfno", "u_fno", "iu_lsno")
_SCRIPT = """
import hashlib
import json
import os
from pathlib import Path

import lightning.pytorch as pl
import torch
from torch.utils.data import DataLoader, TensorDataset, DistributedSampler

from spectralop.models.fno import build_fno
from spectralop.models.sno import build_sno
from spectralop.models.lagrangian import build_lsno, build_lfno
from spectralop.training import OperatorModule
from spectralop.models.unet import with_unet

torch.set_num_threads(1)
root = Path(os.environ["SPECTRALOP_DDP_OUTPUT"])
generator = torch.Generator().manual_seed(81)
inputs = torch.randn(8, 1, 8, 8, generator=generator)
targets = 0.7 * inputs + 0.3
dataset = TensorDataset(inputs, targets)

def build(family):
    options = dict(in_channels=1, out_channels=1, hidden_channels=4, n_layers=1)
    base = family.removeprefix("iu_").removeprefix("u_")
    if base == "fno":
        model = build_fno(**options, n_modes=(4, 4))
    elif base == "sno":
        model = build_sno(**options, size=(8, 8), shears=(1,))
    else:
        options.update(size=(8, 8), residual_channels=(0,),
                       predictor_hidden_channels=4, predictor_n_modes=(4, 4),
                       predictor_n_layers=1, n_streams=1, steps=1, sigma=0.0)
        if base == "lsno":
            model = build_lsno(**options, shears=(1,))
        else:
            model = build_lfno(**options, n_modes=(4, 4))
    if family.startswith("u_"):
        model = with_unet(model, variant="u", unet_channels=2, unet_levels=1)
    elif family.startswith("iu_"):
        model = with_unet(model, variant="iu", unet_channels=2, unet_levels=1,
                          iterations=2, delta=0.5)
    return model

def digest(parameters):
    result = hashlib.sha256()
    for name, value in parameters.items():
        result.update(name.encode())
        result.update(value.detach().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()

def validation_reference(model, inputs, targets, alignment_weight, velocity_weight):
    if alignment_weight > 0 or velocity_weight > 0:
        prediction, auxiliary = model(inputs, return_aux=True)
    else:
        prediction = model(inputs)
    components = dict(
        task_loss=(prediction - targets).square().mean().item(),
        alignment_loss=0.0,
        velocity_penalty=0.0,
    )
    if alignment_weight > 0:
        aligned = auxiliary["warped"][:, model.residual_channels]
        components["alignment_loss"] = (aligned - targets).square().mean().item()
    if velocity_weight > 0:
        squared_velocities = auxiliary["velocities"].double().square()
        components["velocity_penalty"] = squared_velocities.sum(dim=1).mean().item()
    total = (components["task_loss"] +
             alignment_weight * components["alignment_loss"] +
             velocity_weight * components["velocity_penalty"])
    return total, components

class Probe(pl.Callback):
    def __init__(self, family):
        self.family = family

    def on_train_start(self, trainer, module):
        sampler = trainer.train_dataloader.sampler
        assert isinstance(sampler, DistributedSampler)
        self.indices = list(iter(sampler))
        self.initial = {name: p.detach().clone() for name, p in module.named_parameters()}

    def on_train_end(self, trainer, module):
        final = dict(module.named_parameters())
        with torch.no_grad():
            expected_validation, expected_components = validation_reference(
                module.model, inputs, targets,
                module.alignment_weight, module.velocity_weight,
            )
        complex_names = [name for name, p in final.items() if p.is_complex()]
        report = dict(
            world_size=trainer.world_size,
            indices=self.indices,
            initial=digest(self.initial), final=digest(final),
            finite=all(torch.isfinite(p).all().item() for p in final.values()),
            complex_count=len(complex_names),
            complex_changed=any(not torch.equal(self.initial[name], final[name])
                                for name in complex_names),
            steps=sorted({state["step"].item() for state in trainer.optimizers[0].state.values()}),
            validation=trainer.callback_metrics["val_loss"].item(),
            expected_validation=expected_validation,
            validation_components={
                name: trainer.callback_metrics[f"val_{name}"].item()
                for name in expected_components
            },
            expected_validation_components=expected_components,
        )
        (root / f"{self.family}-{trainer.global_rank}.json").write_text(json.dumps(report))

for family in ("fno", "sno", "lsno", "lfno", "u_fno", "iu_lsno"):
    # Distinct initialization on each rank makes initial broadcast observable.
    pl.seed_everything(47, workers=True)
    # Different initial weights test DDP broadcast; the sampling seed stays common.
    torch.manual_seed(47 + int(os.environ["RANK"]))
    transport_weights = {}
    if family in ("lsno", "lfno", "iu_lsno"):
        transport_weights = dict(alignment_weight=0.2, velocity_weight=0.001)
    module = OperatorModule(build(family), optimizer={"lr": 0.005}, **transport_weights)
    trainer = pl.Trainer(
        accelerator="cpu", devices=2, strategy="ddp", precision="32-true",
        max_epochs=2, logger=False, enable_checkpointing=False,
        enable_model_summary=False, enable_progress_bar=False,
        num_sanity_val_steps=0, callbacks=[Probe(family)],
        default_root_dir=root / family,
    )
    trainer.fit(module, DataLoader(dataset, batch_size=2, num_workers=0),
                DataLoader(dataset, batch_size=3, num_workers=0))
"""


class DistributedTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="spectralop-ddp-test-")
        cls.addClassCleanup(cls.temporary.cleanup)
        root = Path(cls.temporary.name)
        script = root / "fit.py"
        script.write_text(_SCRIPT, encoding="utf-8")
        environment = dict(os.environ)
        for key in (
            "RANK",
            "LOCAL_RANK",
            "WORLD_SIZE",
            "LOCAL_WORLD_SIZE",
            "NODE_RANK",
            "MASTER_ADDR",
            "MASTER_PORT",
            "GROUP_RANK",
        ):
            environment.pop(key, None)
        environment.update(
            SPECTRALOP_DDP_OUTPUT=str(root),
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            GLOO_SOCKET_IFNAME="lo",
            MPLCONFIGDIR=str(root / "matplotlib"),
            PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"),
        )
        result = subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc-per-node=2",
                "--local-addr=127.0.0.1",
                str(script),
            ],
            env=environment,
            cwd=root,
            capture_output=True,
            text=True,
            timeout=120,
        )
        if result.returncode:
            raise AssertionError(result.stdout + result.stderr)
        cls.reports = {
            family: [
                json.loads((root / f"{family}-{rank}.json").read_text())
                for rank in (0, 1)
            ]
            for family in _FAMILIES
        }

    def test_distributed_sampler_visits_disjoint_training_shards(self):
        """This test aims to verify that Lightning splits training examples across two ranks.

        Test ID: TD01a
        Given: Eight examples and two CPU workers for FNO, SNO, LSNO, LFNO, U-FNO and IU-LSNO.
        When: Inspect the actual distributed sampler indices used by each fit.
        Expect: Two disjoint four-example shards together contain indices zero through seven.
        Why: Running replicas on identical batches would not provide data-parallel training.
        """
        for family, ranks in self.reports.items():
            with self.subTest(family=family):
                self.assertEqual([rank["world_size"] for rank in ranks], [2, 2])
                left, right = (set(rank["indices"]) for rank in ranks)
                self.assertTrue(left.isdisjoint(right))
                self.assertEqual(left | right, set(range(8)))

    def test_ddp_synchronizes_different_initializations(self):
        """This test aims to verify that DDP broadcasts one initial model to both ranks.

        Test ID: TD01b
        Given: Each rank initializes the same model family using a different seed.
        When: Compare parameter digests at the start of distributed training.
        Expect: The digests match for every model family.
        Why: Gradient averaging assumes all ranks start from identical parameter values.
        """
        for family, ranks in self.reports.items():
            with self.subTest(family=family):
                self.assertEqual(ranks[0]["initial"], ranks[1]["initial"])

    def test_distributed_updates_remain_synchronized(self):
        """This test aims to verify that training leaves all model parameters equal across ranks.

        Test ID: TD01c
        Given: Four optimizer updates on different local batches for each model family.
        When: Compare all parameter bytes after the two-epoch fit.
        Expect: The final digests match between ranks and differ from their initial digest.
        Why: Successful launch alone does not establish that distributed gradients update replicas consistently.
        """
        for family, ranks in self.reports.items():
            with self.subTest(family=family):
                self.assertEqual(ranks[0]["final"], ranks[1]["final"])
                self.assertNotEqual(ranks[0]["initial"], ranks[0]["final"])

    def test_native_complex_fourier_weights_are_updated(self):
        """This test aims to verify that native complex Fourier parameters participate in DDP updates.

        Test ID: TD01d
        Given: FNO, LSNO, LFNO and their selected enhancements contain native complex weights.
        When: Compare these parameters before and after four distributed updates.
        Expect: Every Fourier-containing family retains complex parameters and changes at least one.
        Why: Synchronizing only real parameters would silently leave Fourier cores or transport predictors untrained.
        """
        for family in ("fno", "lsno", "lfno", "u_fno", "iu_lsno"):
            with self.subTest(family=family):
                for rank in self.reports[family]:
                    self.assertGreater(rank["complex_count"], 0)
                    self.assertTrue(rank["complex_changed"])

    def test_optimizer_advances_once_per_distributed_batch(self):
        """This test aims to verify that each rank performs the expected number of optimizer updates.

        Test ID: TD01e
        Given: Four examples per rank, batch size two and two epochs.
        When: Read AdamW step counters after each fit.
        Expect: Every initialized optimizer state has step count four on both ranks.
        Why: Accidental extra updates would change the learning schedule across model families or workers.
        """
        for family, ranks in self.reports.items():
            with self.subTest(family=family):
                for rank in ranks:
                    self.assertEqual(rank["steps"], [4])

    def test_distributed_validation_matches_global_example_mean(self):
        """This test aims to verify that val_loss weights unequal local batches across ranks.

        Test ID: TD01f
        Given: Eight examples, local validation batches of sizes three and one, and Lagrangian penalty weights 0.2 and 0.001.
        When: Compare logged val_loss with the direct task MSE plus weighted alignment MSE and summed stream velocity means over all examples.
        Expect: Both ranks agree with the direct calculation within 3e-6 relative and absolute tolerance.
        Why: Averaging batch means equally would overweight each rank's shorter final batch.
        """
        import math

        for family, ranks in self.reports.items():
            with self.subTest(family=family):
                for rank in ranks:
                    self.assertTrue(
                        math.isclose(
                            rank["validation"],
                            rank["expected_validation"],
                            rel_tol=3e-6,
                            abs_tol=3e-6,
                        ),
                        rank,
                    )

    def test_short_distributed_fits_keep_parameters_finite(self):
        """This test aims to verify that the tested distributed fits retain finite model parameters.

        Test ID: TD01g
        Given: Four AdamW updates at learning rate 0.005 on the fixed eight-example fixture.
        When: Check every parameter after fitting each model family on two CPU ranks.
        Expect: All real and complex parameters remain finite.
        Why: Agreement between replicas would also hold if both replicas had identical invalid values.
        """
        for family, ranks in self.reports.items():
            with self.subTest(family=family):
                self.assertTrue(all(rank["finite"] for rank in ranks))

    def test_distributed_validation_components_match_global_example_means(self):
        """This test aims to verify that OperatorModule reduces raw validation components by sample count across ranks.

        Test ID: TD01h
        Given: Eight examples, two ranks with validation batches of sizes three and one, and both penalties enabled for LSNO, LFNO and IU-LSNO.
        When: Compare logged raw components with task MSE, residual-channel alignment MSE and summed stream velocity means computed over all eight examples.
        Expect: Both ranks match each direct component mean within 3e-6 relative and absolute tolerance, including zero disabled penalties.
        Why: Unweighted batch averaging or logging coefficient-scaled components would misreport the global objective diagnostics.
        """
        import math

        for family, ranks in self.reports.items():
            for rank_index, rank in enumerate(ranks):
                for name, expected in rank["expected_validation_components"].items():
                    with self.subTest(family=family, rank=rank_index, component=name):
                        self.assertTrue(
                            math.isclose(
                                rank["validation_components"][name],
                                expected,
                                rel_tol=3e-6,
                                abs_tol=3e-6,
                            ),
                            rank,
                        )


if __name__ == "__main__":
    unittest.main()
