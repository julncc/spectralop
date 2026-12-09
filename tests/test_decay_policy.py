"""Verify explicit parameter selection and coupled versus decoupled decay."""

import json
from pathlib import Path
import tempfile
import unittest

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from spectralop.training import OperatorModule, benchmark, runner
from spectralop.training.configuration import load_experiment_config, saved_experiment_config
from spectralop.training.optimizers import configure_optimizer, optimizer_config
from test_benchmark import small_benchmark, write_request
from test_experiment import configuration
from test_experiment_run import run_config, write_config
from test_training import TrainingTestCase


def parameter_categories():
    """Provide independent examples of every documented decay exemption."""
    model = nn.Module()
    model.matrix = nn.Parameter(torch.ones(2, 2))
    model.scalar = nn.Parameter(torch.ones(()))
    model.vector = nn.Parameter(torch.ones(2))
    model.relative_bias = nn.Parameter(torch.ones(2, 2))
    model.norm = nn.LayerNorm((2, 2))
    return model


def parameter_decays(optimizer):
    """Read the assigned decay for each registered parameter identity."""
    return {
        id(parameter): group["weight_decay"]
        for group in optimizer.param_groups
        for parameter in group["params"]
    }


class DecayConfigurationTests(unittest.TestCase):
    def test_unknown_decay_policy_is_rejected(self):
        """This test aims to verify that optimizer_config rejects unknown decay policies.

        Test ID: OP03a
        Given: Adam and AdamW with decay_policy='none', 'All', '', None, True or a list.
        When: Resolve each optimizer configuration.
        Expect: ValueError naming decay_policy for every value.
        Why: A misspelled policy must not silently change which parameters are regularized.
        """
        for name in ("adam", "adamw"):
            for policy in ("none", "All", "", None, True, []):
                with self.subTest(name=name, policy=policy), self.assertRaisesRegex(
                    ValueError, "decay_policy",
                ):
                    optimizer_config({"name": name, "decay_policy": policy})

    def test_weight_decay_requires_real_numbers_for_both_optimizers(self):
        """This test aims to verify that optimizer_config rejects ambiguous decay coefficient types.

        Test ID: OP03b
        Given: Adam and AdamW with weight_decay=True, '0.2', None or a complex number.
        When: Resolve each configuration.
        Expect: TypeError naming weight_decay.
        Why: Coupled and decoupled coefficients must both be explicit real numbers.
        """
        for name in ("adam", "adamw"):
            for value in (True, "0.2", None, 0.2 + 0j):
                with self.subTest(name=name, value=value), self.assertRaisesRegex(
                    TypeError, "weight_decay",
                ):
                    optimizer_config({"name": name, "weight_decay": value})

    def test_weight_decay_is_finite_and_nonnegative_for_both_optimizers(self):
        """This test aims to verify that optimizer_config refuses negative or nonfinite decay.

        Test ID: OP03c
        Given: Adam and AdamW with decay -0.1, NaN or either infinity.
        When: Resolve each configuration.
        Expect: ValueError naming weight_decay.
        Why: Neither anti-regularization nor nonfinite optimizer updates are supported.
        """
        for name in ("adam", "adamw"):
            for value in (-0.1, float("nan"), float("inf"), -float("inf")):
                with self.subTest(name=name, value=value), self.assertRaisesRegex(
                    ValueError, "weight_decay",
                ):
                    optimizer_config({"name": name, "weight_decay": value})

    def test_json_roundtrip_preserves_each_optimizer_decay_policy(self):
        """This test aims to verify that portable JSON retains the selected optimizer and decay policy.

        Test ID: OP03d
        Given: Each Adam/AdamW and all/selective combination with weight_decay=0.2.
        When: Resolve a JSON request, save its portable settings and reload them.
        Expect: The optimizer name, coefficient and policy remain exactly as requested.
        Why: Moving or replaying an experiment must not change its regularization rule.
        """
        with tempfile.TemporaryDirectory(prefix="spectralop-decay-config-") as directory:
            root = Path(directory)
            for name in ("adam", "adamw"):
                for policy in ("all", "selective"):
                    with self.subTest(name=name, policy=policy):
                        values = configuration()
                        expected = {
                            "name": name, "lr": 0.001,
                            "weight_decay": 0.2, "decay_policy": policy,
                        }
                        values["training"] = {"optimizer": expected}
                        resolved = load_experiment_config(write_config(root, values))
                        saved = saved_experiment_config(resolved)
                        reloaded = load_experiment_config(write_config(root, saved, "portable.json"))
                        self.assertEqual(reloaded["training"]["optimizer"], expected)

    def test_benchmark_expansion_preserves_selected_decay_policy(self):
        """This test aims to verify that expand_benchmark passes decay settings to every fit.

        Test ID: OP03e
        Given: A two-history diffusion benchmark selecting Adam with all-parameter decay 0.2.
        When: Expand the benchmark without preparing data or training.
        Expect: Both fit configurations retain Adam, weight_decay=0.2 and decay_policy='all'.
        Why: A campaign must not override a shared optimization recipe while expanding runs.
        """
        values = small_benchmark()
        expected = {"name": "adam", "lr": 0.001, "weight_decay": 0.2, "decay_policy": "all"}
        values["training"] = {"optimizer": expected}
        with tempfile.TemporaryDirectory(prefix="spectralop-decay-benchmark-") as directory:
            runs = benchmark.expand_benchmark(write_request(Path(directory), values))
        self.assertEqual([run["training"]["optimizer"] for run in runs], [expected, expected])


class DecayMathematicsTests(unittest.TestCase):
    def test_adam_couples_decay_to_gradient_and_moments(self):
        """This test aims to verify that Adam adds decay to the gradient before updating moments.

        Test ID: OP04a
        Given: A float64 scalar equal to 2, zero task gradient, lr=0.1 and decay=0.2.
        When: Perform one all-parameter Adam step.
        Expect: Weight 2-0.1*0.4/(0.4+1e-8), first moment 0.04 and second moment 0.00016 within 1e-14.
        Why: Coupled Adam must not accidentally use AdamW's multiplicative shrinkage.
        """
        parameter = nn.Parameter(torch.tensor(2.0, dtype=torch.float64))
        optimizer = configure_optimizer(
            nn.ParameterList([parameter]),
            {"name": "adam", "lr": 0.1, "weight_decay": 0.2, "decay_policy": "all"},
        )
        parameter.grad = torch.zeros_like(parameter)
        optimizer.step()
        self.assertAlmostEqual(parameter.item(), 2 - 0.1 * 0.4 / (0.4 + 1e-8), places=14)
        self.assertAlmostEqual(optimizer.state[parameter]["exp_avg"].item(), 0.04, places=14)
        self.assertAlmostEqual(optimizer.state[parameter]["exp_avg_sq"].item(), 0.00016, places=14)

    def test_adam_coupled_decay_updates_complex_components(self):
        """This test aims to verify that Adam applies coupled decay independently to complex components.

        Test ID: OP04b
        Given: A complex128 matrix equal to 2-3j, zero task gradient, lr=0.1 and decay=0.2.
        When: Perform one Adam step with all-parameter decay.
        Expect: Real part 2-0.1*0.4/(0.4+1e-8) and imaginary part -3+0.1*0.6/(0.6+1e-8), within 1e-14.
        Why: Fourier weights must retain both components and the coupled optimization rule.
        """
        parameter = nn.Parameter(torch.full((2, 2), 2 - 3j, dtype=torch.complex128))
        optimizer = configure_optimizer(
            nn.ParameterList([parameter]),
            {"name": "adam", "lr": 0.1, "weight_decay": 0.2, "decay_policy": "all"},
        )
        parameter.grad = torch.zeros_like(parameter)
        optimizer.step()
        expected = complex(2 - 0.1 * 0.4 / (0.4 + 1e-8), -3 + 0.1 * 0.6 / (0.6 + 1e-8))
        torch.testing.assert_close(parameter, torch.full_like(parameter, expected), rtol=0, atol=1e-14)

    def test_all_policy_decays_every_parameter_category(self):
        """This test aims to verify that the all policy assigns decay to every trainable parameter category.

        Test ID: OP04c
        Given: A matrix, scalar, vector, matrix-shaped bias and LayerNorm affine parameters.
        When: Construct Adam and AdamW with decay_policy='all' and weight_decay=0.2.
        Expect: Every supplied parameter identity receives decay 0.2.
        Why: The all policy must not retain selective exemptions under either optimizer.
        """
        for name in ("adam", "adamw"):
            with self.subTest(name=name):
                model = parameter_categories()
                optimizer = configure_optimizer(model, {
                    "name": name, "weight_decay": 0.2, "decay_policy": "all",
                })
                self.assertEqual(parameter_decays(optimizer), {
                    id(parameter): 0.2 for parameter in model.parameters()
                })

    def test_selective_adam_exempts_biases_normalization_and_gates(self):
        """This test aims to verify that selective Adam exempts biases, normalization and scalar/vector gates.

        Test ID: OP04d
        Given: A matrix, scalar, vector, matrix-shaped bias and LayerNorm affine parameters.
        When: Construct Adam with selective decay 0.2.
        Expect: Only the ordinary matrix receives 0.2; every other supplied parameter receives zero.
        Why: Selective parameter membership must have the same meaning for both decay algorithms.
        """
        model = parameter_categories()
        optimizer = configure_optimizer(model, {
            "name": "adam", "weight_decay": 0.2, "decay_policy": "selective",
        })
        expected = {id(parameter): 0.0 for parameter in model.parameters()}
        expected[id(model.matrix)] = 0.2
        self.assertEqual(parameter_decays(optimizer), expected)

    def test_shared_parameters_enter_each_optimizer_once(self):
        """This test aims to verify that both decay policies register tied parameters only once.

        Test ID: OP04e
        Given: Two module attributes referencing the same trainable matrix.
        When: Construct Adam and AdamW under all and selective policies.
        Expect: The combined parameter groups contain exactly one reference to that matrix.
        Why: Duplicate registration would apply repeated optimizer updates to shared weights.
        """
        model = nn.Module()
        model.first = nn.Parameter(torch.ones(2, 2))
        model.second = model.first
        for name in ("adam", "adamw"):
            for policy in ("all", "selective"):
                with self.subTest(name=name, policy=policy):
                    optimizer = configure_optimizer(model, {"name": name, "decay_policy": policy})
                    identities = [id(parameter) for group in optimizer.param_groups for parameter in group["params"]]
                    self.assertEqual(identities, [id(model.first)])

    def test_frozen_parameters_never_enter_decay_groups(self):
        """This test aims to verify that neither decay policy registers frozen parameters.

        Test ID: OP04f
        Given: One trainable matrix and one frozen matrix.
        When: Construct Adam and AdamW under all and selective policies.
        Expect: Only the trainable matrix appears in optimizer groups.
        Why: Selecting all parameters for decay must still respect explicitly frozen weights.
        """
        model = nn.ParameterList([
            nn.Parameter(torch.ones(2, 2)),
            nn.Parameter(torch.ones(2, 2), requires_grad=False),
        ])
        for name in ("adam", "adamw"):
            for policy in ("all", "selective"):
                with self.subTest(name=name, policy=policy):
                    optimizer = configure_optimizer(model, {"name": name, "decay_policy": policy})
                    self.assertEqual(set(parameter_decays(optimizer)), {id(model[0])})

    def test_adamw_all_policy_shrinks_a_scalar_without_changing_moments(self):
        """This test aims to verify that AdamW all-parameter decay shrinks scalar gates outside its moments.

        Test ID: OP04g
        Given: A float64 scalar equal to 2, zero task gradient, lr=0.1 and decay=0.2.
        When: Perform one AdamW step with decay_policy='all'.
        Expect: The scalar becomes 1.96 within 1e-14 and both optimizer moments remain zero.
        Why: Removing an exemption must preserve AdamW's decoupled regularization mathematics.
        """
        parameter = nn.Parameter(torch.tensor(2.0, dtype=torch.float64))
        optimizer = configure_optimizer(
            nn.ParameterList([parameter]),
            {"name": "adamw", "lr": 0.1, "weight_decay": 0.2, "decay_policy": "all"},
        )
        parameter.grad = torch.zeros_like(parameter)
        optimizer.step()
        self.assertAlmostEqual(parameter.item(), 1.96, places=14)
        self.assertEqual(optimizer.state[parameter]["exp_avg"].item(), 0.0)
        self.assertEqual(optimizer.state[parameter]["exp_avg_sq"].item(), 0.0)

    def test_zero_decay_preserves_parameters_with_zero_task_gradients(self):
        """This test aims to verify that zero weight decay disables regularization under every policy.

        Test ID: OP04h
        Given: Each documented parameter category with zero task gradients and weight_decay=0.
        When: Step Adam and AdamW under all and selective policies.
        Expect: Every parameter remains exactly equal to its initial value.
        Why: An explicit zero must remain a valid ablation regardless of parameter selection.
        """
        for name in ("adam", "adamw"):
            for policy in ("all", "selective"):
                with self.subTest(name=name, policy=policy):
                    model = parameter_categories()
                    before = [parameter.detach().clone() for parameter in model.parameters()]
                    optimizer = configure_optimizer(model, {
                        "name": name, "weight_decay": 0.0, "decay_policy": policy,
                    })
                    for parameter in model.parameters():
                        parameter.grad = torch.zeros_like(parameter)
                    optimizer.step()
                    for parameter, expected in zip(model.parameters(), before):
                        torch.testing.assert_close(parameter, expected, rtol=0, atol=0)

    def test_absent_gradient_skips_decay_and_optimizer_state(self):
        """This test aims to verify that an unused parameter receives no decay update when its gradient is absent.

        Test ID: OP04o
        Given: A trainable matrix of ones with grad=None and weight_decay=0.2.
        When: Step Adam and AdamW under all and selective policies.
        Expect: The matrix stays exactly one and no optimizer state is allocated for it.
        Why: Parameters unused by a task must not be decayed merely because they were registered.
        """
        for name in ("adam", "adamw"):
            for policy in ("all", "selective"):
                with self.subTest(name=name, policy=policy):
                    parameter = nn.Parameter(torch.ones(2, 2))
                    optimizer = configure_optimizer(nn.ParameterList([parameter]), {
                        "name": name, "weight_decay": 0.2, "decay_policy": policy,
                    })
                    optimizer.step()
                    torch.testing.assert_close(parameter, torch.ones_like(parameter), rtol=0, atol=0)
                    self.assertNotIn(parameter, optimizer.state)


class DecayResumeTests(TrainingTestCase):
    def _module(self, name, policy):
        """Build a deterministic trainable kernel and bias with an epoch scheduler."""
        model = nn.Conv2d(1, 1, 1)
        with torch.no_grad():
            model.weight.fill_(0.25)
            model.bias.fill_(0.1)
        return OperatorModule(model, optimizer={
            "name": name, "lr": 0.03, "weight_decay": 0.2, "decay_policy": policy,
            "scheduler": {"name": "step", "step_size": 2, "gamma": 0.5},
        })

    def test_decay_policy_resume_matches_uninterrupted_optimizer_progress(self):
        """This test aims to verify that decay-policy checkpoints resume the exact optimizer and scheduler trajectory.

        Test ID: OP04i
        Given: Adam and AdamW with all or selective decay 0.2, a kernel and bias, and StepLR period two.
        When: Compare four uninterrupted epochs with two epochs followed by a checkpoint and two resumed epochs.
        Expect: Weights, optimizer moments, scheduler state and eight completed updates match exactly on CPU.
        Why: Restoring the selected groups and their state is required to continue the same experiment.
        """
        inputs = torch.arange(1, 5, dtype=torch.float32).reshape(4, 1, 1, 1)
        loader = DataLoader(TensorDataset(inputs, 2 * inputs), batch_size=2, shuffle=False)
        for name in ("adam", "adamw"):
            for policy in ("all", "selective"):
                with self.subTest(name=name, policy=policy):
                    uninterrupted = self._module(name, policy)
                    complete = self.trainer(epochs=4)
                    complete.fit(uninterrupted, train_dataloaders=loader)
                    first = self.trainer(epochs=2)
                    first.fit(self._module(name, policy), train_dataloaders=loader)
                    path = self.directory / f"{name}-{policy}.ckpt"
                    first.save_checkpoint(path)
                    resumed = self._module(name, policy)
                    final = self.trainer(epochs=4)
                    final.fit(resumed, train_dataloaders=loader, ckpt_path=path)
                    for actual, expected in zip(resumed.parameters(), uninterrupted.parameters()):
                        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    self.assert_optimizer_states_equal(
                        final.optimizers[0].state_dict(), complete.optimizers[0].state_dict(),
                    )
                    self.assertEqual(final.global_step, 8)
                    self.assertEqual(final.global_step, complete.global_step)
                    self.assertEqual(
                        final.lr_scheduler_configs[0].scheduler.state_dict(),
                        complete.lr_scheduler_configs[0].scheduler.state_dict(),
                    )

    def test_checkpoint_rejects_changed_decay_policy(self):
        """This test aims to verify that OperatorModule refuses a checkpoint with a changed decay policy.

        Test ID: OP04j
        Given: Adam and AdamW checkpoints saved with all-parameter decay 0.2.
        When: Load each into an otherwise matching module requesting selective decay.
        Expect: ValueError naming optimizer configuration.
        Why: Resuming with new parameter exemptions would change regularization silently.
        """
        for name in ("adam", "adamw"):
            with self.subTest(name=name):
                checkpoint = {}
                self._module(name, "all").on_save_checkpoint(checkpoint)
                with self.assertRaisesRegex(ValueError, "optimizer"):
                    self._module(name, "selective").on_load_checkpoint(checkpoint)


class SavedDecayExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory(prefix="spectralop-decay-run-")
        cls.addClassCleanup(directory.cleanup)
        root = Path(directory.name)
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        cls.addClassCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.set_num_threads(1)
        values = run_config(root)
        values["training"]["optimizer"] = {
            "name": "adam", "lr": 0.005, "weight_decay": 0.2, "decay_policy": "all",
            "scheduler": {"name": "step", "step_size": 2, "gamma": 0.5},
        }
        values["trainer"]["gradient_clip_val"] = 0.7
        values["early_stopping"] = {"patience": 3, "min_delta": 0.01}
        output = runner.run_training(write_config(root, values))
        cls.saved = json.loads((output / "config.json").read_text())
        cls.metadata = json.loads((output / "run.json").read_text())
        cls.result = json.loads((output / "result.json").read_text())
        cls.checkpoint = torch.load(output / cls.result["last_checkpoint"], weights_only=False)
        cls.expected_optimizer = values["training"]["optimizer"]

    def test_saved_fit_records_the_executed_optimizer_policy(self):
        """This test aims to verify that a completed fit records its optimizer policy in configuration and checkpoint artifacts.

        Test ID: OP04k
        Given: A tiny generated FNO experiment with Adam all-parameter decay 0.2 and StepLR.
        When: Complete one CPU epoch and inspect config.json, run.json and the last checkpoint.
        Expect: Every artifact preserves the requested optimizer settings and saved optimizer groups have decay 0.2.
        Why: Evaluation and continuation must identify the regularization rule actually used to fit the weights.
        """
        self.assertEqual(self.saved["training"]["optimizer"], self.expected_optimizer)
        self.assertEqual(self.metadata["configuration"]["training"]["optimizer"], self.expected_optimizer)
        self.assertEqual(self.checkpoint["training_configuration"]["optimizer"], self.expected_optimizer)
        groups = self.checkpoint["optimizer_states"][0]["param_groups"]
        self.assertEqual({group["weight_decay"] for group in groups}, {0.2})

    def test_saved_fit_records_gradient_clipping(self):
        """This test aims to verify that experiment artifacts preserve the requested gradient clipping threshold.

        Test ID: OP04l
        Given: A completed tiny CPU fit requesting gradient_clip_val=0.7.
        When: Read its saved config.json and run.json configuration.
        Expect: Both record gradient_clip_val=0.7.
        Why: Decay comparisons are not reproducible if their clipping setting is omitted from provenance.
        """
        self.assertEqual(self.saved["trainer"]["gradient_clip_val"], 0.7)
        self.assertEqual(self.metadata["configuration"]["trainer"]["gradient_clip_val"], 0.7)

    def test_saved_fit_records_early_stopping(self):
        """This test aims to verify that experiment artifacts preserve the requested stopping criterion.

        Test ID: OP04m
        Given: A completed tiny CPU fit requesting patience=3 and min_delta=0.01.
        When: Read its saved config.json and run.json configuration.
        Expect: Both record those exact early-stopping settings.
        Why: Optimizer comparisons need the stopping rule as well as the maximum epoch budget.
        """
        expected = {"patience": 3, "min_delta": 0.01}
        self.assertEqual(self.saved["early_stopping"], expected)
        self.assertEqual(self.metadata["configuration"]["early_stopping"], expected)

    def test_saved_fit_reports_actual_optimizer_updates(self):
        """This test aims to verify that result.json reports completed optimizer updates for the configured decay recipe.

        Test ID: OP04n
        Given: Two training trajectories with two one-step pairs each, batch size two and one CPU epoch.
        When: Read the completed fit's result.json and last checkpoint.
        Expect: Both record global_step=2.
        Why: Comparing only epoch budgets can hide different numbers of parameter updates.
        """
        self.assertEqual(self.result["global_step"], 2)
        self.assertEqual(self.checkpoint["global_step"], 2)


if __name__ == "__main__":
    unittest.main()
