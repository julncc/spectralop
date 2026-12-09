"""Check benchmark expansion and shared scientific preparation without fitting."""

from contextlib import ExitStack
from copy import deepcopy
import importlib
import itertools
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from datum.config import GeneratedSourceConfig
from datum.preparation import load_prepared
from datum.sources.generated import generate

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from spectralop.training import benchmark


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "all_problems.json"
CASE_NAMES = (
    "turbulence", "navier_stokes", "euler_vortex_patches", "burgers_inviscid",
    "burgers_viscous", "polygonal_shocks", "spiral_shocks", "sheared_stripes",
    "diffusion_isotropic", "diffusion_anisotropic", "wave_isotropic",
    "wave_anisotropic", "advection_fourier", "advection_bent_ridge",
    "advection_anisotropic_ridge",
)


def small_benchmark():
    """Use one inexpensive diffusion case while retaining the 30/10/10 split."""
    return {
        "version": 1,
        "seed": 17,
        "output_dir": "bundles",
        "data": {
            "n_records": 50,
            "generation_seed": 31,
            "parameters": {"N": 8, "T": 4, "dt": 0.01},
            "split": {
                "policy": "repeated_holdout", "n_repeats": 1,
                "n_val_groups": 10, "n_test_groups": 10,
                "test_policy": "fixed", "seed": 43,
            },
        },
        "histories": [1, 2],
        "models": {
            "fno": {"hidden_channels": 4, "n_layers": 1, "n_modes": [2, 2]},
        },
        "cases": [{
            "name": "diffusion", "problem": "controlled_diffusion",
            "channels": 1, "parameters": {"ic_max_mode": 2},
        }],
        "trainer": {"max_epochs": 1, "accelerator": "cpu", "devices": 1},
    }


def write_request(root, values):
    path = root / "benchmark.json"
    path.write_text(json.dumps(values), encoding="utf-8")
    return path


def snapshot_files(root):
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in root.rglob("*") if path.is_file()
    }


class BenchmarkExpansionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runs = benchmark.expand_benchmark(EXAMPLE)

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="spectralop-benchmark-config-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def expand(self, values, **options):
        return benchmark.expand_benchmark(write_request(self.root, values), **options)

    def test_example_expands_every_case_model_history_fold_combination(self):
        """This test aims to verify that expand_benchmark produces the complete declared comparison matrix.

        Test ID: BM01a
        Given: The checked-in example names fifteen cases, four models, one ten-frame history and four group folds.
        When: Expand its configurations without executing a fit.
        Expect: All 240 case/model/history/fold combinations have distinct output directories.
        Why: Missing or duplicate runs would make the benchmark comparison incomplete or repeated.
        """
        actual = [(
            run["data"]["generate"]["source"]["source_id"],
            run["model"]["name"], run["data"]["history"], run["data"]["fold"],
        ) for run in self.runs]
        expected = set(itertools.product(CASE_NAMES, ("fno", "sno", "lfno", "lsno"), (10,), range(4)))
        self.assertEqual(len(actual), 240)
        self.assertEqual(set(actual), expected)
        self.assertEqual(len({run["output_dir"] for run in self.runs}), 240)

    def test_example_preserves_common_simulation_budget(self):
        """This test aims to verify that expand_benchmark applies the same configured generation budget to every case.

        Test ID: BM01b
        Given: The checked-in example requests 1,024 trajectories, T=50 and dt=0.01.
        When: Inspect the generated source configuration for every expanded run.
        Expect: Every source retains those three exact settings.
        Why: Model comparisons must not silently use different population sizes or observation schedules.
        """
        for run in self.runs:
            source = run["data"]["generate"]["source"]
            with self.subTest(output=run["output_dir"]):
                self.assertEqual(source["n_records"], 1024)
                self.assertEqual(
                    {key: source["parameters"][key] for key in ("T", "dt")},
                    {"T": 50, "dt": 0.01},
                )

    def test_example_requests_seeded_group_folds(self):
        """This test aims to verify that expand_benchmark preserves the same four-fold scientific split request for each fit.

        Test ID: BM01c
        Given: The checked-in benchmark uses 1,024 trajectories per case and group_kfold with four partitions and seed 43.
        When: Inspect each expanded split declaration.
        Expect: Every run retains group_kfold, n_splits=4 and seed 43, defining 256 validation, 256 test and 512 training trajectories per fold.
        Why: The intended evaluation population must be determined before any trajectory is sliced.
        """
        for run in self.runs:
            self.assertEqual(
                run["data"]["generate"]["split"],
                {"policy": "group_kfold", "n_splits": 4, "seed": 43},
            )

    def test_models_and_histories_share_the_same_case_source_and_split(self):
        """This test aims to verify that expand_benchmark gives all comparisons within a case identical scientific requests.

        Test ID: BM01d
        Given: Four model/history combinations on each of four folds per checked-in case.
        When: Compare their generated sources and split declarations within each case.
        Expect: Every comparison uses the same source parameters, generation seed and split seed.
        Why: Changing scientific populations between models would confound the intended model comparison.
        """
        for name in CASE_NAMES:
            requests = [run["data"]["generate"] for run in self.runs
                        if run["data"]["generate"]["source"]["source_id"] == name]
            with self.subTest(case=name):
                self.assertEqual(len(requests), 16)
                self.assertTrue(all(request == requests[0] for request in requests))
                self.assertEqual(requests[0]["source"]["generation_seed"], 31)
                self.assertEqual(requests[0]["split"]["seed"], 43)

    def test_scalar_cases_pack_one_channel_per_history_frame(self):
        """This test aims to verify that expand_benchmark derives scalar model channel counts from history length.

        Test ID: BM01e
        Given: Every checked-in case except the two wave cases has one scientific channel.
        When: Inspect the derived parameters for history ten across all models.
        Expect: in_channels is ten, and out_channels is always one.
        Why: A scalar history must not be mistaken for simultaneous target channels.
        """
        for run in self.runs:
            if run["data"]["generate"]["source"]["problem"] == "controlled_wave":
                continue
            parameters = run["model"]["parameters"]
            self.assertEqual(parameters["in_channels"], run["data"]["history"])
            self.assertEqual(parameters["out_channels"], 1)

    def test_wave_cases_keep_both_state_channels(self):
        """This test aims to verify that expand_benchmark derives two-channel wave inputs and targets.

        Test ID: BM01f
        Given: Isotropic and anisotropic wave cases declare two state channels and ten-frame histories.
        When: Inspect all four model families' expanded channel parameters.
        Expect: Inputs contain twenty channels, while each next-frame target retains two.
        Why: Dropping the second wave state would change the physical prediction task.
        """
        for run in self.runs:
            if run["data"]["generate"]["source"]["problem"] != "controlled_wave":
                continue
            parameters = run["model"]["parameters"]
            self.assertEqual(parameters["in_channels"], 2 * run["data"]["history"])
            self.assertEqual(parameters["out_channels"], 2)

    def test_lagrangian_residuals_select_the_latest_history_frame(self):
        """This test aims to verify that expand_benchmark selects the newest frame for LSNO and LFNO residuals.

        Test ID: BM01g
        Given: Scalar and two-channel wave histories packed oldest frame first.
        When: Inspect the derived residual_channels for ten-frame histories.
        Expect: Scalar residual indices are [9]; wave residual indices are [18,19].
        Why: Transporting the oldest frame as the residual would silently change window-to-next-frame prediction.
        """
        for run in self.runs:
            if run["model"]["name"] not in ("lsno", "lfno"):
                continue
            channels = run["model"]["parameters"]["out_channels"]
            expected = {(1, 10): [9], (2, 10): [18, 19]}
            self.assertEqual(
                run["model"]["parameters"]["residual_channels"],
                expected[channels, run["data"]["history"]],
            )

    def test_case_and_run_paths_resolve_relative_to_the_request(self):
        """This test aims to verify that expand_benchmark places each comparison beneath its case beside the request.

        Test ID: BM01h
        Given: A temporary configuration requests output_dir bundles and one diffusion case.
        When: Expand its histories one and two.
        Expect: Shared data is at bundles/diffusion and runs are beneath that case's runs directory.
        Why: Launching from another working directory must not scatter an experiment's shared data and fits.
        """
        for run in self.expand(small_benchmark()):
            case = self.root / "bundles" / "diffusion"
            self.assertEqual(run["data"]["path"], str(case))
            self.assertEqual(
                run["output_dir"], str(case / "runs" / f"fno-history-{run['data']['history']}"),
            )

    def test_expansion_does_not_create_artifacts_or_probe_execution(self):
        """This test aims to verify that expand_benchmark only reads its request before returning settings.

        Test ID: BM01i
        Given: A temporary request and model construction, hardware resolution and generation patched to fail if invoked.
        When: Expand the benchmark matrix.
        Expect: Expansion succeeds and the request remains the only file or directory in the temporary root.
        Why: Inspecting the matrix must not start expensive simulation, allocate a model or require available GPUs.
        """
        path = write_request(self.root, small_benchmark())
        with patch.object(benchmark, "_build_model", side_effect=AssertionError("model during expansion")), \
             patch.object(benchmark, "trainer_options", side_effect=AssertionError("hardware during expansion")), \
             patch.object(benchmark, "_generate_preparation", side_effect=AssertionError("generation during expansion")):
            benchmark.expand_benchmark(path)
        self.assertEqual(list(self.root.iterdir()), [path])

    def test_expanded_run_settings_do_not_share_mutable_containers(self):
        """This test aims to verify that expand_benchmark returns independently owned settings for each fit.

        Test ID: BM01j
        Given: Two expanded histories sharing the same declared diffusion source and FNO modes.
        When: Change the first run's source grid, model mode list and split seed.
        Expect: The second run remains exactly equal to its original deep copy.
        Why: Adjusting one experiment must not silently modify another model's data or architecture.
        """
        first, second = self.expand(small_benchmark())
        expected = deepcopy(second)
        first["data"]["generate"]["source"]["parameters"]["N"] = 16
        first["model"]["parameters"]["n_modes"][0] = 4
        first["data"]["generate"]["split"]["seed"] = 99
        self.assertEqual(second, expected)

    def test_case_filter_keeps_only_requested_cases(self):
        """This test aims to verify that expand_benchmark limits the matrix to explicitly selected case names.

        Test ID: BM01k
        Given: The checked-in fifteen-case example and a filter for wave_isotropic and turbulence.
        When: Expand the filtered benchmark.
        Expect: Thirty-two runs cover those two cases with every model, history and fold.
        Why: A targeted run must neither launch unselected simulations nor omit selected comparisons.
        """
        runs = benchmark.expand_benchmark(EXAMPLE, cases=["wave_isotropic", "turbulence"])
        self.assertEqual(len(runs), 32)
        self.assertEqual(
            {run["data"]["generate"]["source"]["source_id"] for run in runs},
            {"wave_isotropic", "turbulence"},
        )

    def test_unknown_or_empty_case_selection_is_rejected(self):
        """This test aims to verify that expand_benchmark refuses a filter that cannot name a nonempty known case set.

        Test ID: BM01l
        Given: An empty case filter or the unknown name missing_case.
        When: Filter the checked-in benchmark.
        Expect: ValueError identifies the requirement to select known case names.
        Why: A spelling mistake or empty selection must not report a successful benchmark with no fits.
        """
        for cases in ([], ["missing_case"]):
            with self.subTest(cases=cases), self.assertRaisesRegex(ValueError, "known case names"):
                benchmark.expand_benchmark(EXAMPLE, cases=cases)

    def test_array_indices_select_the_named_cases_in_campaign_order(self):
        """This test aims to verify that expand_benchmark maps every array index to one complete case.

        Test ID: BM01ag
        Given: Fifteen priority-ordered cases starting with turbulence and ending with anisotropic-ridge advection.
        When: Expand each zero-based index independently.
        Expect: Each index reproduces exactly the sixteen fits for its named case in the full campaign.
        Why: An off-by-one index could run a different problem or duplicate a neighbouring array task.
        """
        for index, name in enumerate(CASE_NAMES):
            with self.subTest(index=index, name=name):
                expected = [run for run in self.runs if run["data"]["generate"]["source"]["source_id"] == name]
                self.assertEqual(len(expected), 16)
                self.assertEqual(benchmark.expand_benchmark(EXAMPLE, case_index=index), expected)

    def test_invalid_array_indices_are_rejected(self):
        """This test aims to verify that expand_benchmark refuses invalid numeric case selections.

        Test ID: BM01ah
        Given: Negative, out-of-range, boolean or fractional indices, or both a name and an index.
        When: Expand the checked-in benchmark with each selection.
        Expect: Every invalid selection raises an error before preparing cases.
        Why: A malformed array assignment must not silently train a different case.
        """
        for options in ({"case_index": -1}, {"case_index": len(CASE_NAMES)}, {"case_index": True},
                        {"case_index": 1.5}, {"cases": ["turbulence"], "case_index": 0}):
            with self.subTest(options=options), self.assertRaises((ValueError, TypeError)):
                benchmark.expand_benchmark(EXAMPLE, **options)

    def test_example_assigns_patience_to_every_fit(self):
        """This test aims to verify that expand_benchmark preserves patience 150 for every fit.

        Test ID: BM01ai
        Given: The example requests early-stopping patience 150.
        When: Inspect the stopping settings for all expanded models and cases.
        Expect: Every fit retains patience 150.
        Why: A model comparison must not stop one family earlier because expansion lost its stopping budget.
        """
        self.assertEqual(
            {run["early_stopping"]["patience"] for run in self.runs},
            {150},
        )

    def test_example_uses_relative_l2_for_every_fit(self):
        """This test aims to verify that expand_benchmark assigns the checked-in relative-L2 objective to every model and fold.

        Test ID: BM01aj
        Given: Fifteen cases, four model families, four folds and a shared relative_l2 training loss.
        When: Inspect the training objective of every expanded fit.
        Expect: All 240 fits use relative_l2 without falling back to the package's default loss.
        Why: A model comparison must use the same declared task objective across cases, architectures and folds.
        """
        for run in self.runs:
            with self.subTest(output=run["output_dir"]):
                self.assertEqual(run["training"]["loss"], "relative_l2")

    def test_case_names_cannot_escape_the_experiment_directory(self):
        """This test aims to verify that expand_benchmark rejects case names unsuitable as safe directory components.

        Test ID: BM01m
        Given: Names ../outside, a/b, Upper, space name, a.b or an empty string.
        When: Expand each otherwise valid request.
        Expect: ValueError naming case.name.
        Why: A scientific case label must not select an unintended path or ambiguous directory name.
        """
        for name in ("../outside", "a/b", "Upper", "space name", "a.b", ""):
            values = small_benchmark()
            values["cases"][0]["name"] = name
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "case.name"):
                self.expand(values)

    def test_duplicate_case_names_are_rejected(self):
        """This test aims to verify that expand_benchmark refuses two cases targeting the same directory.

        Test ID: BM01n
        Given: Two diffusion declarations both named diffusion.
        When: Expand the benchmark.
        Expect: ValueError states that case names must be unique.
        Why: Independent scientific cases must not overwrite or reuse each other's preparation by accident.
        """
        values = small_benchmark()
        values["cases"].append(deepcopy(values["cases"][0]))
        with self.assertRaisesRegex(ValueError, "case names must be unique"):
            self.expand(values)

    def test_duplicate_histories_are_rejected(self):
        """This test aims to verify that expand_benchmark refuses repeated history lengths.

        Test ID: BM01o
        Given: Histories [1,1] in an otherwise valid benchmark.
        When: Expand the request.
        Expect: ValueError states that histories must be unique.
        Why: Duplicate histories would target the same model-run directory twice.
        """
        values = small_benchmark()
        values["histories"] = [1, 1]
        with self.assertRaisesRegex(ValueError, "histories must be unique"):
            self.expand(values)

    def test_history_must_leave_a_target_frame(self):
        """This test aims to verify that expand_benchmark rejects histories that consume all saved frames.

        Test ID: BM01p
        Given: Four saved frames and a history of four or five frames.
        When: Expand each request.
        Expect: ValueError states that every history must be smaller than T.
        Why: Every requested prediction requires a later target after its complete input history.
        """
        for history in (4, 5):
            values = small_benchmark()
            values["histories"] = [history]
            with self.subTest(history=history), self.assertRaisesRegex(ValueError, "smaller than T"):
                self.expand(values)

    def test_history_requires_a_positive_integer(self):
        """This test aims to verify that expand_benchmark rejects nonpositive history counts.

        Test ID: BM01q
        Given: A history of zero or minus one.
        When: Expand each request.
        Expect: ValueError identifies history.
        Why: A next-frame model must observe at least one complete input frame.
        """
        for history in (0, -1):
            values = small_benchmark()
            values["histories"] = [history]
            with self.subTest(history=history), self.assertRaisesRegex(ValueError, "history"):
                self.expand(values)

    def test_history_rejects_boolean_and_fractional_counts(self):
        """This test aims to verify that expand_benchmark does not coerce history types into integer counts.

        Test ID: BM01r
        Given: A history of True, 1.0 or the string 1.
        When: Expand each request.
        Expect: TypeError identifies history.
        Why: Ambiguous numeric declarations must not silently select different windows.
        """
        for history in (True, 1.0, "1"):
            values = small_benchmark()
            values["histories"] = [history]
            with self.subTest(history=history), self.assertRaisesRegex(TypeError, "history"):
                self.expand(values)

    def test_derived_model_parameters_cannot_be_overridden(self):
        """This test aims to verify that expand_benchmark owns the model parameters determined by scientific fields.

        Test ID: BM01s
        Given: A model attempts to set in_channels, out_channels, size or residual_channels.
        When: Expand each request.
        Expect: ValueError names the attempted derived parameter.
        Why: Manual overrides must not contradict history packing, target channels or the common grid.
        """
        for name, value in (("in_channels", 9), ("out_channels", 9),
                            ("size", [4, 4]), ("residual_channels", [0])):
            values = small_benchmark()
            values["models"]["fno"][name] = value
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                self.expand(values)

    def test_case_parameters_cannot_override_common_numerics(self):
        """This test aims to verify that expand_benchmark rejects case-local replacements for shared numerical settings.

        Test ID: BM01t
        Given: A case repeats T or dt already present in the common data parameters.
        When: Expand each request, even when the repeated value is equal.
        Expect: ValueError identifies a common-parameter override.
        Why: The shared observation schedule must have one unambiguous declaration.
        """
        for name in ("T", "dt"):
            values = small_benchmark()
            values["cases"][0]["parameters"][name] = values["data"]["parameters"][name]
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "override common parameters"):
                self.expand(values)

    def test_unknown_structural_settings_are_rejected(self):
        """This test aims to verify that expand_benchmark rejects misspelled structural settings.

        Test ID: BM01u
        Given: An invented_option key in the benchmark root, data, case or trainer object.
        When: Expand each otherwise valid request.
        Expect: ValueError names invented_option.
        Why: Unknown settings must not be silently ignored while a different experiment runs.
        """
        for section in ("root", "data", "case", "trainer"):
            values = small_benchmark()
            target = values if section == "root" else values["cases"][0] if section == "case" else values[section]
            target["invented_option"] = 1
            with self.subTest(section=section), self.assertRaisesRegex(ValueError, "invented_option"):
                self.expand(values)

    def test_unknown_model_names_are_rejected(self):
        """This test aims to verify that expand_benchmark refuses unsupported model families.

        Test ID: BM01v
        Given: A models entry named unknown_model.
        When: Expand the request.
        Expect: ValueError identifies model.name.
        Why: A mistyped family must not silently become another operator architecture.
        """
        values = small_benchmark()
        values["models"] = {"unknown_model": {"hidden_channels": 4}}
        with self.assertRaisesRegex(ValueError, "model.name"):
            self.expand(values)

    def test_no_trajectory_role_can_be_empty(self):
        """This test aims to verify that expand_benchmark refuses a split with an empty scientific role.

        Test ID: BM01w
        Given: Zero validation groups, zero test groups or twenty records all assigned to validation and test.
        When: Expand each single-holdout request.
        Expect: ValueError before any preparation is generated.
        Why: Training and both held-out roles must each own whole trajectories.
        """
        for role in ("train", "val", "test"):
            values = small_benchmark()
            if role == "train":
                values["data"]["n_records"] = 20
            else:
                values["data"]["split"][f"n_{role}_groups"] = 0
            with self.subTest(role=role), self.assertRaises(ValueError):
                self.expand(values)

    def test_repeated_holdout_requires_one_repeat(self):
        """This test aims to verify that expand_benchmark rejects a request for multiple repeated holdouts.

        Test ID: BM01x
        Given: A repeated holdout with two repeats.
        When: Expand the benchmark request.
        Expect: ValueError requires repeated_holdout with n_repeats=1.
        Why: Repeated holdout benchmarks support a single assignment per case.
        """
        values = small_benchmark()
        values["data"]["split"]["n_repeats"] = 2
        with self.assertRaisesRegex(ValueError, "n_repeats=1"):
            self.expand(values)

    def test_group_kfold_requires_enough_trajectories(self):
        """This test aims to verify that expand_benchmark rejects more group folds than generated trajectories.

        Test ID: BM01af
        Given: A six-fold request for five trajectories.
        When: Expand the benchmark request.
        Expect: A ValueError identifying n_splits.
        Why: Every fold needs a trajectory to validate and test.
        """
        values = small_benchmark()
        values["data"]["n_records"] = 5
        values["data"]["split"] = {"policy": "group_kfold", "n_splits": 6, "seed": 43}
        with self.assertRaisesRegex(ValueError, "n_splits"):
            self.expand(values)

    def test_eight_ranks_allow_validation_sampler_padding(self):
        """This test aims to verify that expand_benchmark accepts eight-rank validation with sampler padding.

        Test ID: BM01y
        Given: A single repeated holdout reserves ten validation trajectories, producing ten recursive validation samples.
        When: Expand the request with eight GPU workers per node.
        Expect: All 60 runs retain eight devices even though ten is not divisible by eight.
        Why: The supported padded validation policy must not block the configured distributed run.
        """
        values = json.loads(EXAMPLE.read_text())
        values["trainer"]["devices"] = 8
        values["data"]["split"] = {
            "policy": "repeated_holdout", "n_repeats": 1, "n_val_groups": 10,
            "n_test_groups": 16, "test_policy": "fixed", "seed": 43,
        }
        runs = self.expand(values)
        self.assertEqual(len(runs), 60)
        self.assertTrue(all(run["trainer"]["devices"] == 8 for run in runs))

    def test_two_explicit_devices_are_accepted_for_all_example_histories(self):
        """This test aims to verify that expand_benchmark accepts two explicitly selected devices without hardware probing.

        Test ID: BM01z
        Given: The checked-in example uses GPU indices [0,2], producing world size two.
        When: Expand the benchmark with hardware resolution patched to fail if called.
        Expect: All 240 runs retain [0,2], with sixteen validation trajectories in each fold.
        Why: Explicit visible-device selection must be supported while matrix inspection remains hardware independent.
        """
        values = json.loads(EXAMPLE.read_text())
        values["trainer"]["devices"] = [0, 2]
        with patch.object(benchmark, "trainer_options", side_effect=AssertionError("hardware probe")):
            runs = self.expand(values)
        self.assertEqual(len(runs), 240)
        self.assertTrue(all(run["trainer"]["devices"] == [0, 2] for run in runs))

    def test_time_spacing_must_be_positive_and_finite(self):
        """This test aims to verify that expand_benchmark refuses unusable common observation spacings.

        Test ID: BM01aa
        Given: Common dt is zero, negative, NaN or positive infinity.
        When: Read and expand each JSON request.
        Expect: ValueError before a simulation is prepared.
        Why: Nonpositive or nonfinite observation intervals cannot define valid next-frame prediction times.
        """
        for dt in (0, -0.01, float("nan"), float("inf")):
            values = small_benchmark()
            values["data"]["parameters"]["dt"] = dt
            with self.subTest(dt=dt), self.assertRaises(ValueError):
                self.expand(values)

    def test_time_spacing_does_not_coerce_booleans_or_strings(self):
        """This test aims to verify that expand_benchmark rejects nonnumeric observation spacings.

        Test ID: BM01ac
        Given: Common dt is True, False or the string 0.01.
        When: Read and expand each otherwise valid request.
        Expect: TypeError identifies dt before any scientific preparation is created.
        Why: Boolean and string settings must not silently change the physical next-frame interval.
        """
        for dt in (True, False, "0.01"):
            values = small_benchmark()
            values["data"]["parameters"]["dt"] = dt
            with self.subTest(dt=dt), self.assertRaisesRegex(TypeError, "dt"):
                self.expand(values)

    def test_checked_in_recipes_validate_and_sample_before_solver_execution(self):
        """This test aims to verify that every checked-in benchmark recipe reaches real Datum sampling with valid parameters.

        Test ID: BM01ab
        Given: The fifteen expanded source recipes at N=128 (N=256 for narrow ridges) and T=50, with numerical execution replaced by a first-job inspector.
        When: Dispatch each source through Datum and consume its first sampled initial-condition job without calling its solver.
        Expect: Every recipe supplies one initial-condition job, 50 times spaced by 0.01 and its declared one or two channels.
        Why: Structural benchmark parsing alone cannot detect unsupported numerical keywords or invalid sampler settings; this check does not attest solver accuracy.
        """
        def inspect_first_job(solver, jobs, *, workers, n_records):
            return next(iter(jobs))

        modules = ("diffusion", "wave", "advection", "burgers", "shear_advection", "navier_stokes", "vortex_patches")
        sources = {}
        for run in self.runs:
            source = run["data"]["generate"]["source"]
            sources.setdefault(source["source_id"], source)
        with ExitStack() as stack:
            for name in modules:
                module = importlib.import_module(f"datum.sources.generated.{name}")
                stack.enter_context(patch.object(module, "_generate_records", side_effect=inspect_first_job))
            for name, source in sources.items():
                with self.subTest(case=name):
                    args, kwargs, metadata = generate(GeneratedSourceConfig(**source))
                    expected_channels = 2 if source["problem"] == "controlled_wave" else 1
                    self.assertEqual(len(metadata["channel_names"]), expected_channels)
                    np.testing.assert_allclose(metadata["times"], np.arange(50) * 0.01, rtol=1e-14, atol=1e-15)
                    self.assertEqual(metadata["provenance"]["record_index"], 0)

    def test_checked_in_models_construct_at_the_requested_grid(self):
        """This test aims to verify that every distinct checked-in model configuration constructs at its requested spatial scale.

        Test ID: BM01ad
        Given: The example's four model families, one- or two-channel fields, ten-frame histories, and 64-by-64 training reference grids.
        When: Construct each of the eight distinct models on CPU, releasing it before constructing the next without evaluating any fields.
        Expect: Every constructor returns a PyTorch module with the requested input and output channel counts.
        Why: Signature validation cannot establish that numerical builder settings and declared shearlet banks work at the actual requested scale; this checks construction, not forward accuracy or training capacity.
        """
        settings = {
            json.dumps(run["model"], sort_keys=True): run["model"]
            for run in self.runs
        }
        self.assertEqual(len(settings), 8)
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            for config in settings.values():
                parameters = config["parameters"]
                with self.subTest(model=config["name"], inputs=parameters["in_channels"]):
                    model = benchmark._build_model(config)
                    try:
                        self.assertIsInstance(model, torch.nn.Module)
                        self.assertEqual(model.in_channels, parameters["in_channels"])
                        self.assertEqual(model.out_channels, parameters["out_channels"])
                    finally:
                        del model
        finally:
            torch.set_num_threads(previous_threads)

    def test_example_pins_the_same_shear_schedule_for_sno_and_lsno(self):
        """This test aims to verify that the benchmark explicitly fixes the same shearlet schedule for SNO and LSNO.

        Test ID: BM01ae
        Given: The checked-in 256-by-256 benchmark with both SNO and LSNO across fifteen cases with ten-frame histories.
        When: Expand its model configurations without constructing their banks.
        Expect: Every SNO and LSNO run contains the explicit list [1,1,2,2,4,4,8] for shears.
        Why: The experiment must retain its declared directional resolution even if package defaults change later.
        """
        for run in self.runs:
            if run["model"]["name"] in ("sno", "lsno"):
                with self.subTest(output=run["output_dir"]):
                    self.assertEqual(
                        run["model"]["parameters"]["shears"],
                        [1, 1, 2, 2, 4, 4, 8],
                    )


class BenchmarkPreparationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="spectralop-benchmark-preparation-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.runs = benchmark.expand_benchmark(write_request(self.root, small_benchmark()))
        self.prepared = Path(self.runs[0]["data"]["path"])

    def test_preparation_is_generated_once_per_case(self):
        """This test aims to verify that prepare_benchmark generates shared scientific data once for multiple history comparisons.

        Test ID: BM02a
        Given: Two FNO histories of one fifty-trajectory diffusion case with no saved preparation.
        When: Prepare both runs with a counting wrapper around real generation.
        Expect: Exactly one generation call targets the case directory.
        Why: Comparisons must reuse one generated scientific population instead of independently simulating each fit.
        """
        original = benchmark._generate_preparation
        with patch.object(benchmark, "_generate_preparation", wraps=original) as generate_data:
            benchmark.prepare_benchmark(self.runs)
        self.assertEqual(generate_data.call_count, 1)
        self.assertEqual(generate_data.call_args.args[1], self.prepared)

    def test_prepared_holdout_has_disjoint_thirty_ten_ten_groups(self):
        """This test aims to verify that prepare_benchmark saves the intended disjoint whole-trajectory assignment.

        Test ID: BM02b
        Given: Fifty generated diffusion trajectories and a fixed holdout requesting ten validation and ten test groups.
        When: Prepare the case and load its authoritative Datum memberships.
        Expect: Train, validation and test contain 30, 10 and 10 unique groups with no shared group or record ID.
        Why: Correct requested counts alone do not establish the persisted separation used by every model.
        """
        benchmark.prepare_benchmark(self.runs)
        records, plan = load_prepared(self.prepared)
        fold = plan.folds[0]
        self.assertEqual(len(records), 50)
        groups = [{ref.group_id for ref in getattr(fold, role)} for role in ("train", "val", "test")]
        identities = [{ref.record_id for ref in getattr(fold, role)} for role in ("train", "val", "test")]
        self.assertEqual([len(group) for group in groups], [30, 10, 10])
        for left, right in itertools.combinations(range(3), 2):
            self.assertFalse(groups[left] & groups[right])
            self.assertFalse(identities[left] & identities[right])
        self.assertEqual(set.union(*identities), {record.record_id for record in records})

    def test_published_run_paths_are_relative_to_the_shared_case(self):
        """This test aims to verify that prepare_benchmark publishes portable paths for every fit sharing a case.

        Test ID: BM02c
        Given: Two history runs beneath one case's runs directory.
        When: Prepare the case and inspect each run's config.json.
        Expect: output_dir is '.', data.path is '../..', and both resolve to the actual run and case locations.
        Why: Moving the complete problem directory must preserve every fit's connection to its shared arrays and folds.
        """
        benchmark.prepare_benchmark(self.runs)
        for run in self.runs:
            output = Path(run["output_dir"])
            saved = json.loads((output / "config.json").read_text())
            self.assertEqual(saved["output_dir"], ".")
            self.assertEqual(saved["data"]["path"], "../..")
            self.assertEqual((output / saved["output_dir"]).resolve(), output)
            self.assertEqual((output / saved["data"]["path"]).resolve(), self.prepared)

    def test_published_group_folds_share_one_rotating_partition(self):
        """This test aims to verify that prepare_benchmark publishes each fit against its assigned shared fold.

        Test ID: BM02j
        Given: Fifty diffusion trajectories, five folds and two input histories.
        When: Prepare the case and read every fit's published configuration and its saved fold.
        Expect: Both histories use the same five disjoint 30/10/10 splits, with each trajectory validated and tested once.
        Why: Reusing fold zero for later fits would silently repeat the same validation population.
        """
        values = small_benchmark()
        values["data"]["split"] = {"policy": "group_kfold", "n_splits": 5, "seed": 43}
        runs = benchmark.expand_benchmark(write_request(self.root, values))
        benchmark.prepare_benchmark(runs)
        records, plan = load_prepared(self.prepared)
        all_groups = {record.group_id for record in records}
        self.assertEqual(len(plan.folds), 5)
        validation_groups = []
        test_groups = []
        for index, fold in enumerate(plan.folds):
            train = {ref.group_id for ref in fold.train}
            val = {ref.group_id for ref in fold.val}
            test = {ref.group_id for ref in fold.test}
            self.assertEqual((len(train), len(val), len(test)), (30, 10, 10))
            self.assertEqual(train | val | test, all_groups)
            self.assertTrue(train.isdisjoint(val) and train.isdisjoint(test) and val.isdisjoint(test))
            validation_groups.extend(val)
            test_groups.extend(test)
            for history in values["histories"]:
                output = self.prepared / "runs" / f"fno-history-{history}-fold-{index}"
                saved = json.loads((output / "config.json").read_text())
                self.assertEqual((output / saved["data"]["path"]).resolve(), self.prepared)
                self.assertEqual(saved["data"]["fold"], index)
        self.assertCountEqual(validation_groups, all_groups)
        self.assertCountEqual(test_groups, all_groups)

    def test_matching_preparation_and_configs_are_reused_without_writes(self):
        """This test aims to verify that prepare_benchmark reuses identical scientific artifacts and run settings unchanged.

        Test ID: BM02d
        Given: An already prepared case and a generation function patched to raise if invoked.
        When: Prepare the same expanded runs again.
        Expect: No generation and exactly identical bytes for every scientific and configuration file.
        Why: Inspecting or scheduling existing comparisons must not redraw folds or replace their recorded inputs.
        """
        benchmark.prepare_benchmark(self.runs)
        expected = snapshot_files(self.prepared)
        with patch.object(benchmark, "_generate_preparation", side_effect=AssertionError("unexpected regeneration")):
            benchmark.prepare_benchmark(self.runs)
        self.assertEqual(snapshot_files(self.prepared), expected)

    def test_changed_source_is_rejected_without_overwrite(self):
        """This test aims to verify that prepare_benchmark refuses a source that differs from saved scientific data.

        Test ID: BM02e
        Given: A prepared generation seed of 31 and otherwise identical run requests changed to seed 32.
        When: Prepare the changed requests.
        Expect: A source mismatch error and unchanged preparation/configuration bytes.
        Why: The same case directory must not silently substitute another initial-condition population.
        """
        benchmark.prepare_benchmark(self.runs)
        expected = snapshot_files(self.prepared)
        changed = deepcopy(self.runs)
        for run in changed:
            run["data"]["generate"]["source"]["generation_seed"] = 32
        with self.assertRaisesRegex(ValueError, "source.*does not match"):
            benchmark.prepare_benchmark(changed)
        self.assertEqual(snapshot_files(self.prepared), expected)

    def test_changed_split_is_rejected_without_overwrite(self):
        """This test aims to verify that prepare_benchmark refuses changed split settings for an existing case.

        Test ID: BM02f
        Given: A saved split seed of 43 and otherwise identical run requests changed to seed 44.
        When: Prepare the changed requests.
        Expect: A split mismatch error and unchanged scientific and configuration files.
        Why: Saved memberships must remain authoritative across model comparisons.
        """
        benchmark.prepare_benchmark(self.runs)
        expected = snapshot_files(self.prepared)
        changed = deepcopy(self.runs)
        for run in changed:
            run["data"]["generate"]["split"]["seed"] = 44
        with self.assertRaisesRegex(ValueError, "split.*does not match"):
            benchmark.prepare_benchmark(changed)
        self.assertEqual(snapshot_files(self.prepared), expected)

    def test_changed_run_settings_are_rejected_without_overwrite(self):
        """This test aims to verify that prepare_benchmark refuses to replace an existing fit's different configuration.

        Test ID: BM02g
        Given: Published run settings with the default optimizer and a later request changing the first fit's learning rate.
        When: Prepare the modified run matrix against the same scientific data.
        Expect: An existing-configuration error and exactly unchanged saved file bytes.
        Why: An experiment directory must not silently change its training meaning between preparation and execution.
        """
        benchmark.prepare_benchmark(self.runs)
        expected = snapshot_files(self.prepared)
        changed = deepcopy(self.runs)
        changed[0]["training"]["optimizer"]["lr"] = 0.1
        with self.assertRaisesRegex(ValueError, "existing configuration differs"):
            benchmark.prepare_benchmark(changed)
        self.assertEqual(snapshot_files(self.prepared), expected)

    def test_corrupt_arrays_are_rejected_without_regeneration(self):
        """This test aims to verify that prepare_benchmark detects corrupted saved scientific arrays before reuse.

        Test ID: BM02h
        Given: A prepared case with one NumPy byte changed and generation patched to raise if invoked.
        When: Prepare the same run matrix again.
        Expect: An array-checksum error and no change to the corrupted preparation or published configurations.
        Why: Integrity failures must not be concealed by silently generating a replacement scientific population.
        """
        benchmark.prepare_benchmark(self.runs)
        array = next((self.prepared / "data").rglob("*.npy"))
        contents = bytearray(array.read_bytes())
        contents[-1] ^= 1
        array.write_bytes(contents)
        expected = snapshot_files(self.prepared)
        with patch.object(benchmark, "_generate_preparation", side_effect=AssertionError("unexpected repair")):
            with self.assertRaisesRegex(ValueError, "array checksum mismatch"):
                benchmark.prepare_benchmark(self.runs)
        self.assertEqual(snapshot_files(self.prepared), expected)

    def test_every_run_in_one_call_must_match_its_shared_preparation(self):
        """This test aims to verify that prepare_benchmark checks later runs against the same case's saved source.

        Test ID: BM02i
        Given: Two histories share one case directory, but the second run requests generation seed 32 instead of 31.
        When: Prepare both requests together with no existing scientific data.
        Expect: A source mismatch error before the second run's config.json is published.
        Why: Preparing one case once must not bypass scientific-request checks for later fits that reuse its directory.
        """
        self.runs[1]["data"]["generate"]["source"]["generation_seed"] = 32
        with self.assertRaisesRegex(ValueError, "source.*does not match"):
            benchmark.prepare_benchmark(self.runs)
        self.assertTrue((Path(self.runs[0]["output_dir"]) / "config.json").is_file())
        self.assertFalse((Path(self.runs[1]["output_dir"]) / "config.json").exists())


if __name__ == "__main__":
    unittest.main()
