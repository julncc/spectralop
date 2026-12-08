# Code policy

Follow this policy for every implementation, test and documentation change.
Prefer explicit, reusable functions with one coherent responsibility.

## The Zen of Python

The Zen of Python, by Tim Peters, is our guiding standard:

- Beautiful is better than ugly.
- Explicit is better than implicit.
- Simple is better than complex.
- Complex is better than complicated.
- Flat is better than nested.
- Sparse is better than dense.
- Readability counts.
- Special cases aren't special enough to break the rules.
- Although practicality beats purity.
- Errors should never pass silently.
- Unless explicitly silenced.
- In the face of ambiguity, refuse the temptation to guess.
- There should be one—and preferably only one—obvious way to do it.
- Although that way may not be obvious at first unless you're Dutch.
- Now is better than never.
- Although never is often better than *right* now.
- If the implementation is hard to explain, it's a bad idea.
- If the implementation is easy to explain, it may be a good idea.
- Namespaces are one honking great idea—let's do more of those!

## Implementation rules

1. **Name the operation.** Give each function one coherent purpose. Prefer
   ordinary control flow and meaningful intermediate names to nested branches,
   dense expressions or side effects hidden in expressions.
2. **Share meaning, not merely syntax.** Extract a helper when callers share a
   contract. Put shared operations in a neutral module. Avoid copied numerical
   rules, imports from unrelated implementations and frameworks without a
   demonstrated need.
3. **Keep boundaries clear.** Spectral layers and model construction receive
   tensors and explicit settings rather than dataset-specific objects. An
   optional training adapter may compose a model, supervised loss and optimizer
   with Lightning. Model modules must not import that adapter or Lightning.
   Dataset discovery, generation, normalization fitting and time-window packing
   remain separate from the training step; scientific generation belongs to datum.
4. **Use neuralop deliberately.** Reuse its native Fourier layer. Make custom
   layer interfaces and supported backend versions explicit. Do not copy an
   existing backend implementation merely to change surrounding architecture.
   Validate actual integration rather than assuming an interface is compatible.
5. **State the mathematics.** Document the operation, axis order, FFT convention,
   mode counts, normalization, parameter sharing and special frequencies.
   Window-once, squared-window and enriched-basis convolutions are different
   mathematical contracts. A convenient implementation must not silently change
   one into another.
6. **Reject ambiguity and unsupported behavior.** Validate public contracts and
   name the offending argument in useful errors. Do not silently coerce
   incompatible settings, repair nonfinite values or suppress unexpected
   exceptions. Any fallback must be explicit and tested.
7. **Make state and ownership visible.** Avoid mutating caller tensors or
   configuration containers. Document RNG use, parameter initialization,
   grid-dependent buffers and checkpoint behavior. Do not seed globally inside
   model construction. Distinguish mathematical reproducibility from exact
   numerical replay in a particular environment.
8. **Document directly.** Explain behavior and limits without depending on
   another project's implementation or historical decisions. Keep public
   examples, errors and documentation consistent with tested behavior. State
   unverified devices, precisions and grid shapes honestly.
9. **Finish one production file at a time.** State the file's scope before
   editing. Complete that cohesive file with focused tests and documentation,
   verify it and stop for user review. Passing tests does not authorize starting
   the next file. A broad feature request does not override this incremental
   workflow unless the user explicitly expands the implementation unit. Address
   feedback within the current unit before continuing.

## Module names

Give implementation files distinct, descriptive names within each package,
including across subpackages. Standard package markers such as `__init__.py`
are the exception. Use `utils.py` for small shared helpers, including validation,
rather than a separate `_validation.py`. Keep domain-specific numerical
operations in their focused modules.

## Pre-release API changes

Until the first stable release, keep only the current API. Do not add or retain
compatibility wrapper modules, deprecated aliases or fallback import paths solely
to preserve an earlier development API. When an API moves or changes, update its
callers, tests, examples and documentation directly. Public exports for the
current package structure are appropriate; parallel legacy paths are not.
Define the backward-compatibility policy when preparing the first stable release.

## Correctness tests and their documentation

Every implemented behavior needs an independent expected answer or justified
invariant, including relevant invalid inputs. Test outcomes rather than merely
repeating implementation steps. Use analytical modes or fields for numerical
operations and independently constructed expected architecture for builders.

Each test checks **one behavior**. A parameter table may vary inputs for the
same rule; it must not combine unrelated checks. Several assertions may support
one outcome. Keep validation, input ownership, gradients and numerical answers
in separately named tests.

Start each test docstring with **"This test aims to verify that..."** and name
the function and observable behavior. Include:

- **Test ID:** A stable identifier for the case.
- **Given:** Concrete inputs and any deliberately failing dependency.
- **When:** The operation being exercised.
- **Expect:** The observable answer or error.
- **Why:** The correctness risk that the test protects against.

For example, explain that modifying a caller's mode-count list after construction
must not change the model; do not summarize this as "validates configuration."
For floating-point checks, justify tolerances and distinguish approximation
error from exact identities.

Maintain a test case catalog containing executable names and these rationales,
and a test guide containing commands, recorded results and verification limits.
Keep planned checks separate from implemented ones. Preserve existing coverage
when reorganizing tests, and add cases for real coverage gaps rather than test
count alone.
