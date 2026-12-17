# C coding standards

Every C function must meet **both** limits, including static and inline functions.

- Cyclomatic complexity **< 10**. A score of 10 fails.
- NPath complexity **< 200**. A score of 200 fails.

Split functions that exceed either limit. No exceptions or suppressions. Keep inference in C11.

## Check the limits

Run `make check` in a Git checkout with Clang and Python 3.8 or newer. It builds the CLI, checks the functions and tests the checker. Use `make check-complexity` for the per-function report alone.

[The checker](tools/complexity.py) reads Clang's C11 syntax tree for each tracked or non-ignored `.c` and `.h` file. Headers must compile on their own. It counts definitions in the default build configuration, including decisions from expanded macros.

Cyclomatic complexity starts at one. Each `if`, loop, `?:`, `&&` and `||` adds one.

The NPath check uses a conservative upper bound. Sequential path counts multiply. Branch alternatives add, with one path for an omitted `else`. Conditions multiply the branch count. Loops count the body plus one bypass path, multiplied by the loop controls. Short-circuit operators count the left operand's paths times one plus the right operand's paths. Early exits do not discount later decisions. This can overcount infeasible paths.

The checker fails on unsupported control flow such as `switch` or `goto`. Extend the checker and its tests before introducing those constructs.
