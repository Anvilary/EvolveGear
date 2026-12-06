# Standalone experiment tooling

The product source includes the benchmark facade, adapters and stage fixtures, plus offline cost analysis. Run the deterministic fixtures with `python -m pytest experiments/tests -ra`. For existing local result files, see `python experiments/scripts/aggregate.py --help` and `python experiments/scripts/compare_arms.py --help`. The tools read results and use the same pricing and ledger code as the product.

The local runtime timing utility is `scripts/benchmark_release.py`. It drives installed hook scripts with synthetic state and calls no provider. Use the [pinned TokenEconomizer research documentation](https://github.com/microsoft/TokenEconomizer/tree/7993da53b42288263e2837c96707a2fc30f90066/experiments) for the full paper reproduction setup. The product test inventory covers the runtime and these standalone tools.
