# Bug-hunt benchmark

Real NumPy code from other projects, annotated with named sizes, plus
realistic seeded shape bugs. It comes from the bug hunt in
[#25](https://github.com/sofeikov/numty/issues/25). Use it to score a
change to the checker: more bugs caught, and no new errors on the clean
files.

| Target | Areas | Results |
|---|---|---|
| filterpy 2.0.0 | `kalman`, `ukf`, `ekf_ckf`, `info_sqrt` | [#338](https://github.com/sofeikov/numty/issues/338) |
| scipy.signal 1.18.1 | `lti_conversion`, `ltisys`, `savgol_zi` | [#339](https://github.com/sofeikov/numty/issues/339) |
| statsmodels 0.15.0 | `mnlogit`, `var`, `linear_model`, `pca` | [#340](https://github.com/sofeikov/numty/issues/340) |
| python-control 0.10.2 (main `bfe9380`) | `statesp`, `statefbk`, `timeresp` | [#341](https://github.com/sofeikov/numty/issues/341) |
| scipy.stats 1.18.1 | `matrix_normal`, `mvn`, `wishart`, `multinomial` | [#343](https://github.com/sofeikov/numty/issues/343) |
| hmmlearn 0.3.3 | `gaussian`, `gmm`, `base_discrete` | [#342](https://github.com/sofeikov/numty/issues/342) |

Each area has these files:

- `clean.py`: a standalone extract that uses only numpy and numty. It is
  annotated, and should check clean.
- `harness.py`: deterministic calls with sizes that never coincide.
- `ref_check.py`: compares `clean.py` with the upstream library. It needs
  that library installed.
- `mutants/`: one `.patch` per seeded bug, a unified diff against `clean.py`.
  Its first added line, `# MUTANT: ...`, describes the bug. The scorer builds
  the full files in a temp directory; `uv run python bench/hunt/mutants.py
  unpack AREA DIR` writes them out to read or run, and `pack AREA` turns
  `mutants/*.py` back into patches.
- `NOTES.md`: what was extracted, the `# NUMTY:` escapes, and the table of
  seeded bugs.

## Scoring

The scorer is run on demand, when a change to the checker needs a
score. It is not part of CI and not a step of a regular pull request.

```sh
uv run python bench/hunt/score.py bench/hunt/filterpy/kalman             # static and runtime
uv run python bench/hunt/score.py --static-only bench/hunt/statsmodels/*  # static only
uv run python bench/hunt/score.py --static-only bench/hunt/*/* > after.txt  # all 21 areas
```

Areas are scored in parallel, one process per area; `--jobs N` sets how
many run at once (default: the CPU count, `--jobs 1` runs them one after
another). Within an area the two mypy modes run side by side, and the
largest areas start first. With an empty cache, all 21 areas take about
19 minutes on a 10-core laptop (94 minutes of CPU time, about what
`--jobs 1` takes); `filterpy/kalman` alone takes 16 of them. The output is printed in the order the areas were given, so two
runs diff line for line. Paths without a `clean.py`, such as the
`_results/` files that `bench/hunt/*/*` also matches, are skipped. Each
area keeps a mypy cache under the temp directory, in
`numty-hunt-cache/<plugin hash>/`; an edit to `numty_plugin` starts a
fresh one.

The scorer runs mypy in both modes: default, and `mypy-names.ini`. A
mutant counts as caught in a mode when it has an error that the clean
file lacks. At runtime, each mutant is classed as one of:

- `crash`: it raises.
- `silent`: it runs, but its outputs differ from the clean file's.
- `same`: its outputs equal the clean file's. It is not counted as a bug.

The per-area result goes to `score.json`, which is not tracked. Recorded
totals are in `_results/`, one file per numty commit.

### Comparing two runs

`compare.py` takes two outputs of `score.py` and prints, per area, the
summary lines and only the mutants whose flag changed (`[D]` caught in
default mode, `[N]` caught only with `numty-names`, `[-]` not caught),
then the totals of both runs:

```sh
git switch main && uv run python bench/hunt/score.py --static-only bench/hunt/*/* > before.txt
git switch my-branch && uv run python bench/hunt/score.py --static-only bench/hunt/*/* > after.txt
uv run python bench/hunt/compare.py before.txt after.txt
```

### On GitHub Actions

The `Bug-hunt bench` workflow (`.github/workflows/bench.yml`) runs only
when dispatched. It scores each area statically in its own job, on the
dispatched ref and on a base ref, and writes the per-mutant diff to the
run's summary. The outputs are kept as artifacts.

```sh
gh workflow run bench.yml --ref my-branch                       # all areas, against main
gh workflow run bench.yml --ref my-branch -f areas="filterpy statsmodels/var" -f ref=main
gh run watch                                                    # then open the run's summary
```

`areas` takes targets (`filterpy`) or single areas (`filterpy/kalman`),
separated by spaces; empty means all. `ref` is the branch, tag or commit
to compare against (default `main`).
