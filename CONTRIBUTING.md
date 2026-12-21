# Contributing to aumrie

Thanks for helping. aumrie is a Darg Labs open-research project. The
[org-wide guide](https://github.com/darg-labs/.github/blob/main/CONTRIBUTING.md)
applies; this file adds what is specific to this repository.

## Set up and run the tests (three commands)

```sh
git clone https://github.com/darg-labs/aumrie && cd aumrie
uv venv && uv pip install -e ".[app,queue,s3,dev]"
.venv/bin/ruff check . && .venv/bin/python -m pytest -q
```

That is exactly what CI runs on Python 3.10, 3.11 and 3.12. It needs no GPU, no
model download and no network. The heavy extras (`[interaction]`, `[annotate]`,
`[augment]`, `[detect-ssd]`, `[detect-yolo]`) are optional. Keep them out of the
core import path: anything importing torch, mmcv, transformers, OpenCV or
Ultralytics must do it lazily, inside the function that needs it. A test
(`test_core_import_does_not_pull_heavy_deps`) checks this.

To try the snapshot reader against a real local model, see
[`docs/local-vlm.md`](docs/local-vlm.md).

## Find something to work on

- [`ROADMAP.md`](ROADMAP.md): Now / Next / Later, one issue per line.
- [Good first issues in aumrie](https://github.com/darg-labs/aumrie/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22)
- [The Darg Labs roadmap board](https://github.com/orgs/darg-labs/projects/1). aumrie
  issues are in the **Perception** area and carry a `track:` label (mostly
  `track: perception` and `track: benchmarks-and-data`).

**Claim an issue** by commenting on it. A maintainer will assign it to you. If
you stop, say so in a comment so someone else can pick it up.

## The quality bar

A reader must be able to check every claim without trusting us.

1. **Receipts.** Every number in the README or docs links to a committed file
   under `receipts/` (raw model output, the validated result, timings, model
   revision and SHA-256, hardware). Large artefacts such as videos and weights are
   recorded by SHA-256 and location, never committed.
2. **CLAIMS.md.** A pull request that adds or changes a number adds or updates
   its row: claim, evidence file, command, commit and hardware.
3. **Sealed evaluation data is never used for selection.** When the sealed
   door-interaction set exists, prompts, thresholds (`SliceConfig`), models and
   checkpoints are chosen on the dev split only. The sealed split is read only by
   the evaluation script.
4. **Controls next to every win.** Compare a take/put or detection method with
   the simplest baselines on the same clips (for example, pose-only against
   VLM-only against combined), with confidence intervals.
5. **Keep "What doesn't work yet" honest.** If your change finds a limit or a
   failure, add it to the README section. Negative results are welcome.
6. **No leaks.** No secrets, `.env` files, personal paths or footage of people
   who have not consented. Configuration comes from environment variables.

## Pull requests

- Small and focused: one logical change per PR.
- CI green (ruff check, ruff format, pytest on 3.10 to 3.12).
- New behaviour comes with a test on a small committed fixture. Use the fake VLM
  client (`aumrie.vlm.FakeVLMClient`) rather than a live model in tests.
- Link the issue (`Fixes #N`).
- AI-assisted contributions are fine. You are responsible for every line and
  every number, and you must have run what you report.

## Licence of contributions

No CLA and no DCO sign-off. By contributing you agree that your contribution is
licensed under this repository's licence, Apache-2.0 (see `LICENSE`). Files
derived from OpenMMLab's pyskl must keep their OpenMMLab notice. Never add code
that would make the core package depend on an AGPL component. Ultralytics stays
behind the optional `[detect-yolo]` extra.

## Conduct and security

See [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md) and [`SECURITY.md`](SECURITY.md).
