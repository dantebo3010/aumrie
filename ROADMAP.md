# aumrie roadmap

Every line below is one issue. Status, size and priority live on the
[Darg Labs roadmap board](https://github.com/orgs/darg-labs/projects/1) (area: Perception).
Nothing goes on this page without an issue. To pick something up, comment on the issue
(see [`CONTRIBUTING.md`](CONTRIBUTING.md)).

## Now

- Write the consent, licensing and split protocol for a sealed door-interaction evaluation set ([#1](https://github.com/darg-labs/aumrie/issues/1)).
- Benchmark the pinned small open VLMs for snapshot reads on CPU: speed and schema validity, not accuracy ([#5](https://github.com/darg-labs/aumrie/issues/5)).
- Benchmark OWLv2 and Grounding DINO item localisation on CPU ([#6](https://github.com/darg-labs/aumrie/issues/6)).
- Fix auto mode reading storage photos as dishes and pantries as fridges, as seen in the CPU receipt ([#7](https://github.com/darg-labs/aumrie/issues/7)).
- Add property-based tests for applying take/put events to an inventory ([#9](https://github.com/darg-labs/aumrie/issues/9)).
- Test the web app's S3 storage backend against MinIO in CI ([#10](https://github.com/darg-labs/aumrie/issues/10)).
- Refuse non-local requests to the web app unless explicitly allowed ([#11](https://github.com/darg-labs/aumrie/issues/11)).
- Write a step-by-step tutorial for snapshot mode on a laptop CPU with llama.cpp ([#12](https://github.com/darg-labs/aumrie/issues/12)).
- Document the clip directory format and judgement rows with a worked example ([#13](https://github.com/darg-labs/aumrie/issues/13)).
- Verify that the legacy `[interaction]` pose extra installs on a clean CPU machine, and record working versions ([#14](https://github.com/darg-labs/aumrie/issues/14)).

## Next

- Record a first dev split of consented door-interaction clips with take/put labels ([#2](https://github.com/darg-labs/aumrie/issues/2)).
- Add an `aumrie eval` command that scores judgements with confidence intervals ([#3](https://github.com/darg-labs/aumrie/issues/3)).
- Compare pose-only, VLM-only and combined take/put judgements on the same clips ([#4](https://github.com/darg-labs/aumrie/issues/4)).
- Improve snapshot recall on fridge door shelves and stop duplicate item rows ([#8](https://github.com/darg-labs/aumrie/issues/8)).
- Add a maintained CPU pose backend alongside the legacy mmcv-full 1.5 stack ([#15](https://github.com/darg-labs/aumrie/issues/15)).
- Fit the slicer's thresholds and door zone on dev clips instead of the 2024 hand-tuned values ([#16](https://github.com/darg-labs/aumrie/issues/16)).

## Later

- Run the pose trigger on an edge board (Raspberry Pi 5 or Jetson-class) and record frames per second ([#17](https://github.com/darg-labs/aumrie/issues/17)).
- Decide whether item crops need deblurring, and add a deblur step if they do ([#18](https://github.com/darg-labs/aumrie/issues/18)).
