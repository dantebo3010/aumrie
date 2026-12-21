# Receipt: shelf snapshots with Qwen3.5-4B on CPU (2026-12-21)

A smoke test of the snapshot path (`aumrie snapshot`) against a local open VLM,
CPU only. It shows that the mechanics work end to end: image in,
schema-constrained JSON out, validated against the pydantic schema, with a box
per item. **It is not an evaluation.** Three photos, one run each, no ground
truth, no repeats.

## Setup

| | |
|---|---|
| Model | Qwen3.5-4B (Apache-2.0), `ggml-org/Qwen3.5-4B-GGUF` @ `8d43d974efc48399cb58957ad49c8b26bf5a109c` |
| Weights | `Qwen3.5-4B-Q4_K_M.gguf` sha256 `217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14` |
| Projector | `mmproj-Qwen3.5-4B-Q8_0.gguf` sha256 `5a5ba634d46f9888599963bfc52194eadf099e1efdbee46d71957d911cf62654` |
| Runtime | llama.cpp `llama-server` release b13171 (`88405c1af`), CPU build |
| Hardware | Intel Core i9-12950HX laptop CPU, 12 threads given to the server, no GPU offload (`-ngl 0`) |
| Load | The machine was shared; load average was roughly 25 to 28 during the run, so times are pessimistic and noisy |
| Run window | 2026-12-21T21:55:00Z to 2026-12-21T22:22:07Z |
| aumrie | commit `8a107ea` (the `overlay` command is in the same tree) |
| Images | the three files in [`data/samples/`](../../data/samples/SOURCES.md), 1024 px long side |

Server:

```sh
llama-server -m Qwen3.5-4B-Q4_K_M.gguf --mmproj mmproj-Qwen3.5-4B-Q8_0.gguf \
  --host 127.0.0.1 --port 8095 -c 8192 -t 12 -ngl 0 --no-mmproj-offload \
  --alias qwen3.5-4b-q4_k_m
```

Client (defaults: `AUMRIE_VLM_MAX_TOKENS=2048`, `AUMRIE_VLM_IMAGE_MAX_SIDE=1024`,
temperature 0, currency GBP, grounding on; `AUMRIE_VLM_MODEL` unset, so the
model name in each record is the server's alias):

```sh
export AUMRIE_VLM_BASE_URL=http://127.0.0.1:8095/v1
export AUMRIE_VLM_EXTRA_BODY='{"chat_template_kwargs":{"enable_thinking":false}}'
R=receipts/2026-12-21-snapshot-qwen3.5-4b-cpu
IMGS="data/samples/fridge-open-door.jpg data/samples/pantry-shelf.jpg data/samples/fridge-cans.jpg"
aumrie snapshot $IMGS --out $R                  # auto mode
aumrie snapshot $IMGS --mode storage --out $R   # storage mode (writes *.storage.*)
aumrie overlay data/samples/<image>.jpg $R/<stem>.snapshot.json --out $R/<stem>.overlay.jpg
```

Every request was sent with `response_format` set to the JSON schema generated
from `aumrie.inventory.schema`, and llama.cpp accepted it (column "Decoding").
No request fell back to `json_object` or free text.

## Results

| Image | Mode | Wall time (s) | Prompt / completion tokens | Decoding | Repairs | Validated result | Files |
|---|---|---|---|---|---|---|---|
| `fridge-cans.jpg` | auto | 18 | 875 / 84 | json_schema | 0 | dish: Canned Soda | [raw](fridge-cans.raw.txt), [validated](fridge-cans.snapshot.json) |
| `fridge-open-door.jpg` | auto | 273 | 1003 / 1376 | json_schema | 0 | storage / fridge: 4 shelves, 13 item rows (13 with bbox); names: bread, butter, cheese block, juice bottle, meat package, salad container, yogurt cups | [raw](fridge-open-door.raw.txt), [validated](fridge-open-door.snapshot.json), [overlay](fridge-open-door.overlay.jpg) |
| `pantry-shelf.jpg` | auto | 285 | 1003 / 1103 | json_schema | 0 | storage / fridge: 2 shelves, 11 item rows (11 with bbox); names: bananas, biscuits, bread, butter, cereal, cheese, jars, nutella, pringles, tomatoes | [raw](pantry-shelf.raw.txt), [validated](pantry-shelf.snapshot.json), [overlay](pantry-shelf.overlay.jpg) |
| `fridge-cans.jpg` | storage | 171 | 870 / 386 | json_schema | 1 | storage / fridge: 2 shelves, 3 item rows (3 with bbox); names: soda can | [raw](fridge-cans.storage.raw.txt), [validated](fridge-cans.storage.snapshot.json), [overlay](fridge-cans.storage.overlay.jpg) |
| `fridge-open-door.jpg` | storage | 334 | 998 / 1645 | json_schema | 1 | storage / fridge: 4 shelves, 15 item rows (15 with bbox); names: bread, cheese, eggs, juice, meat, milk, soup, yogurt | [raw](fridge-open-door.storage.raw.txt), [validated](fridge-open-door.storage.snapshot.json), [overlay](fridge-open-door.storage.overlay.jpg) |
| `pantry-shelf.jpg` | storage | 545 | 998 / 2048 | json_schema | 2 | storage / fridge: 1 shelf, 20 item rows (19 with bbox); names: bread, cereal, cheese, crackers, nutella, pringles | [raw](pantry-shelf.storage.raw.txt), [validated](pantry-shelf.storage.snapshot.json), [overlay](pantry-shelf.storage.overlay.jpg) |

Wall time is measured by the client and includes image encoding. Token counts
are as reported by the server. From the server log, prompt processing (which
includes the image) ran at about 21 to 26 tokens/s and generation at about 3 to
6 tokens/s.

Repairs, as recorded in each `*.snapshot.json`:

- `inferred kind=storage` (all three storage-mode runs). Storage mode asks for
  the bare inventory schema, which has no `kind` field, so the reader fills it in
  from the requested mode. This is bookkeeping, not a model error.
- `closed truncated JSON` (pantry, storage mode). The reply hit the 2048-token
  cap mid-object; the repair step closed the brackets and dropped the incomplete
  last row's cost.

## What the model got wrong

Judged by eye against the photos; there is no ground truth.

- **Auto mode picked the wrong kind for the cans photo.** A fridge with soda
  cans was read as a *dish* called "Canned Soda". Its 18 s time is also
  unrepresentative: an identical request had just been sent as a probe (65 s),
  so llama.cpp reused the cached prompt (the server log shows 4 new prompt
  tokens for that request).
- **Auto mode missed the fridge door.** In `fridge-open-door.jpg` the door
  holds eggs and several bottles; the auto-mode reply lists only the four main
  shelves. The storage-mode prompt, which mentions door shelves, did return a
  `door` shelf with eggs, juice and milk.
- **Repeated rows.** Both fridge reads list the same name several times on one
  shelf (for example `yogurt cups` twice on the top shelf, `juice bottle` three
  times). Each row has its own box, so some may be separate instances, but the
  output does not merge them and the counts cannot be trusted.
- **The pantry is called a fridge** in both modes.
- **Repetition loop.** In storage mode the pantry read emitted `cereal` thirteen
  times in a row until it hit the token cap. Constrained decoding keeps the JSON
  valid but does not stop a model looping.
- Shelf-life days and costs are the model's guesses and were not checked.

The overlays show the boxes on the main-compartment shelves landing on
plausible objects; their accuracy has not been measured.

## Re-running

The images and their hashes are in `data/samples/SOURCES.md`; the model files
and their hashes are above and in `docs/local-vlm.md`. Temperature is 0, but
llama.cpp CPU output is not bit-for-bit stable across versions and thread
counts, and times depend on machine load. Expect different wording, rows and
times.
