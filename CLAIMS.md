# Claims

Every number or capability this repository states about model behaviour is
listed here, with the receipt that backs it. If it is not in this table, we do
not claim it. There are **no accuracy claims yet**: nothing has been evaluated
against ground truth (see "Where this is going" in the README).

| Claim | Evidence | Command | Commit | Hardware |
|---|---|---|---|---|
| Qwen3.5-4B (Q4_K_M) in llama.cpp, given the JSON schema generated from `aumrie.inventory.schema`, decoded all 6 requests (3 photos x auto and storage modes) under the schema constraint, with no fallback to unconstrained decoding; 5 replies parsed as they were and 1 needed the truncation repair below | [`receipts/2026-12-21-snapshot-qwen3.5-4b-cpu/`](receipts/2026-12-21-snapshot-qwen3.5-4b-cpu/README.md), `*.snapshot.json` field `structured` | `aumrie snapshot <images> [--mode storage] --out <dir>` | `0ab957d` | i9-12950HX laptop CPU, 12 threads, no GPU, shared machine |
| With grounding on, every returned item row carried a 0-1000 box except one row cut off by the token cap (61 of 62 rows) | same receipt, `*.snapshot.json` | same | `0ab957d` | same |
| One reply hit the 2048-token cap mid-object and was recovered by the repair step (`closed truncated JSON`) | same receipt, `pantry-shelf.storage.snapshot.json` field `repairs` | same, `--mode storage` | `0ab957d` | same |
| A snapshot of one 1024 px sample photo took 171 to 545 s wall time on this CPU (18 s for a cached-prompt repeat) | same receipt, results table | same | `0ab957d` | same, under load average 25 to 28 |

Observed failures (missed door shelf in auto mode, repeated rows, a pantry
called a fridge, cans read as a dish, a repetition loop) are listed in the
receipt README. They are observations on three photos, not error rates.
