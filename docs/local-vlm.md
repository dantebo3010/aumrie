# Running aumrie on a local vision-language model

aumrie talks to any OpenAI-compatible chat-completions server. The documented
default is an open model on your own machine, on CPU. No paid API is needed.

```sh
export AUMRIE_VLM_BASE_URL=http://127.0.0.1:8095/v1
export AUMRIE_VLM_MODEL=local          # llama.cpp ignores it; Ollama and vLLM need the real name
export AUMRIE_VLM_API_KEY=             # only for servers that want a bearer token
```

## Structured output

aumrie generates a JSON schema from its pydantic inventory models (`aumrie schema`)
and sends it as `response_format: {"type": "json_schema", ...}`. llama.cpp turns
that into a grammar, so the model can only emit JSON in that shape. vLLM (guided
decoding) and Ollama (`format`) accept the same field. If a server rejects it,
the client retries with `json_object` and then with no constraint. Every reply,
constrained or not, goes through the validate-and-repair step
(`aumrie/inventory/repair.py`), and each receipt records which mode was used and
what was repaired.

## Models

These are current open models with GGUF and mmproj files published by `ggml-org`
on Hugging Face. Each is pinned by repository revision and SHA-256. The licence
is the one stated on the upstream model card; check it yourself before you rely
on it.

| Model | Licence | GGUF repo @ revision | Files (SHA-256) |
|---|---|---|---|
| **Qwen3.5-4B** (default, used for the receipt) | Apache-2.0 | `ggml-org/Qwen3.5-4B-GGUF` @ `8d43d974efc48399cb58957ad49c8b26bf5a109c` | `Qwen3.5-4B-Q4_K_M.gguf` `217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14`<br>`mmproj-Qwen3.5-4B-Q8_0.gguf` `5a5ba634d46f9888599963bfc52194eadf099e1efdbee46d71957d911cf62654` |
| Qwen3.5-0.8B (smallest; for slow boards) | Apache-2.0 | `ggml-org/Qwen3.5-0.8B-GGUF` @ `1c0b5292de5ccd62235595d1557c0d70d46c3d9d` | `Qwen3.5-0.8B-Q8_0.gguf` `49738991d8d1441056f9048043a518bf61ff8c83bb51eed9b621358f7797da30`<br>`mmproj-Qwen3.5-0.8B-Q8_0.gguf` `6c956be1be0cedf25f0c0452c0ec3d084608a5207ffca064f28ced88ace4d84d` |
| Qwen3-VL-2B-Instruct | Apache-2.0 | `ggml-org/Qwen3-VL-2B-Instruct-GGUF` @ `ea6a11058182570be6436b9a2e4ee7f7b49f908d` | `Qwen3-VL-2B-Instruct-Q8_0.gguf` `b7802e29f71a9e5b5e3f83f613df898a2204342dcea71a231ea501d481813c39`<br>`mmproj-Qwen3-VL-2B-Instruct-Q8_0.gguf` `69066c8f279ec85ff48ab4059f6ebba0d2932ca57667f2bbdac7d9805bca9e7b` |
| Gemma 4 E2B-it | Apache-2.0 (per model card) | `ggml-org/gemma-4-E2B-it-GGUF` @ `2a8538c2e2d4687953a86c422c7c623cfd022880` | `gemma-4-E2B-it-Q4_0.gguf` `8e30dff3ac4c8434c49a7036fa15564bdbb6044e42bf04550bf1a096ad7e6a52`<br>`mmproj-gemma-4-E2B-it-Q8_0.gguf` `042cc2561806cd3b5cb5efb25cab76911e3100c43cc09d854904f921924b1429` |
| SmolVLM2-500M-Video-Instruct | Apache-2.0 | `ggml-org/SmolVLM2-500M-Video-Instruct-GGUF` @ `ccd7aae53bcb1997355c2f094959e72b3642ce17` | `SmolVLM2-500M-Video-Instruct-Q8_0.gguf` `6f67b8036b2469fcd71728702720c6b51aebd759b78137a8120733b4d66438bc`<br>`mmproj-SmolVLM2-500M-Video-Instruct-Q8_0.gguf` `921dc7e259f308e5b027111fa185efcbf33db13f6e35749ddf7f5cdb60ef520b` |

Only Qwen3.5-4B has been run with aumrie so far (see `receipts/`). The other
rows are candidates for the CPU comparison on the roadmap. **Grounding** (a
`bbox` per item) relies on Qwen-VL-style 0-1000 coordinates. The Qwen models are
trained for this. For the others, treat boxes as unverified, or run with
`--no-grounding` / `AUMRIE_GROUNDING=0`.

## llama.cpp

Use a recent `llama-server` with multimodal (`--mmproj`) support. The receipt
used release `b13171`.

```sh
REV=8d43d974efc48399cb58957ad49c8b26bf5a109c
BASE=https://huggingface.co/ggml-org/Qwen3.5-4B-GGUF/resolve/$REV
curl -L -o Qwen3.5-4B-Q4_K_M.gguf      $BASE/Qwen3.5-4B-Q4_K_M.gguf
curl -L -o mmproj-Qwen3.5-4B-Q8_0.gguf $BASE/mmproj-Qwen3.5-4B-Q8_0.gguf
sha256sum -c <<'EOF'
217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14  Qwen3.5-4B-Q4_K_M.gguf
5a5ba634d46f9888599963bfc52194eadf099e1efdbee46d71957d911cf62654  mmproj-Qwen3.5-4B-Q8_0.gguf
EOF

llama-server -m Qwen3.5-4B-Q4_K_M.gguf --mmproj mmproj-Qwen3.5-4B-Q8_0.gguf \
  --host 127.0.0.1 --port 8095 -c 8192 -t 12 -ngl 0 --no-mmproj-offload
```

Qwen3.5 can "think" before answering. For structured snapshot reads, turn that off:

```sh
export AUMRIE_VLM_EXTRA_BODY='{"chat_template_kwargs": {"enable_thinking": false}}'
aumrie snapshot data/samples/fridge-open-door.jpg --out /tmp/snap
```

## Ollama

```sh
export AUMRIE_VLM_BASE_URL=http://127.0.0.1:11434/v1
export AUMRIE_VLM_MODEL=<an Ollama vision model tag>
```

Ollama's OpenAI-compatible endpoint accepts `response_format` with a JSON schema.
Pin the model by digest (`ollama show --modelfile`) when you record a receipt.

## vLLM

```sh
vllm serve <hf-repo> --revision <commit>   # GPU recommended
export AUMRIE_VLM_BASE_URL=http://127.0.0.1:8000/v1 AUMRIE_VLM_MODEL=<hf-repo>
```

## Hosted endpoints

Any hosted OpenAI-compatible endpoint works through the same three variables. No
provider or model name is written into the code, and keys are only ever read
from the environment.
