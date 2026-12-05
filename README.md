# QueryPlanningTool multilingual relevance check

How often OpenSearch's `QueryPlanningTool` (QPT, ml-commons agentic search) falls back to `match_all`, and how its queries compare with a plain `match` on the user's question. The test covers Japanese, Simplified Chinese, Traditional Chinese and English with four open-weight models.

Data for the RFC "Fallback policy for QueryPlanningTool: lexical search instead of a silent match_all" (opensearch-project/ml-commons).

## Setup

- **OpenSearch** 3.10.1, single node, with `analysis-kuromoji`, `analysis-smartcn` and `analysis-icu` (see `Dockerfile`). QPT runs in a flow agent with its shipped default system prompt.
- **Data:** MIRACL dev from [`mteb/MIRACLReranking`](https://huggingface.co/datasets/mteb/MIRACLReranking) (Apache-2.0).
  - 100 random questions per language (seed 0), each with at least one relevant passage.
  - Each question's 100 judged candidates are indexed, giving 10,000 documents per index.
  - zh-Hant is MIRACL zh converted with OpenCC `s2twp`. MIRACL has no native Traditional Chinese set.
- **Indexes:** one `text` field each.
  - ja: `standard`, `kuromoji`
  - zh and zh-Hant: `standard`, `smartcn`
  - en: `standard`
- **Models:** all at temperature 0 behind a remote connector. Any OpenAI-compatible server works; set `LLM_URL`.
  - Qwen3-8B, Qwen3-14B (thinking off) and Gemma-3-12B: 4-bit MLX, served by `mlx_lm.server`, `max_tokens` 1024.
  - gpt-oss-20b: GGUF MXFP4, served by llama.cpp `llama-server`, default reasoning effort, `max_tokens` 4096. Its reasoning tokens count toward the limit (see below).
- **Metric:** nDCG@10 against the MIRACL labels, paired with `{"match": {"text": question}}` on the same index.
  - 95% CIs come from bootstrapping over unique source questions. zh and zh-Hant share questions, so they are resampled together.
  - Errors (invalid JSON, a failed search) score 0.

## Variants

| variant | change to QPT |
|---|---|
| `a_default` | none (shipped prompt) |
| `c_keep_wording` | shipped prompt + one rule: keep the user's wording in `match`/`multi_match`/`neural` text |
| `d_lexical_fallback` | shipped prompt + `fallback_query` = `match` on `${parameters.question}` (Gemma only) |

`policy_offline.py` adds one more: QPT's output, with every `match_all` or error replaced by the plain `match` query, applied after generation.

## Results

`results/*.jsonl` holds one row per question × index × variant, with the generated DSL.

Shipped prompt (`a_default`):

| | Qwen3-8B | Gemma-3-12B | Qwen3-14B | gpt-oss-20b |
|---|---:|---:|---:|---:|
| `match_all` or error, English | 14% (11 + 3 errors) | 51% | 96% | 6% (5 + 1 error) |
| `match_all` or error, Japanese + Chinese | 5% | 23% | 74% | 8% (37 + 8 errors of 600) |
| QPT − plain match, English | −0.056 [−0.117, −0.001] | −0.130 [−0.193, −0.072] | −0.272 [−0.335, −0.213] | −0.148 [−0.214, −0.083] |
| QPT − plain match, Japanese + Chinese | −0.047 [−0.077, −0.018] | −0.136 [−0.171, −0.103] | −0.302 [−0.347, −0.260] | −0.193 [−0.225, −0.160] |

Lexical fallback applied after generation (`policy_offline.py`):

| | QPT as shipped | + lexical fallback | vs plain match |
|---|---:|---:|---:|
| Qwen3-8B, English | 0.222 | 0.269 | −0.010 [−0.056, +0.037] |
| Qwen3-8B, Japanese + Chinese | 0.344 | 0.368 | −0.023 [−0.046, +0.000] |
| Gemma-3-12B, English | 0.148 | 0.286 | +0.007 [−0.025, +0.033] |
| Gemma-3-12B, Japanese + Chinese | 0.255 | 0.350 | −0.041 [−0.064, −0.019] |
| Qwen3-14B, English | 0.007 | 0.280 | +0.002 [−0.005, +0.009] |
| Qwen3-14B, Japanese + Chinese | 0.088 | 0.392 | +0.001 [−0.003, +0.006] |
| gpt-oss-20b, English | 0.131 | 0.140 | −0.139 [−0.205, −0.074] |
| gpt-oss-20b, Japanese + Chinese | 0.198 | 0.227 | −0.164 [−0.197, −0.131] |

With `fallback_query` in the prompt (variant d), Gemma-3-12B returned the fallback verbatim for 592/600 Japanese/Chinese and 81/100 English questions. It still produced `match_all` for 19/100 English questions.

### Qwen3-14B: why it falls back

Replaying two prompts with thinking on shows the reasoning: the index has one generic `text` field, the sample document in the prompt is unrelated to the question, so "no relevant fields exist" and the default query is returned. The decision is unstable: for the same Japanese questions and documents it returned `match_all` 82 times on the `standard` index and 36 times on `kuromoji`.

### gpt-oss-20b: strict queries, not fallbacks

gpt-oss-20b rarely returns `match_all`, so the lexical fallback barely helps it. Its loss comes from `match_phrase`, which the shipped prompt prescribes for multi-token text. Shipped prompt, all languages (700 queries):

| generated query | count | QPT nDCG@10 | plain match |
|---|---:|---:|---:|
| `match_phrase` | 353 | 0.087 | 0.372 |
| `match` (default operator) | 227 | 0.376 | 0.384 |
| `match` with `operator: and` | 69 | 0.232 | 0.371 |
| `match_all` | 42 | 0.000 | 0.366 |
| error (malformed `bool`) | 9 | 0.000 | 0.292 |

Variant c does not change this (330/700 `match_phrase`; −0.147 English, −0.167 Japanese + Chinese vs plain match).

Token limit: with `max_tokens` 1024, 4 of the first 60 gpt-oss-20b calls ran out of tokens while reasoning. The answer was empty and QPT returned its default `match_all`. The published run uses 4096; 4 of 1,400 calls still hit that limit (server log) and are counted as `match_all`.

## Reproduce

These steps were tested on macOS with Apple Silicon and Docker Desktop. On Linux, set `LLM_URL` to an address the container can reach.

```bash
pip install -r requirements.txt   # plus mlx-lm==0.32.2 to serve the models locally
hf download mteb/MIRACLReranking --repo-type dataset --include "ja-*" "zh-*" "en-*" --local-dir data/miracl-rerank

docker build -t os-qpt .
docker run -d --name os-qpt -p 9200:9200 -e discovery.type=single-node \
  -e DISABLE_SECURITY_PLUGIN=true -e DISABLE_INSTALL_DEMO_CONFIG=true \
  -e OPENSEARCH_JAVA_OPTS="-Xms2g -Xmx2g" os-qpt

# Qwen3-8B (thinking off)
mlx_lm.server --model mlx-community/Qwen3-8B-4bit --host 127.0.0.1 --port 8080 --temp 0 --max-tokens 1024 \
  --chat-template-args '{"enable_thinking":false}' &
MODEL=mlx-community/Qwen3-8B-4bit RUN=qwen3-8b python qpt_eval.py setup
MODEL=mlx-community/Qwen3-8B-4bit RUN=qwen3-8b python qpt_eval.py run
RUN=qwen3-8b python qpt_eval.py report

# Gemma-3-12B, all three variants
mlx_lm.server --model mlx-community/gemma-3-12b-it-4bit --host 127.0.0.1 --port 8080 --temp 0 --max-tokens 1024 &
export MODEL=mlx-community/gemma-3-12b-it-4bit RUN=gemma-3-12b VARIANTS=a_default,c_keep_wording,d_lexical_fallback
python qpt_eval.py setup && python qpt_eval.py run && python qpt_eval.py report

# Qwen3-14B (thinking off; a small prompt cache keeps memory in check on a 24 GB machine)
mlx_lm.server --model mlx-community/Qwen3-14B-4bit --host 127.0.0.1 --port 8080 --temp 0 --max-tokens 1024 \
  --chat-template-args '{"enable_thinking":false}' --prompt-cache-size 2 &
export MODEL=mlx-community/Qwen3-14B-4bit RUN=qwen3-14b VARIANTS=a_default,c_keep_wording
python qpt_eval.py setup && python qpt_eval.py run && python qpt_eval.py report

# gpt-oss-20b on llama.cpp (reasoning is returned separately from the answer)
hf download ggml-org/gpt-oss-20b-GGUF gpt-oss-20b-MXFP4.gguf --local-dir models
llama-server -m models/gpt-oss-20b-MXFP4.gguf --host 127.0.0.1 --port 8080 -c 16384 -np 1 --temp 0 -ngl 99 &
export MODEL=gpt-oss-20b RUN=gpt-oss-20b MAX_TOKENS=4096
python qpt_eval.py setup && python qpt_eval.py run && python qpt_eval.py report

python policy_offline.py results/*.jsonl
```

`run` appends to `results/<RUN>.jsonl` and skips rows that already exist. Move the shipped results aside to start fresh. `report` and `policy_offline.py` reproduce the tables above from the shipped results without a cluster.

`default_system_prompt.txt` is QPT's default prompt from ml-commons 3.10.1 (`QueryPlanningPromptTemplate`). It is needed only to build variant c.

## Limitations

- Four open-weight models were tested as local 4-bit builds, with no hosted models. LLM outputs at temperature 0 can still vary across server versions.
- gpt-oss-20b ran on a different runtime (llama.cpp) and token limit than the other three.
- Indexes have a single text field. Richer mappings may behave differently.
- zh-Hant is machine-converted.
- MIRACL questions carry no structured constraints (filters, ranges), so this cannot measure what the planner gains on structured queries.

## License

Code: Apache-2.0. Results include question text from MIRACL (Apache-2.0).
