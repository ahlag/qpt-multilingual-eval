# QueryPlanningTool multilingual relevance check

How often OpenSearch's `QueryPlanningTool` (QPT, ml-commons agentic search) falls back to `match_all`, and how its queries compare with a plain `match` on the user's question. The test covers Japanese, Simplified Chinese, Traditional Chinese and English with two open-weight models.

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
- **Models:** Qwen3-8B and Gemma-3-12B, 4-bit MLX, temperature 0, served by `mlx_lm.server` behind a remote connector. Any OpenAI-compatible server works; set `LLM_URL`.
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

| | Qwen3-8B | Gemma-3-12B |
|---|---:|---:|
| `match_all` or error, English | 14% (11 + 3 errors) | 51% |
| `match_all` or error, Japanese + Chinese | 5% | 23% |
| QPT − plain match, English | −0.056 [−0.117, −0.001] | −0.130 [−0.193, −0.072] |
| QPT − plain match, Japanese + Chinese | −0.047 [−0.077, −0.018] | −0.136 [−0.171, −0.103] |

Lexical fallback applied after generation (`policy_offline.py`):

| | QPT as shipped | + lexical fallback | vs plain match |
|---|---:|---:|---:|
| Qwen3-8B, English | 0.222 | 0.269 | −0.010 [−0.056, +0.037] |
| Qwen3-8B, Japanese + Chinese | 0.344 | 0.368 | −0.023 [−0.046, +0.000] |
| Gemma-3-12B, English | 0.148 | 0.286 | +0.007 [−0.025, +0.033] |
| Gemma-3-12B, Japanese + Chinese | 0.255 | 0.350 | −0.041 [−0.064, −0.019] |

With `fallback_query` in the prompt (variant d), Gemma-3-12B returned the fallback verbatim for 592/600 Japanese/Chinese and 81/100 English questions. It still produced `match_all` for 19/100 English questions.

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

python policy_offline.py results/qwen3-8b.jsonl results/gemma-3-12b.jsonl
```

`run` appends to `results/<RUN>.jsonl` and skips rows that already exist. Move the shipped results aside to start fresh. `report` and `policy_offline.py` reproduce the tables above from the shipped results without a cluster.

`default_system_prompt.txt` is QPT's default prompt from ml-commons 3.10.1 (`QueryPlanningPromptTemplate`). It is needed only to build variant c.

## Limitations

- Only two open-weight models were tested, with no hosted models. LLM outputs at temperature 0 can still vary across server versions.
- Indexes have a single text field. Richer mappings may behave differently.
- zh-Hant is machine-converted.
- MIRACL questions carry no structured constraints (filters, ranges), so this cannot measure what the planner gains on structured queries.

## License

Code: Apache-2.0. Results include question text from MIRACL (Apache-2.0).
