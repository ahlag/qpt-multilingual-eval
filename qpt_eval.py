"""QueryPlanningTool (QPT) relevance on MIRACL dev: ja, zh, zh-Hant, en.

MIRACL dev questions (human relevance labels) go through QPT (OpenSearch 3.10.1, flow agent, a local LLM behind a
remote connector). Each generated query is executed and scored with nDCG@10 next to a plain `match` on the original
question. Each language/analyzer gets one index with a single `text` field, built from each question's 100 judged
candidates (mteb/MIRACLReranking).

Variants (VARIANTS env, comma-separated):
  a_default           shipped system prompt
  c_keep_wording      shipped prompt + one rule: keep the user's wording in match/multi_match/neural text
  d_lexical_fallback  shipped prompt + fallback_query = match on ${parameters.question}
  a_lexical           shipped prompt + fallback_policy = lexical (ml-commons#5393)
  t_fit               SearchTemplateFillTool with a template every question fits (match on text)
  t_nofit             SearchTemplateFillTool with a template no question fits (lookup by id), so it falls back to QPT
  t_fit_lexical, t_nofit_lexical   the same two with fallback_policy = lexical

The a_lexical and t_* variants need a cluster built from the ml-commons#5393 branch and a server that honours a
forced tool call (llama.cpp `llama-server --jinja`; `mlx_lm.server` ignores tool_choice). ANALYZERS limits the
indexes, e.g. ANALYZERS=standard on a cluster without the kuromoji and smartcn plugins.

  python qpt_eval.py setup   # cluster settings, connector, model, agents, indexes
  python qpt_eval.py run     # writes results/<RUN>.jsonl (resumable)
  python qpt_eval.py report  # tables + paired bootstrap CIs vs plain match
"""
import json, math, os, random, sys, time
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq
import requests

OS = os.environ.get("OPENSEARCH_URL", "http://localhost:9200")
LLM_URL = os.environ.get("LLM_URL", "http://host.docker.internal:8080/v1/chat/completions")  # as seen from the container
MODEL = os.environ.get("MODEL", "mlx-community/Qwen3-8B-4bit")
RUN = os.environ.get("RUN", MODEL.split("/")[-1].lower())
DATA = Path(os.environ.get("MIRACL_DIR", "data/miracl-rerank"))
N_QUERIES = int(os.environ.get("N", 100))
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", 1024))  # raise for reasoning models: reasoning tokens count toward it
VARIANTS = os.environ.get("VARIANTS", "a_default,c_keep_wording").split(",")
ANALYZERS = set(filter(None, os.environ.get("ANALYZERS", "").split(",")))
HERE = Path(__file__).parent
STATE, RESULTS = HERE / f"state-{RUN}.json", HERE / "results" / f"{RUN}.jsonl"
PREFIX = f"qpt-{RUN}"

# (language, data source, analyzers). zh-hant = MIRACL zh converted with OpenCC s2twp (no native set exists).
LANGS = [("ja", "ja", ["standard", "kuromoji"]), ("zh", "zh", ["standard", "smartcn"]),
         ("zh-hant", "zh", ["standard", "smartcn"]), ("en", "en", ["standard"])]
if ANALYZERS:
    LANGS = [(lang, src, [a for a in ans if a in ANALYZERS]) for lang, src, ans in LANGS]

OLD_RULE = ("- match: single-token full-text on analyzed text fields.\n"
            "- match_phrase: multi-token phrases on analyzed text fields (search string contains spaces, hyphens, commas, etc.).\n")
KEEP_WORDING = ("- Query text: in match, multi_match and neural clauses, use the user's own wording for the text part of the "
                "question. Do not reduce it to keywords or drop words; the field's analyzer handles tokenization and "
                "common words. Move only explicit constraints (filters, ranges, sizes) into other clauses.\n")
FALLBACK = '{"size":10,"query":{"match":{"text":"${parameters.question}"}}}'
# Search templates for the t_* variants. The _name shows in the generated query, so a filled template can be told
# apart from a query the fallback wrote.
TEMPLATES = {
    "fit": ("Full-text search over the passages",
            '{"query":{"match":{"text":{"query":"{{query_text}}","_name":"tpl_fit"}}},"size":10}'),
    "nofit": ("Look up one passage by its document id",
              '{"query":{"ids":{"values":["{{doc_id}}"],"_name":"tpl_nofit"}},"size":1}'),
}
LEXICAL_NAME = "query_planning_lexical_fallback"


def req(method, path, body=None, ok=(200, 201)):
    r = requests.request(method, OS + path, json=body, timeout=300)
    if r.status_code not in ok:
        raise RuntimeError(f"{method} {path} -> {r.status_code}: {r.text[:500]}")
    return r.json()


def read(src, part):
    """Hugging Face names the file dev-00000-of-00001.parquet; a renamed dev.parquet works too."""
    return pq.read_table(sorted((DATA / f"{src}-{part}").glob("dev*.parquet"))[0]).to_pylist()


def sample(src):
    """N_QUERIES random dev queries (seed 0) with at least one relevant candidate; returns queries, qrels, passages."""
    queries = {r["_id"]: r["text"] for r in read(src, "queries")}
    qrels = defaultdict(dict)
    for r in read(src, "qrels"):
        qrels[r["query-id"]][r["corpus-id"]] = int(r["score"])
    ids = sorted(q for q in queries if any(v > 0 for v in qrels[q].values()))
    picked = random.Random(0).sample(ids, N_QUERIES)
    wanted = {c for q in picked for c in qrels[q]}
    corpus = {r["_id"]: r["text"] for r in read(src, "corpus") if r["_id"] in wanted}
    return {q: queries[q] for q in picked}, {q: qrels[q] for q in picked}, corpus


def convert(texts, lang):
    if lang != "zh-hant":
        return texts
    import opencc
    cc = opencc.OpenCC("s2twp")
    return {k: cc.convert(v) for k, v in texts.items()}


def setup():
    req("PUT", "/_cluster/settings", {"persistent": {
        "plugins.ml_commons.only_run_on_ml_node": False,
        "plugins.ml_commons.trusted_connector_endpoints_regex": [".*"],
        "plugins.ml_commons.connector.private_ip_enabled": True}})
    conn = req("POST", "/_plugins/_ml/connectors/_create", {
        "name": f"local-{RUN}", "description": "local OpenAI-compatible server", "version": 1, "protocol": "http",
        "parameters": {"model": MODEL}, "credential": {"key": "none"},
        "client_config": {"read_timeout": 300, "connection_timeout": 30, "max_connection": 4},
        "actions": [{"action_type": "predict", "method": "POST", "url": LLM_URL,
                     "headers": {"Content-Type": "application/json"},
                     "request_body": "{ \"model\": \"${parameters.model}\", \"temperature\": 0, \"max_tokens\": " + str(MAX_TOKENS) + ", "
                                     "\"messages\": [{\"role\":\"system\",\"content\":\"${parameters.system_prompt}\"},"
                                     "{\"role\":\"user\",\"content\":\"${parameters.user_prompt}\"}]${parameters.tool_configs:-} }"}]})
    model_id = req("POST", "/_plugins/_ml/models/_register?deploy=true",
                   {"name": f"local-{RUN}", "function_name": "remote", "connector_id": conn["connector_id"]})["model_id"]
    for _ in range(60):
        if req("GET", f"/_plugins/_ml/models/{model_id}")["model_state"] == "DEPLOYED":
            break
        time.sleep(2)
    default = (HERE / "default_system_prompt.txt").read_text(encoding="utf-8")
    assert OLD_RULE in default, "shipped prompt changed; update OLD_RULE"
    lexical = {"fallback_policy": "lexical"}
    extra = {"a_default": {}, "c_keep_wording": {"query_planner_system_prompt": default.replace(OLD_RULE, OLD_RULE + KEEP_WORDING)},
             "d_lexical_fallback": {"fallback_query": FALLBACK}, "a_lexical": lexical}
    indexes = [f"{PREFIX}-{lang}-{an}" for lang, _, analyzers in LANGS for an in analyzers]
    if any(v.startswith("t_") for v in VARIANTS):
        req("PUT", "/_cluster/settings", {"persistent": {"plugins.ml_commons.agentic_search_template_enabled": True}})
    agents = {}
    for v in VARIANTS:
        params = {"model_id": model_id, "response_filter": "$.choices[0].message.content"}
        if v.startswith("t_"):
            kind = v.split("_")[1]
            params.update({"_llm_interface": "openai/v1/chat/completions", **(lexical if v.endswith("_lexical") else {})})
            tool = {"type": "SearchTemplateFillTool", "parameters": params,
                    "config": {"template_ids": json.dumps([f"{i}-{kind}" for i in indexes])}}
        else:
            tool = {"type": "QueryPlanningTool", "parameters": {**params, **extra[v]}}
        agents[v] = tool

    data = {}
    for lang, src, analyzers in LANGS:
        queries, qrels, corpus = sample(src)
        queries, corpus = convert(queries, lang), convert(corpus, lang)
        data[lang] = {"queries": queries, "qrels": qrels}
        for an in analyzers:
            index = f"{PREFIX}-{lang}-{an}"
            req("DELETE", f"/{index}", ok=(200, 404))
            field = {"type": "text"} if an == "standard" else {"type": "text", "analyzer": an}
            req("PUT", f"/{index}", {"settings": {"number_of_shards": 1, "number_of_replicas": 0},
                                     "mappings": {"properties": {"text": field}}})
            lines = "".join(json.dumps({"index": {"_index": index, "_id": i}}) + "\n" + json.dumps({"text": t}, ensure_ascii=False) + "\n"
                            for i, t in corpus.items())
            r = requests.post(OS + "/_bulk?refresh=true", data=lines.encode(), headers={"Content-Type": "application/x-ndjson"}, timeout=300)
            assert not r.json()["errors"], r.text[:500]
            print(index, len(corpus), "docs")
            for kind in {v.split("_")[1] for v in VARIANTS if v.startswith("t_")}:
                description, body = TEMPLATES[kind]
                tid = f"{index}-{kind}"
                req("DELETE", f"/_plugins/_ml/agentic_search_templates/{tid}", ok=(200, 404))
                req("PUT", f"/_scripts/{tid}", {"script": {"lang": "mustache", "source": body}})
                req("POST", "/_plugins/_ml/agentic_search_templates", {"template_id": tid, "index": index, "description": description})
    agents = {v: req("POST", "/_plugins/_ml/agents/_register", {"name": f"{PREFIX}-{v}", "type": "flow", "tools": [tool]})["agent_id"]
              for v, tool in agents.items()}
    STATE.write_text(json.dumps({"model_id": model_id, "agents": agents, "data": data}, ensure_ascii=False, indent=1), encoding="utf-8")


def ndcg10(hits, rel):
    dcg = sum(rel.get(h, 0) / math.log2(i + 2) for i, h in enumerate(hits[:10]))
    ideal = sorted(rel.values(), reverse=True)[:10]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def clauses(node, out):
    """Collect leaf query types (match, match_phrase, ...) with the options that matter here."""
    if isinstance(node, dict):
        for k, v in node.items():
            if k in ("match", "match_phrase", "multi_match", "term", "terms", "wildcard", "prefix", "query_string",
                     "simple_query_string", "match_all", "neural", "fuzzy", "match_bool_prefix", "match_phrase_prefix", "ids"):
                opts = json.dumps(v, ensure_ascii=False)
                tag = k + ("+fuzzy" if "fuzziness" in opts else "") + ("+msm" if "minimum_should_match" in opts else "") \
                    + ("+and" if '"operator": "and"' in opts.lower() else "")
                out.append(tag)
            clauses(v, out)
    elif isinstance(node, list):
        for v in node:
            clauses(v, out)
    return out


def search(index, body):
    body = dict(body)
    body["size"] = 10  # score the top 10 regardless of the size the model picked
    body.pop("aggs", None), body.pop("aggregations", None)
    return [h["_id"] for h in req("POST", f"/{index}/_search", body)["hits"]["hits"]]


def run():
    st = json.loads(STATE.read_text(encoding="utf-8"))
    RESULTS.parent.mkdir(exist_ok=True)
    done = set()
    if RESULTS.exists():
        done = {(r["index"], r["variant"], r["qid"]) for r in map(json.loads, RESULTS.open(encoding="utf-8"))}
    with RESULTS.open("a", encoding="utf-8") as f:
        for lang, _, analyzers in LANGS:
            d = st["data"][lang]
            for an in analyzers:
                index = f"{PREFIX}-{lang}-{an}"
                for qid, q in d["queries"].items():
                    rel = d["qrels"][qid]
                    base = ndcg10(search(index, {"query": {"match": {"text": q}}}), rel)
                    for variant, agent in st["agents"].items():
                        if (index, variant, qid) in done or variant not in VARIANTS:
                            continue
                        t0 = time.time()
                        rec = {"lang": lang, "analyzer": an, "index": index, "variant": variant, "qid": qid,
                               "question": q, "baseline_ndcg": base}
                        try:
                            out = req("POST", f"/_plugins/_ml/agents/{agent}/_execute",
                                      {"parameters": {"question": q, "index_name": index}})
                            dsl_s = out["inference_results"][0]["output"][0]["result"]
                            rec["dsl"] = dsl_s
                            dsl = json.loads(dsl_s)
                            rec["clauses"] = clauses(dsl, [])
                            rec["fallback"] = rec["clauses"] == ["match_all"]
                            rec["empty"] = not rec["clauses"]  # e.g. {"bool":{"filter":[]}}: matches everything, like match_all
                            # who wrote the query: a filled template, the lexical fallback policy, or the planner model
                            rec["path"] = ("template" if '"tpl_' in dsl_s else "lexical_fallback" if LEXICAL_NAME in dsl_s
                                           else "planner")
                            rec["ndcg"] = ndcg10(search(index, dsl), rel)
                        except Exception as e:  # invalid JSON, failed search, tool error: all count as 0
                            rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
                            rec["ndcg"] = 0.0
                        rec["seconds"] = round(time.time() - t0, 1)
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        f.flush()
                        print(index, variant, qid, f"{rec['ndcg']:.2f}", rec.get("clauses", rec.get("error")), flush=True)


def report():
    rows = [json.loads(l) for l in RESULTS.open(encoding="utf-8")]
    groups = defaultdict(list)
    for r in rows:
        groups[(r["index"], r["variant"])].append(r)
    print("| index | variant | n | nDCG@10 | plain match | errors | match_all fallback | empty query | match_phrase share | template / lexical / planner |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for (index, variant), rs in sorted(groups.items()):
        n = len(rs)
        ph = sum(any(c.startswith("match_phrase") for c in r.get("clauses", [])) for r in rs)
        print(f"| {index} | {variant} | {n} | {sum(r['ndcg'] for r in rs)/n:.3f} | {sum(r['baseline_ndcg'] for r in rs)/n:.3f} "
              f"| {sum('error' in r for r in rs)} | {sum(bool(r.get('fallback')) for r in rs)} | {sum(bool(r.get('empty')) for r in rs)} | {ph}/{n} "
              f"| {' / '.join(str(sum(r.get('path') == p for r in rs)) for p in ('template', 'lexical_fallback', 'planner'))} |")
    print()
    # paired difference vs plain match, bootstrap over unique source questions (zh and zh-hant share questions)
    for variant in sorted({r["variant"] for r in rows}):
        for name, sel in (("JA+ZH", lambda r: r["lang"] != "en"), ("JA", lambda r: r["lang"] == "ja"),
                          ("ZH (Hans+Hant)", lambda r: r["lang"].startswith("zh")), ("EN", lambda r: r["lang"] == "en")):
            by_q = defaultdict(list)
            for r in rows:
                if r["variant"] == variant and sel(r):
                    by_q[(r["lang"][:2], r["qid"])].append(r["ndcg"] - r["baseline_ndcg"])
            keys = list(by_q)
            if not keys:
                continue
            rnd, means = random.Random(0), []
            for _ in range(5000):
                d = [x for k in (rnd.choice(keys) for _ in keys) for x in by_q[k]]
                means.append(sum(d) / len(d))
            means.sort()
            d = [x for v in by_q.values() for x in v]
            print(f"{variant} {name}: QPT - plain = {sum(d)/len(d):+.3f} [95% CI {means[125]:+.3f}, {means[4875]:+.3f}] "
                  f"over {len(keys)} questions ({len(d)} pairs), worse {sum(x < 0 for x in d)} / better {sum(x > 0 for x in d)}")
    print()
    for (index, variant), rs in sorted(groups.items()):
        c = Counter(t for r in rs for t in r.get("clauses", []))
        print(f"{index} {variant}: {dict(c.most_common())}")


if __name__ == "__main__":
    {"setup": setup, "run": run, "report": report}[sys.argv[1]]()
