"""Split the gap between QPT's query and plain `match` into fuzziness, question rewriting and other structure.

Re-runs searches, so it needs the cluster and state file from setup (same RUN env as qpt_eval.py).
"""
import json, sys
from collections import defaultdict
sys.path.insert(0, ".")
from qpt_eval import search, ndcg10, STATE, RESULTS

st = json.loads(STATE.read_text(encoding="utf-8"))

def safe(index, body, rel):
    try:
        return ndcg10(search(index, body), rel)
    except Exception:
        return 0.0

def strip_fuzzy(n):
    if isinstance(n, dict):
        return {k: strip_fuzzy(v) for k, v in n.items() if k != "fuzziness"}
    if isinstance(n, list):
        return [strip_fuzzy(v) for v in n]
    return n

def match_texts(n, out):
    if isinstance(n, dict):
        for k, v in n.items():
            if k in ("match", "multi_match") and isinstance(v, dict):
                if k == "multi_match":
                    out.append(v.get("query"))
                else:
                    for fv in v.values():
                        out.append(fv.get("query") if isinstance(fv, dict) else fv)
            match_texts(v, out)
    elif isinstance(n, list):
        for v in n:
            match_texts(v, out)
    return out

agg = defaultdict(lambda: defaultdict(list))
examples = defaultdict(list)
for r in map(json.loads, RESULTS.open(encoding="utf-8")):
    if r["variant"] != "a_default" or "dsl" not in r:
        continue
    rel = st["data"][r["lang"]]["qrels"][r["qid"]]
    dsl = json.loads(r["dsl"])
    a = agg[r["index"]]
    a["qpt"].append(r["ndcg"]); a["plain"].append(r["baseline_ndcg"])
    a["qpt_nofuzzy"].append(safe(r["index"], strip_fuzzy(dsl), rel))
    texts = [t for t in match_texts(dsl, []) if t]
    qt = texts[0] if texts else None
    a["rewritten"].append(qt is not None and qt != r["question"])
    a["plain_on_llm_text"].append(safe(r["index"], {"query": {"match": {"text": qt}}}, rel) if qt else 0.0)
    if qt and qt != r["question"] and len(examples[r["lang"]]) < 3:
        examples[r["lang"]].append((r["question"], qt))

print("| index | plain match (raw question) | plain match on LLM's text | QPT minus fuzziness | QPT as generated | question rewritten |")
print("|---|---:|---:|---:|---:|---:|")
m = lambda xs: sum(xs) / len(xs)
for idx, a in sorted(agg.items()):
    print(f"| {idx} | {m(a['plain']):.3f} | {m(a['plain_on_llm_text']):.3f} | {m(a['qpt_nofuzzy']):.3f} | {m(a['qpt']):.3f} | {sum(a['rewritten'])}/{len(a['rewritten'])} |")
for lang, ex in examples.items():
    for q, t in ex:
        print(f"{lang}: {q}  →  {t}")
