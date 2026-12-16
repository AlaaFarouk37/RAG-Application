"""Offline, sequential RAG and Ragas generation scoring."""

import argparse
import asyncio
import csv
import hashlib
import json
import os
import random
import re
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import rag
import config
from langchain_core.callbacks import BaseCallbackHandler
from eval.llm import (
    build_models,
    CallCapReached,
    ProviderStopped,
    CacheMiss,
    FailFastRateLimiter,
)
from eval.textutil import normalize
from ragas.dataset_schema import SingleTurnSample
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import Faithfulness, ResponseRelevancy, SemanticSimilarity

try:
    from ragas.metrics import FactualCorrectness
except ImportError:
    FactualCorrectness = None

DATA = ROOT / "eval" / "data"
RESULTS = ROOT / "eval" / "results"
GOLDEN = ROOT / "eval" / "golden_set.jsonl"
COPY = ROOT / "eval" / "golden_set_v1.jsonl"

parser = argparse.ArgumentParser()
parser.add_argument("--label", required=True)
parser.add_argument("--with-correctness", action="store_true")
parser.add_argument("--faithfulness-only", action="store_true")
args = parser.parse_args()

if not COPY.exists():
    shutil.copyfile(GOLDEN, COPY)
golden_bytes = GOLDEN.read_bytes()
line_count = sum(1 for line in GOLDEN.read_text(encoding="utf-8").splitlines() if line.strip())
golden_hash = hashlib.sha256(golden_bytes).hexdigest()

items = [
    json.loads(line)
    for line in GOLDEN.read_text(encoding="utf-8").splitlines()
    if line.strip()
]

llm, embeddings, stats = build_models()
print(f"App model: {config.LLM_MODEL}; key variable: LLM_API_KEY")
print(
    f"Judge model: {os.environ.get('EVAL_LLM_MODEL', '')}; "
    "key variable: EVAL_LLM_API_KEY"
)
judge = LangchainLLMWrapper(llm)
jag_embed = LangchainEmbeddingsWrapper(embeddings)
app_rate_limiter = FailFastRateLimiter(stats, requests_per_second=5 / 60)

faithfulness_supported = True
relevancy_strictness = "not supported"
try:
    faithfulness = Faithfulness(llm=judge)
    relevancy = ResponseRelevancy(llm=judge, embeddings=jag_embed, strictness=1)
    relevancy_strictness = "1"
except TypeError:
    faithfulness = Faithfulness(llm=judge)
    relevancy = ResponseRelevancy(llm=judge, embeddings=jag_embed)
    relevancy_strictness = "not supported"
semantic = SemanticSimilarity(embeddings=jag_embed)

RESULTS.mkdir(parents=True, exist_ok=True)
scores_path = RESULTS / f"gen_scores_{args.label}.jsonl"
rag_cache_path = DATA / f"rag_answers_{args.label}.jsonl"
summary_path = RESULTS / f"gen_summary_{args.label}.csv"


def read_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def append_result(row):
    with scores_path.open("a", encoding="utf-8") as output:
        output.write(json.dumps(row, ensure_ascii=False) + "\n")


def save_cache_row(path, row):
    with path.open("a", encoding="utf-8") as output:
        output.write(json.dumps(row, ensure_ascii=False) + "\n")


existing_scores = read_jsonl(scores_path)
scored = {(row["id"], row["stage"], row["metric"]) for row in existing_scores if "metric" in row}
answered = {row["id"]: row for row in read_jsonl(rag_cache_path)}
answered.update({
    row["id"]: row for row in existing_scores if row.get("stage") == "rag_answer"
})
baseline_answers = {
    row["id"]: row for row in existing_scores if row.get("stage") == "no_retrieval_answer"
}
nan_reasons = defaultdict(int)


async def score_async(metric, sample):
    return await asyncio.wait_for(metric.single_turn_ascore(sample), timeout=120)


def run_score(metric_name, metric, sample, item, stage):
    key = (item["id"], stage, metric_name)
    if key in scored:
        return None
    try:
        score = asyncio.run(score_async(metric, sample))
        if score is None:
            score = float("nan")
        row = {
            "id": item["id"], "stage": stage, "metric": metric_name,
            "score": float(score), "question": item["question"],
        }
    except asyncio.TimeoutError:
        row = {"id": item["id"], "stage": stage, "metric": metric_name,
               "score": float("nan"), "reason": "120-second timeout"}
    except (CallCapReached, CacheMiss, ProviderStopped) as exc:
        raise
    except Exception as exc:
        row = {"id": item["id"], "stage": stage, "metric": metric_name,
               "score": float("nan"), "reason": str(exc)}
    append_result(row)
    scored.add(key)
    if row["score"] != row["score"]:
        nan_reasons[row.get("reason", "unknown")] += 1
    return row


answerable = [item for item in items if item.get("evidence")]
unanswerable = [item for item in items if not item.get("evidence")]


def error_status(error):
    return getattr(error, "status_code", None) or getattr(error, "code", None)


def raw_error_body(error):
    details = getattr(error, "details", None)
    if details is not None:
        body = json.dumps(details, ensure_ascii=False) if isinstance(details, (dict, list)) else str(details)
    else:
        response = getattr(error, "response", None)
        body = getattr(response, "text", None) or str(error)
    secrets = [
        config.LLM_API_KEY,
        os.environ.get("EVAL_LLM_API_KEY", ""),
    ]
    for secret in secrets:
        if secret:
            body = body.replace(secret, "[REDACTED]")
    return body


def quota_kind(body):
    folded = body.casefold().replace("_", " ")
    if "per day" in folded or "per-day" in folded or "requests per day" in folded:
        return "per-day"
    if "token" in folded and ("per minute" in folded or "per-minute" in folded):
        return "tokens-per-minute"
    return "per-minute"


def retry_delay(error, body):
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", {}) or {}
    retry_after = headers.get("Retry-After") or headers.get("retry-after")
    if retry_after:
        try:
            return float(retry_after)
        except ValueError:
            pass
    details = getattr(error, "details", None)
    if isinstance(details, dict):
        entries = details.get("error", {}).get("details", [])
        for entry in entries:
            if entry.get("@type", "").endswith("RetryInfo"):
                match = re.fullmatch(r"([0-9.]+)s", entry.get("retryDelay", ""))
                if match:
                    return float(match.group(1))
    match = re.search(r"retry in\s+([0-9.]+)\s*s", body, re.IGNORECASE)
    return float(match.group(1)) if match else 12.0


def app_answer(question):
    retries = 0
    while True:
        app_rate_limiter.acquire()
        stats.reserve_request()
        try:
            return rag.answer(question)
        except Exception as error:
            if error_status(error) != 429:
                raise
            body = raw_error_body(error)
            kind = quota_kind(body)
            print(f"429 quota={kind}; raw error body: {body}")
            if kind == "per-day":
                print("daily cap, run again later")
                raise SystemExit(0)
            if retries >= 5:
                raise RuntimeError("429 retry limit reached; resume later") from None
            retries += 1
            time.sleep(retry_delay(error, body))


def redact_error(error):
    message = str(error)
    for secret in (config.LLM_API_KEY, os.environ.get("EVAL_LLM_API_KEY", "")):
        if secret:
            message = message.replace(secret, "[REDACTED]")
    return message


class RawJudgeReply(BaseCallbackHandler):
    def __init__(self):
        self.replies = []

    def on_llm_end(self, response, **kwargs):
        for generation_list in response.generations:
            for generation in generation_list:
                self.replies.append(getattr(generation, "text", str(generation)))


def update_faithfulness_summary():
    if not summary_path.exists():
        return
    with summary_path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        fieldnames = reader.fieldnames
        summary_rows = list(reader)
    score_rows = read_jsonl(scores_path)
    latest = {}
    for result in score_rows:
        if result.get("stage") == "rag" and result.get("metric") == "faithfulness":
            latest[result["id"]] = result
    item_by_id = {item["id"]: item for item in items}
    for row in summary_rows:
        if row.get("kind") not in {"type", "split"}:
            continue
        matching = [
            result for item_id, result in latest.items()
            if item_id in item_by_id
            and item_by_id[item_id].get(row["kind"]) == row["group"]
            and isinstance(result.get("score"), (int, float))
            and result["score"] == result["score"]
        ]
        values = [result["score"] for result in matching]
        row["faithfulness"] = sum(values) / len(values) if values else ""
    with summary_path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)


if args.faithfulness_only:
    # Retry only failed or missing full-run Faithfulness records.
    all_existing = read_jsonl(scores_path)
    latest_faith = {}
    for result in all_existing:
        if result.get("stage") == "rag" and result.get("metric") == "faithfulness":
            latest_faith[result["id"]] = result
    eligible = [
        item for item in answerable
        if item["id"] in answered
        and not answered[item["id"]]["answer"].strip().startswith("I don't know")
    ]
    pending = [
        item for item in eligible
        if item["id"] not in latest_faith
        or not isinstance(latest_faith[item["id"]].get("score"), (int, float))
        or latest_faith[item["id"]]["score"] != latest_faith[item["id"]]["score"]
    ]
    calls_at_start = stats.calls
    failures = defaultdict(int)
    for index, item in enumerate(pending):
        reply_capture = RawJudgeReply() if index < 2 else None
        sample = SingleTurnSample(
            user_input=item["question"],
            response=answered[item["id"]]["answer"],
            retrieved_contexts=answered[item["id"]]["contexts"],
        )
        try:
            score = asyncio.run(asyncio.wait_for(
                faithfulness.single_turn_ascore(
                    sample, callbacks=[reply_capture] if reply_capture else None
                ),
                timeout=300,
            ))
            result = {
                "id": item["id"], "stage": "rag", "metric": "faithfulness",
                "score": float(score), "question": item["question"],
            }
            append_result(result)
            print(f"Faithfulness reproduction {index + 1} {item['id']}: {float(score):.4f}")
        except (CallCapReached, ProviderStopped, CacheMiss) as error:
            print(f"Stopped: {type(error).__name__}: {redact_error(error)}")
            break
        except Exception as error:
            message = redact_error(error)
            reason = f"{type(error).__name__}: {message}"
            failures[reason] += 1
            result = {
                "id": item["id"], "stage": "rag", "metric": "faithfulness",
                "score": float("nan"), "reason": reason, "question": item["question"],
            }
            append_result(result)
            print(f"Faithfulness reproduction {index + 1} {item['id']}: {reason}")
            if reply_capture and reply_capture.replies:
                raw_reply = redact_error(RuntimeError(reply_capture.replies[-1]))
                print(f"Judge raw reply: {raw_reply}")
            if index < 2 and any(
                marker in type(error).__name__.casefold()
                for marker in ("parse", "schema", "output")
            ):
                print("Stopping: judge output structure needs investigation.")
                break
    update_faithfulness_summary()
    print(f"Calls used: {stats.calls - calls_at_start}")
    for reason, count in failures.items():
        print(f"Failure ({count}): {reason}")
    raise SystemExit(0)


# Stage 1: cache app-native RAG answers and contexts.
stage1_calls_start = stats.calls
for item in items:
    if item["id"] in answered:
        continue
    answer, contexts = app_answer(item["question"])
    row = {
        "id": item["id"], "stage": "rag_answer", "answer": answer,
        "contexts": [chunk["text"] for chunk in contexts],
    }
    save_cache_row(rag_cache_path, row)
    append_result(row)
    answered[item["id"]] = row
print(f"Stage 1 calls made: {stats.calls - stage1_calls_start}")

# Pilot: 3 answerable items, both LLM metrics, sequential.
pilot = answerable[:3]
pilot_cost = {}
for metric_name, metric in (("faithfulness", faithfulness), ("answer_relevancy", relevancy)):
    before_calls = stats.calls
    before_hits = stats.cache_hits
    per_item = []
    for item in pilot:
        result = answered[item["id"]]
        sample = SingleTurnSample(
            user_input=item["question"],
            response=result["answer"],
            retrieved_contexts=result["contexts"],
        )
        before = stats.calls
        try:
            row = run_score(metric_name, metric, sample, item, "rag_pilot")
        except (CallCapReached, CacheMiss, ProviderStopped):
            break
        per_item.append(stats.calls - before)
    pilot_cost[metric_name] = sum(per_item) / len(per_item) if per_item else 0
    print(
        f"Pilot {metric_name}: calls={stats.calls - before_calls}, "
        f"cache_hits={stats.cache_hits - before_hits}, "
        f"per_item={sum(per_item) / len(per_item) if per_item else 0:.2f}"
    )

pilot_projection = (
    len(answerable) * (pilot_cost["faithfulness"] + pilot_cost["answer_relevancy"])
    + len(items) + len(answerable) * pilot_cost["answer_relevancy"]
)
print(f"Projected total LLM calls: {pilot_projection:.0f}")

if pilot_projection > stats.max_calls:
    print("Pilot projection exceeds the cap; Stages 1 and 3 may fit, Stage 4 will be deferred.")

# Stage 3: RAG metrics.
rag_results = {}
for item in answerable:
    answer_row = answered[item["id"]]
    if answer_row["answer"].strip().startswith("I don't know"):
        continue
    samples = {
        "faithfulness": SingleTurnSample(
            user_input=item["question"],
            response=answer_row["answer"], retrieved_contexts=answer_row["contexts"]),
        "answer_relevancy": SingleTurnSample(
            user_input=item["question"], response=answer_row["answer"]),
        "semantic_similarity": SingleTurnSample(
            response=answer_row["answer"], reference=item["reference_answer"]),
    }
    for metric_name, metric, sample in (
        ("faithfulness", faithfulness, samples["faithfulness"]),
        ("answer_relevancy", relevancy, samples["answer_relevancy"]),
        ("semantic_similarity", semantic, samples["semantic_similarity"]),
    ):
        try:
            row = run_score(metric_name, metric, sample, item, "rag")
        except (CallCapReached, CacheMiss, ProviderStopped) as exc:
            print(f"cap reached, run again later: {exc}")
            break
    else:
        continue
    break

if args.with_correctness:
    if FactualCorrectness is not None:
        factual = FactualCorrectness(llm=judge)
        for item in answerable:
            answer_row = answered[item["id"]]
            if answer_row["answer"].strip().startswith("I don't know"):
                continue
            sample = SingleTurnSample(
                response=answer_row["answer"], reference=item["reference_answer"])
            try:
                run_score("factual_correctness", factual, sample, item, "rag")
            except (CallCapReached, CacheMiss, ProviderStopped):
                break

# Stage 4: no-retrieval baseline, but only if pilot projection fits.
if pilot_projection <= stats.max_calls:
    for item in items:
        if item["id"] not in baseline_answers:
            try:
                answer = asyncio.run(llm.ainvoke(
                    "Answer the question about information systems concisely.\n\n"
                    + item["question"]))
                text = answer.content if hasattr(answer, "content") else str(answer)
            except (CallCapReached, CacheMiss, ProviderStopped) as exc:
                print(f"cap reached, run again later: {exc}")
                break
            except Exception as exc:
                text = f"ERROR: {exc}"
            row = {"id": item["id"], "stage": "no_retrieval_answer",
                   "answer": text, "contexts": []}
            append_result(row)
            baseline_answers[item["id"]] = row

    for item in answerable:
        baseline = baseline_answers.get(item["id"])
        if not baseline:
            continue
        for metric_name, metric, sample in (
            ("answer_relevancy", relevancy, SingleTurnSample(
                user_input=item["question"], response=baseline["answer"])),
            ("semantic_similarity", semantic, SingleTurnSample(
                response=baseline["answer"], reference=item["reference_answer"])),
        ):
            try:
                run_score(metric_name, metric, sample, item, "no_retrieval")
            except (CallCapReached, CacheMiss, ProviderStopped) as exc:
                print(f"cap reached, run again later: {exc}")
                break
else:
    print("Stage 4 deferred: projection exceeds the call cap.")

# Summarize and export.
all_results = read_jsonl(scores_path)
rag_scores = defaultdict(lambda: defaultdict(list))
baseline_scores = defaultdict(lambda: defaultdict(list))
rag_answer_by_id = {row["id"]: row for row in all_results if row.get("stage") == "rag_answer"}
baseline_answer_by_id = {row["id"]: row for row in all_results if row.get("stage") == "no_retrieval_answer"}

for row in all_results:
    if row.get("stage") == "rag" and row["metric"] in {"faithfulness", "answer_relevancy", "semantic_similarity"}:
        item = next((i for i in items if i["id"] == row["id"]), None)
        if item:
            rag_scores["type"][item["type"]].append(row)
            rag_scores["split"][item["split"]].append(row)
    if row.get("stage") == "no_retrieval" and row["metric"] in {"answer_relevancy", "semantic_similarity"}:
        item = next((i for i in items if i["id"] == row["id"]), None)
        if item:
            baseline_scores["type"][item["type"]].append(row)
            baseline_scores["split"][item["split"]].append(row)

summary_path = RESULTS / f"gen_summary_{args.label}.csv"
with summary_path.open("w", encoding="utf-8", newline="") as output:
    writer = csv.writer(output)
    writer.writerow(["kind", "group", "n", "faithfulness", "answer_relevancy", "semantic_similarity",
                     "baseline_answer_relevancy", "baseline_semantic_similarity",
                     "golden_line_count", "golden_hash", "strictness"])
    for kind in ("type", "split"):
        groups = defaultdict(lambda: defaultdict(list))
        base_groups = defaultdict(lambda: defaultdict(list))
        for item in answerable:
            key = item[kind]
            by_id = {row["id"]: row for row in all_results if row.get("stage") == "rag"}
            groups[key]["items"].append(item)
            base_groups[key]["items"].append(item)
        for key, item_rows in groups.items():
            ids = {item["id"] for item in item_rows["items"]}
            scored_rows = [row for row in all_results if row.get("stage") == "rag" and row["id"] in ids]
            base_rows = [row for row in all_results if row.get("stage") == "no_retrieval" and row["id"] in ids]
            def mean_for(rows, metric):
                values = [row["score"] for row in rows if row["metric"] == metric and row["score"] == row["score"]]
                return sum(values) / len(values) if values else ""
            writer.writerow([kind, key, len(ids), mean_for(scored_rows, "faithfulness"),
                             mean_for(scored_rows, "answer_relevancy"),
                             mean_for(scored_rows, "semantic_similarity"),
                             mean_for(base_rows, "answer_relevancy"),
                             mean_for(base_rows, "semantic_similarity"),
                             line_count, golden_hash, relevancy_strictness])

print("Refusals: unanswerable")
print(sum(
    answered[i["id"]]["answer"].strip().startswith("I don" + chr(39) + "t know")
    for i in unanswerable
), "/", len(unanswerable))
wrong = [
    i["id"] for i in answerable
    if answered[i["id"]]["answer"].strip().startswith("I don" + chr(39) + "t know")
]
print(f"Wrong refusals: {len(wrong)} {','.join(wrong)}")

faith_rows = [row for row in all_results if row.get("stage") == "rag" and row["metric"] == "faithfulness" and row["score"] == row["score"]]
lowest = sorted(faith_rows, key=lambda row: row["score"])[:5]
print("Lowest faithfulness:")
for row in lowest:
    item = next(i for i in items if i["id"] == row["id"])
    print(f"{row['id']} | {row['score']:.3f} | {item['question']}")

print(f"NaN scores: {sum(row['score'] != row['score'] for row in all_results if 'score' in row)}")
for reason, count in nan_reasons.items():
    print(f"{reason}: {count}")
print(f"Total calls used: {stats.calls}")

random.seed(42)
spot_items = random.sample(answerable, min(12, len(answerable)))
spot_path = RESULTS / "judge_spotcheck.csv"
with spot_path.open("w", encoding="utf-8", newline="") as output:
    writer = csv.writer(output)
    writer.writerow(["id", "question", "answer", "evidence", "faithfulness", "relevancy", "my_grade"])
    for item in spot_items:
        answer = answered[item["id"]]["answer"]
        scores = {row["metric"]: row["score"] for row in all_results if row.get("stage") == "rag" and row["id"] == item["id"]}
        writer.writerow([item["id"], item["question"], answer, " | ".join(item["evidence"]),
                         scores.get("faithfulness", ""), scores.get("answer_relevancy", ""), ""])
