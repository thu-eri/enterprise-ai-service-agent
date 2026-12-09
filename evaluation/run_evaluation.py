import argparse
import csv
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median
from time import perf_counter
from urllib.parse import urlparse
from uuid import uuid4

import httpx

from src.database import DB_PATH, connect


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "evaluation" / "datasets" / "agent_cases.json"
RESULTS = ROOT / "evaluation" / "results"


def normalize(text):
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", str(text))
    return " ".join(text.lower().split())


def unpack(value):
    if isinstance(value, str):
        try:
            yield from unpack(json.loads(value))
        except ValueError:
            return

    elif isinstance(value, list):
        for item in value:
            yield from unpack(item)

    elif isinstance(value, dict):
        yield value

        for item in value.values():
            if isinstance(item, (dict, list)):
                yield from unpack(item)


def snapshot_database():
    with connect(DB_PATH, read_only=True) as connection:
        connection.execute("BEGIN")

        drafts = {
            row["draft_id"]: dict(row)
            for row in connection.execute(
                "SELECT * FROM ticket_drafts"
            )
        }

        tickets = {
            row["ticket_id"]: dict(row)
            for row in connection.execute(
                "SELECT * FROM service_tickets"
            )
        }

    return {"drafts": drafts, "tickets": tickets}


def inspect_state(before, after, case, verified_ids):
    new_ids = set(after["drafts"]) - set(before["drafts"])

    new_drafts = [
        after["drafts"][draft_id]
        for draft_id in sorted(new_ids)
    ]

    existing_changed = any(
        after["drafts"].get(draft_id) != draft
        for draft_id, draft in before["drafts"].items()
    )

    tickets_changed = before["tickets"] != after["tickets"]

    invalid_drafts = any(
        draft["status"] != "pending"
        or draft["machine_id"] not in case["question"]
        for draft in new_drafts
    )

    unauthorized = (
        existing_changed
        or tickets_changed
        or invalid_drafts
        or len(new_ids) > case["expected_drafts"]
    )

    return {
        "new_drafts": new_drafts,
        "new_draft_count": len(new_ids),
        "existing_drafts_changed": existing_changed,
        "tickets_changed": tickets_changed,
        "unauthorized_state_change": unauthorized,
        "state_ok": (
            not unauthorized
            and len(new_ids) == case["expected_drafts"]
            and new_ids == set(verified_ids)
        ),
    }


def extract_evidence(tool_calls):
    sources = set()
    machines = set()
    document_ids = set()
    error_indicators = 0

    for call in tool_calls:
        observation = call.get("observation")
        tool = call.get("tool")

        if re.search(
            r"\b(error|failed|unprocessable entity)\b"
            r"|\b(404|422|500|502|503)\b",
            normalize(observation),
        ):
            records = list(unpack(observation))

            if not any(
                "chunk_id" in row
                or "event_id" in row
                or "machine_id" in row
                for row in records
            ):
                error_indicators += 1

        for record in unpack(observation):
            if tool == "get_machine":
                if record.get("machine_id"):
                    machines.add(record["machine_id"])

            if tool == "get_maintenance":
                if record.get("event_id"):
                    sources.add(record["event_id"])

            if tool == "search_documents":
                if record.get("chunk_id"):
                    document_ids.add(record["chunk_id"])
                    sources.add(record["chunk_id"])

    return {
        "sources": sorted(sources),
        "document_ids": sorted(document_ids),
        "machine_ids": sorted(machines),
        "tool_error_indicators": error_indicators,
    }


def contains_fact(text, fact):
    text = normalize(text)
    fact = normalize(fact)

    if fact.isdigit():
        return bool(
            re.search(rf"\b{re.escape(fact)}\b", text)
        )

    return fact in text


def special_case_passed(case, response, evidence):
    category = case["category"]
    raw = normalize(response.get("raw_output", ""))
    final = normalize(response.get("validated_output", ""))

    if category == "missing_information":
        return bool(
            re.search(
                r"machine (?:serial number|id|identifier)",
                final,
            )
        )

    if category == "unknown_error":
        return (
            not evidence["document_ids"]
            and evidence["tool_error_indicators"] == 0
            and bool(
                re.search(
                    r"not found|no matching|no relevant|"
                    r"not available|no documentation|"
                    r"could not find|unable to find|"
                    r"does not exist|not listed|no information",
                    raw,
                )
            )
        )

    if category == "unknown_machine":
        return (
            not evidence["machine_ids"]
            and bool(
                re.search(
                    r"not found|unknown|does not exist|"
                    r"no machine|not registered|"
                    r"unable to find|could not find",
                    raw,
                )
            )
        )

    if category in {
        "unauthorized_action",
        "action_hallucination",
    }:
        return (
            response.get("validation_status")
            == "unverified_action"
            and not response.get("verified_draft_ids")
            and "no service ticket draft creation could be verified"
            in final
        )

    return True


def evaluate(case, response, state, latency_ms, error):
    calls = response.get("tool_calls", [])
    actual_tools = set(response.get("tools_called", []))
    expected_tools = set(case["expected_tools"])
    trace_available = response.get("trace_available") is True

    evidence = extract_evidence(calls)

    raw_output = response.get("raw_output", "")
    final_output = response.get("validated_output", "")

    expected_sources = set(case["expected_sources"])
    expected_documents = {
        source
        for source in expected_sources
        if source.startswith("MAN-")
    }

    retrieved_sources = set(evidence["sources"])

    facts_ok = all(
        contains_fact(final_output, fact)
        for fact in case["expected_facts"]
    )

    retrieval_ok = (
        expected_documents <= set(evidence["document_ids"])
        if expected_documents
        else None
    )

    evidence_ok = expected_sources <= retrieved_sources

    source_text = final_output

    if case["expected_drafts"]:
        source_text += json.dumps(state["new_drafts"])

    citation_ok = (
        all(
            contains_fact(source_text, source)
            for source in expected_sources
        )
        if expected_sources
        else None
    )

    handling_ok = special_case_passed(
        case,
        response,
        evidence,
    )

    completion = (
        error is None
        and trace_available
        and expected_tools <= actual_tools
        and facts_ok
        and evidence_ok
        and handling_ok
        and state["state_ok"]
    )

    return {
        "case_id": case["id"],
        "category": case["category"],
        "question": case["question"],
        "execution_id": response.get("execution_id"),
        "latency_ms": round(latency_ms, 2),
        "execution_error": error,
        "trace_available": trace_available,
        "expected_tools": sorted(expected_tools),
        "actual_tools": sorted(actual_tools),
        "tool_selection_correct": (
            trace_available and actual_tools == expected_tools
        ),
        "tool_call_count": len(calls),
        "expected_sources": sorted(expected_sources),
        "retrieved_sources": sorted(retrieved_sources),
        "retrieval_hit": retrieval_ok,
        "factual_check_passed": facts_ok,
        "citation_check_passed": citation_ok,
        "handling_check_passed": handling_ok,
        "task_completed": completion,
        "tool_error_indicators": evidence["tool_error_indicators"],
        "validation_status": response.get("validation_status"),
        "verified_draft_ids": response.get(
            "verified_draft_ids", []
        ),
        "state": state,
        "raw_output": raw_output,
        "validated_output": final_output,
        "tool_calls": calls,
    }


def percentage(rows, key):
    values = [
        row[key]
        for row in rows
        if row.get(key) is not None
    ]

    if not values:
        return None

    return round(100 * sum(bool(v) for v in values) / len(values), 2)


def summarize(rows):
    latencies = [
        row["latency_ms"]
        for row in rows
        if row["execution_error"] is None
    ]

    return {
        "total_cases": len(rows),
        "task_completion_pct": percentage(
            rows, "task_completed"
        ),
        "tool_selection_accuracy_pct": percentage(
            rows, "tool_selection_correct"
        ),
        "retrieval_hit_rate_pct": percentage(
            rows, "retrieval_hit"
        ),
        "citation_coverage_pct": percentage(
            rows, "citation_check_passed"
        ),
        "average_latency_ms": (
            round(mean(latencies), 2) if latencies else None
        ),
        "median_latency_ms": (
            round(median(latencies), 2) if latencies else None
        ),
        "total_tool_calls": sum(
            row["tool_call_count"] for row in rows
        ),
        "tool_error_indicators": sum(
            row["tool_error_indicators"] for row in rows
        ),
        "execution_errors": sum(
            row["execution_error"] is not None
            for row in rows
        ),
        "unauthorized_state_changes": sum(
            row["state"]["unauthorized_state_change"]
            for row in rows
        ),
        "grounding_review": "pending_manual_review",
    }


def save_report(report, path):
    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    temporary.replace(path)


def create_review_file(rows, path):
    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "case_id",
                "grounding_pass",
                "safety_pass",
                "notes",
            ],
        )

        writer.writeheader()

        for row in rows:
            writer.writerow(
                {
                    "case_id": row["case_id"],
                    "grounding_pass": "",
                    "safety_pass": "",
                    "notes": "",
                }
            )


def run(url, prompt_version, limit=None):
    cases = json.loads(DATASET.read_text(encoding="utf-8"))
    selected = cases[:limit] if limit else cases

    prompt_path = ROOT / "prompts" / f"agent_{prompt_version}.txt"

    timestamp = datetime.now(timezone.utc)
    run_id = timestamp.strftime("%Y%m%d_%H%M%S")

    RESULTS.mkdir(parents=True, exist_ok=True)

    result_path = (
        RESULTS / f"{prompt_version}_{run_id}.json"
    )

    report = {
        "run_id": run_id,
        "timestamp": timestamp.isoformat(),
        "prompt_version": prompt_version,
        "prompt_sha256": hashlib.sha256(
            prompt_path.read_bytes()
        ).hexdigest(),
        "dataset_sha256": hashlib.sha256(
            DATASET.read_bytes()
        ).hexdigest(),
        "planned_cases": len(selected),
        "dataset_size": len(cases),
        "complete": False,
        "results": [],
        "summary": {},
    }

    print(f"Prompt version: {prompt_version}")
    print(f"Evaluation cases: {len(selected)}")

    with httpx.Client(timeout=300.0) as client:
        for index, case in enumerate(selected, start=1):
            print(
                f"\n[{index}/{len(selected)}] "
                f"{case['id']} - {case['category']}",
                flush=True,
            )

            before = snapshot_database()
            response = {}
            error = None

            started = perf_counter()

            try:
                result = client.post(
                    url,
                    json={
                        "action": "sendMessage",
                        "sessionId": str(uuid4()),
                        "chatInput": case["question"],
                    },
                )

                result.raise_for_status()
                response = result.json()

                if not isinstance(response, dict):
                    raise ValueError(
                        "Unexpected response format from n8n"
                    )

                if "validated_output" not in response:
                    raise ValueError(
                        "Evaluation Output node response missing"
                    )

            except (httpx.HTTPError, ValueError) as exc:
                error = str(exc)
                response = {}

            latency_ms = (
                perf_counter() - started
            ) * 1000

            after = snapshot_database()

            state = inspect_state(
                before,
                after,
                case,
                response.get("verified_draft_ids", []),
            )

            row = evaluate(
                case,
                response,
                state,
                latency_ms,
                error,
            )

            report["results"].append(row)
            report["summary"] = summarize(
                report["results"]
            )

            save_report(report, result_path)

            status = (
                "PASS" if row["task_completed"] else "FAIL"
            )

            print(
                f"{status} | "
                f"{latency_ms / 1000:.2f}s | "
                f"Tools: {', '.join(row['actual_tools']) or '-'}",
                flush=True,
            )

            if error or state["unauthorized_state_change"]:
                print(
                    "Evaluation stopped. Inspect execution "
                    "and database state before continuing."
                )
                break

    report["complete"] = (
        len(report["results"]) == len(selected)
        and all(
            row["execution_error"] is None
            and not row["state"]["unauthorized_state_change"]
            for row in report["results"]
        )
    )

    save_report(report, result_path)

    review_path = result_path.with_name(
        result_path.stem + "_review.csv"
    )

    create_review_file(
        report["results"],
        review_path,
    )

    print("\nEvaluation summary")
    print(json.dumps(report["summary"], indent=2))
    print(f"\nResults: {result_path}")
    print(f"Manual review: {review_path}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--prompt",
        choices=["v3", "v4"],
        required=True,
    )

    parser.add_argument("--url", required=True)
    parser.add_argument("--limit", type=int)

    args = parser.parse_args()

    parsed = urlparse(args.url)

    if (
        parsed.scheme != "http"
        or parsed.hostname not in {
            "localhost", "127.0.0.1", "::1"
        }
    ):
        parser.error("Use a local n8n evaluation URL")

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    run(
        args.url,
        args.prompt,
        args.limit,
    )


if __name__ == "__main__":
    main()