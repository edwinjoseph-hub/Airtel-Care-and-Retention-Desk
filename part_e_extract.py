"""Part E1: extract fields from 300 tickets, check every reply, retry with feedback, measure the retries.

Run after part_a_clean.py: python part_e_extract.py"""
import json

import pandas as pd

from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract

SAMPLE_ROWS = 300
SHIPPED_ATTEMPTS = 2
CATEGORY_TO_ISSUE = {"billing": "billing", "router": "technical", "roaming": "technical", "sim": "technical",
                     "cancellation": "cancellation", "other": "other"}


def extract(ticket_id, text, max_attempts):
    """Ask, check and retry. Return status, attempts, failure_reason, result and the prompt characters sent."""
    feedback, reason, chars = "", "", 0
    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback)
        chars += len(prompt)
        raw = mock_extract(prompt, ticket_id, attempt)
        try:
            result = parse(raw)
        except ValueError as error:
            reason, detail = "parse", "it was not a bare JSON object (%s)" % error
        else:
            problems = check(result)
            if not problems:
                return {"status": "accepted", "attempts": attempt, "failure_reason": "", "result": result,
                        "chars": chars}
            reason, detail = "validation", "; ".join(problems)
        feedback = "Your previous response was invalid: " + detail
    return {"status": "rejected", "attempts": max_attempts, "failure_reason": reason, "result": {}, "chars": chars}


def main():
    sample = pd.read_csv("data/clean/tickets.csv").sort_values("ticket_id").head(SAMPLE_ROWS)
    texts = sample["text"].map(clean_for_prompt)

    before, after = int(sample["text"].str.len().sum()), int(texts.str.len().sum())
    with open("outputs/prompt_cleaning.json", "w", encoding="utf-8") as f:
        json.dump({"chars_before": before, "chars_after": after,
                   "reduction_pct": round(100 * (before - after) / before, 2)}, f, indent=2)

    tradeoff = []
    for max_attempts in (1, 2, 3):
        runs = [extract(tid, text, max_attempts) for tid, text in zip(sample["ticket_id"], texts)]
        accepted = sum(r["status"] == "accepted" for r in runs)
        tradeoff.append((max_attempts, accepted, len(runs) - accepted,
                         "%.4f" % (sum(r["attempts"] for r in runs) / len(runs)), sum(r["chars"] for r in runs)))
        if max_attempts == SHIPPED_ATTEMPTS:
            shipped = runs
    pd.DataFrame(tradeoff, columns=["max_attempts", "accepted", "rejected", "mean_attempts", "prompt_chars"]).to_csv(
        "outputs/extraction_tradeoff.csv", index=False)

    results = pd.DataFrame({
        "ticket_id": sample["ticket_id"].to_numpy(),
        "status": [r["status"] for r in shipped],
        "attempts": [r["attempts"] for r in shipped],
        "failure_reason": [r["failure_reason"] for r in shipped],
        "issue_type": [r["result"].get("issue_type", "") for r in shipped],
        "urgency": [r["result"].get("urgency", "") for r in shipped],
    })
    results.to_csv("outputs/extraction_results.csv", index=False)

    ok = (results["status"] == "accepted").to_numpy()
    expected = sample["category"].map(CATEGORY_TO_ISSUE).to_numpy()
    agreement = float((results["issue_type"].to_numpy() == expected)[ok].mean())
    with open("outputs/extraction_quality.json", "w", encoding="utf-8") as f:
        json.dump({"accepted": int(ok.sum()), "issue_type_agreement": round(agreement, 4)}, f, indent=2)
    print("extraction:", tradeoff)


if __name__ == "__main__":
    main()
