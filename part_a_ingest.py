"""Part A, Task 2: pull every ticket from the paginated, rate-limited service.

Run: python part_a_ingest.py   (writes outputs/ingest_report.json)"""
import json
import os
import time

import requests

from mock_api import MockTicketAPI

MAX_FAILURES = 5  # consecutive failures allowed on one page


def auth_headers():
    """Read the token at call time. It is never printed, logged or written anywhere."""
    return {"Authorization": "Bearer " + os.environ.get("CARE_API_TOKEN", "demo-key")}


def _get_page(api, page, per_page, headers, sleep, stats):
    """Return one page, waiting and retrying on 429 and on timeouts."""
    failures = 0
    while True:
        stats["api_calls"] += 1
        stats["last_status"] = None
        retry_after = None
        try:
            response = api.get(page=page, per_page=per_page, headers=headers)
        except requests.exceptions.Timeout:
            stats["timeouts"] += 1
        else:
            stats["last_status"] = response.status_code
            if response.status_code == 200:
                return response.json()
            if response.status_code != 429:  # 400, 401 and anything unexpected: a retry cannot help
                raise RuntimeError("ticket service answered %d on page %d" % (response.status_code, page))
            stats["rate_limited_429"] += 1
            retry_after = response.headers.get("Retry-After")
        failures += 1
        if failures >= MAX_FAILURES:
            raise RuntimeError("page %d failed %d times in a row" % (page, failures))
        wait = int(retry_after) if retry_after is not None else 2 ** (failures - 1)  # 1, 2, 4, ...
        stats["simulated_wait_seconds"] += wait
        sleep(wait)


def fetch_all(api, per_page=50, sleep=time.sleep, headers=None, stats=None):
    """Fetch pages 1, 2, 3, ... until an empty page. Return (unique rows, stats).

    `stats` may be passed in so that the counters survive an exception."""
    headers = auth_headers() if headers is None else headers
    stats = {} if stats is None else stats
    stats.update(raw_rows_fetched=0, unique_tickets=0, duplicates_removed=0, api_calls=0, pages_with_data=0,
                 rate_limited_429=0, timeouts=0, simulated_wait_seconds=0, last_status=None)
    raw, page = [], 1
    while True:
        batch = _get_page(api, page, per_page, headers, sleep, stats)
        if not batch:
            break
        raw.extend(batch)
        stats["pages_with_data"] += 1
        page += 1
    first_seen = {}
    for row in raw:
        first_seen.setdefault(row["ticket_id"], row)  # rows inserted while paging arrive twice: keep the first
    rows = list(first_seen.values())
    stats["raw_rows_fetched"] = len(raw)
    stats["unique_tickets"] = len(rows)
    stats["duplicates_removed"] = len(raw) - len(rows)
    return rows, stats


def probe_auth_failure():
    """Call a fresh service without the header; report the status seen and whether we retried."""
    stats = {}
    try:
        fetch_all(MockTicketAPI(), sleep=lambda s: None, headers={}, stats=stats)
    except RuntimeError:
        pass
    return stats["last_status"], stats["api_calls"] > 1


def main():
    os.makedirs("outputs", exist_ok=True)
    _, stats = fetch_all(MockTicketAPI(), sleep=lambda s: None)
    stats.pop("last_status")
    stats["auth_failure_status"], stats["auth_failure_retried"] = probe_auth_failure()
    with open("outputs/ingest_report.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print("ingest:", stats)


if __name__ == "__main__":
    main()
