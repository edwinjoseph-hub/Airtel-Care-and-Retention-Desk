"""Part A, Task 4: a small schema validator. It reports problems and never repairs a value."""

SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {"type": "str", "required": True, "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]},
    "contract": {"type": "str", "required": True, "allowed": ["month-to-month", "one-year", "two-year"]},
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}

MISSING = {"", "NA", "null", "None"}


def is_missing(value):
    return value is None or str(value).strip() in MISSING


def safe_int(value):
    """int, or None when the value cannot be read as a whole number."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def safe_float(value):
    """float, or None when the value cannot be read as a number."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


CONVERT = {"int": safe_int, "float": safe_float, "str": lambda v: v if isinstance(v, str) else None}


def validate_record(record, schema):
    """Return a list of (field, rule) pairs, one for every rule the record breaks."""
    problems = []
    for field, rules in schema.items():
        raw = record.get(field)
        if is_missing(raw):
            if rules.get("required"):
                problems.append((field, "required"))
            continue
        value = CONVERT[rules["type"]](raw)
        if value is None:
            problems.append((field, "type"))
            continue
        if "min" in rules and value < rules["min"]:
            problems.append((field, "min"))
        if "max" in rules and value > rules["max"]:
            problems.append((field, "max"))
        if "allowed" in rules and value not in rules["allowed"]:
            problems.append((field, "allowed"))
    return problems
