"""Part E1: one contract, used twice. CONTRACT writes the prompt and checks the reply."""
import json

CONTRACT = {
    "reasoning": {"type": "string", "note": "one sentence"},
    "customer_name": {"type": "string", "nullable": True},
    "product": {"type": "string", "nullable": True},
    "issue_type": {"type": "string", "allowed": ["billing", "technical", "cancellation", "other"]},
    "urgency": {"type": "string", "allowed": ["urgent", "normal", "low"]},
    "refund_requested": {"type": "boolean"},
    "amount_inr": {"type": "number", "nullable": True},
}

TYPE_CHECK = {
    "string": lambda v: isinstance(v, str),
    "boolean": lambda v: isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),  # True is an int in Python
}


def clean_for_prompt(text):
    return " ".join(text.replace("!", "").split())


def build_prompt(text, feedback=""):
    """Instruction, contract, optional feedback and, always last, the customer's message."""
    parts = ["Write only valid JSON following this contract", json.dumps(CONTRACT)]
    if feedback:
        parts.append(feedback)
    parts.append("MESSAGE: " + text)
    return "\n".join(parts)


def _reject_constant(name):
    raise ValueError("%s is not valid JSON" % name)


def parse(raw):
    """Strict parsing. Nothing is repaired: a reply inside a code fence is a failure."""
    result = json.loads(raw, parse_constant=_reject_constant)
    if not isinstance(result, dict):
        raise ValueError("the reply is not a JSON object")
    return result


def check(result):
    """Return the list of problems found in a parsed reply; an empty list means it can be trusted."""
    problems = []
    for key, rule in CONTRACT.items():
        if key not in result:
            problems.append("missing key %s" % key)
            continue
        value = result[key]
        if value is None and rule.get("nullable"):
            continue
        if not TYPE_CHECK[rule["type"]](value):
            problems.append("%s must be a %s%s" % (key, rule["type"], " or null" if rule.get("nullable") else ""))
        elif "allowed" in rule and value not in rule["allowed"]:
            problems.append("%s must be one of %s" % (key, ", ".join(rule["allowed"])))
    return problems
