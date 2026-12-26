"""The LLM call: fact sheet in, short operator summary out (Phase 7.2).

This is the "the LLM only writes them up" half. Claude gets:
  - a fixed SYSTEM_PROMPT (the rules: only these facts, no physical meaning, exact numbers)
  - one fact sheet from facts.py, as JSON
and must answer in a fixed shape (the Explanation model below). That's called
structured output: the API constrains the reply to that JSON schema, so we get
fields we can store and check, never free text we'd have to pick apart.

Credentials: `ant auth login` (a browser sign-in), or ANTHROPIC_API_KEY in the
environment. anthropic.Anthropic() finds either one by itself.

Try it (TimescaleDB up, with a replay stored):
    python -m src.explainer.llm --chan S-1 --start-step 5349 --dry-run   # print the prompt, no API call, free
    python -m src.explainer.llm --chan S-1 --start-step 5349             # ~1-2 cents
"""

import argparse
import json
from dataclasses import dataclass
from datetime import datetime

import anthropic
import psycopg
from pydantic import BaseModel, Field

from src.explainer.facts import build_facts
from src.storage.db import connect

MODEL = "claude-opus-5-5"
# Effort controls how much the model thinks before answering. Writing up facts that
# are already computed is an easy task, so "low" is enough (this model's default is
# "medium"). Thinking can't be switched off on this model; effort is the lever.
EFFORT = "low"
MAX_TOKENS = 4000          # includes thinking; the summary itself is ~150 tokens
PRICE_PER_M = (4.00, 20.00)   # $ per million input / output tokens for this model

SYSTEM_PROMPT = """\
You write short alarm summaries for spacecraft operators watching live telemetry.

You get a fact sheet (JSON) about one alarm. Code computed every fact in it from the \
data; you turn it into plain English an operator can read in ten seconds.

Rules:
1. Use only the facts in the fact sheet. Don't guess causes, and don't add knowledge \
about spacecraft.
2. The data is anonymized. Never say or hint at what the channel physically measures \
(no temperature, voltage, current, pressure, power, battery, attitude, and so on), and \
never guess what a command does. Say "the value" and "command 4".
3. When you state a number, copy it exactly as it is written in the fact sheet. Don't \
round it, convert it, or compute new numbers from it.
4. Report durations in steps, not seconds: the seconds are replay time, not spacecraft time.
5. Match your tone to detector.evidence: "strong" can be stated plainly; "weak" means \
the error only just crossed the threshold, so say it may be a false alarm.
6. Describe the behaviour using `shape`:
   - flatline: the value got stuck at one level for a stretch
   - spike: a brief jump far from normal
   - level_shift: the typical level moved and stayed there
   - noisier: the value moved around much more than normal
   - unclear: no simple pattern; the model found the behaviour unexpected, but the \
shape has no simple name
7. Commands: the same commands are on routinely on this channel, so mention them only \
as context ("commands 0 and 4 were active"), never as a cause.
8. If other channels alarmed at the same time, say so; if none did, you may say so.
"""


class Explanation(BaseModel):
    """The shape the LLM must answer in (sent to the API as a JSON schema)."""

    headline: str = Field(description="At most 12 words: what happened, in plain English.")
    summary: str = Field(description="2 to 4 sentences for the operator, following the rules.")
    caveats: list[str] = Field(
        description="Short notes on what the facts can't tell, e.g. weak evidence or unknown cause. Can be empty."
    )


@dataclass
class ExplainResult:
    """An explanation plus what it cost and who wrote it (worth storing next to it)."""

    explanation: Explanation | None   # None if the model declined (stop_reason "refusal")
    stop_reason: str
    model: str                        # the model that actually answered (a fallback may have)
    input_tokens: int
    output_tokens: int
    request_id: str | None

    @property
    def cost_usd(self) -> float:
        return (self.input_tokens * PRICE_PER_M[0] + self.output_tokens * PRICE_PER_M[1]) / 1_000_000


def user_message(facts: dict) -> str:
    """The one message the LLM sees besides the system prompt: just the fact sheet."""
    return "Fact sheet:\n" + json.dumps(facts, indent=2)


def explain(client: anthropic.Anthropic, facts: dict) -> ExplainResult:
    """Ask Claude for one explanation. Raises anthropic.APIError on API/network failures."""
    response = client.beta.messages.parse(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_message(facts)}],
        output_format=Explanation,               # -> structured output, validated into an Explanation
        output_config={"effort": EFFORT},
        # If a safety classifier declines the request, the API re-runs it on a fallback
        # model inside the same call, instead of just stopping.
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )
    if response.stop_reason == "max_tokens":
        raise RuntimeError(f"reply cut off at {MAX_TOKENS} tokens (request {response._request_id})")
    return ExplainResult(
        explanation=response.parsed_output if response.stop_reason != "refusal" else None,
        stop_reason=response.stop_reason,
        model=response.model,
        input_tokens=response.usage.input_tokens,
        output_tokens=response.usage.output_tokens,
        request_id=response._request_id,
    )


def find_alarm_start(conn: psycopg.Connection, chan: str, start_step: int) -> datetime:
    """The newest alarm of a channel that started at this step (newest = latest replay)."""
    row = conn.execute(
        "SELECT start_time FROM anomalies WHERE chan = %s AND start_step = %s ORDER BY start_time DESC LIMIT 1",
        (chan, start_step),
    ).fetchone()
    if row is None:
        raise LookupError(f"no alarm for {chan} starting at step {start_step}")
    return row[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Explain one stored alarm with Claude.")
    parser.add_argument("--chan", required=True)
    parser.add_argument("--start-step", type=int, required=True)
    parser.add_argument("--dry-run", action="store_true", help="print exactly what would be sent; no API call")
    args = parser.parse_args()

    with connect() as conn:
        facts = build_facts(conn, args.chan, find_alarm_start(conn, args.chan, args.start_step))

    if args.dry_run:
        print("=== system ===\n" + SYSTEM_PROMPT + "\n=== user ===\n" + user_message(facts))
        return

    try:
        result = explain(anthropic.Anthropic(), facts)
    except anthropic.APIStatusError as e:   # the API answered with an error (bad request, no credits, overloaded...)
        raise SystemExit(f"API error {e.status_code}: {e.message} (request {e.request_id})")
    except anthropic.APIConnectionError:
        raise SystemExit("could not reach the Anthropic API: check your internet connection")
    if result.explanation is None:
        print(f"declined (stop_reason={result.stop_reason}, request {result.request_id})")
        return
    e = result.explanation
    print(f"\n{e.headline}\n\n{e.summary}\n")
    for c in e.caveats:
        print(f"  - {c}")
    print(f"\n[{result.model} | {result.input_tokens} in / {result.output_tokens} out tokens | "
          f"${result.cost_usd:.4f} | request {result.request_id}]")


if __name__ == "__main__":
    main()
