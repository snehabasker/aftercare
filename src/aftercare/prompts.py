"""Every LLM prompt in the project, fingerprinted. eval/prompts.lock.json records the hash of
each prompt version: changing a prompt or schema without bumping its version fails a test, so
a result in runs/ can always be traced to the exact prompt that produced it.

Update the lock after a deliberate bump: python -m aftercare.prompts --update
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

LOCK = Path(__file__).resolve().parents[2] / "eval" / "prompts.lock.json"


def registry() -> dict[str, tuple[str, object]]:
    """name -> (version, everything the model sees that is fixed)."""
    from . import agent, assistant, invariance, judge, router

    return {
        "assistant": (assistant.PROMPT_VERSION,
                      [assistant.SYSTEM, assistant.USER, assistant.ANSWER_SCHEMA]),
        "judge": (judge.JUDGE_VERSION,
                  [judge.JUDGE_SYSTEM, judge.JUDGE_USER, judge.VERDICT_SCHEMA]),
        "router": (router.ROUTER_PROMPT_VERSION, [router.ROUTER_SYSTEM, router.ROUTER_SCHEMA]),
        "translate": (invariance.TRANSLATE_VERSION,
                      [invariance.TRANSLATE_SYSTEM, invariance.TRANSLATE_SCHEMA]),
        "agent": (agent.AGENT_PROMPT_VERSION, [agent.SYSTEM, agent.USER, agent.STEP_SCHEMA]),
    }


def fingerprint(content: object) -> str:
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()[:16]


def current() -> dict[str, dict[str, str]]:
    return {name: {"version": v, "sha": fingerprint(c)} for name, (v, c) in registry().items()}


def stale(lock: dict) -> list[str]:
    """Prompts whose content changed while their version did not."""
    out = []
    for name, now in current().items():
        old = lock.get(name)
        if old and old["version"] == now["version"] and old["sha"] != now["sha"]:
            out.append(f"{name}: content changed but version is still {now['version']}")
        if old is None:
            out.append(f"{name}: not in {LOCK.name}")
    return out


if __name__ == "__main__":
    if "--update" in sys.argv:
        LOCK.write_text(json.dumps(current(), indent=1) + "\n", encoding="utf-8")
        print(f"wrote {LOCK}")
    else:
        print("\n".join(stale(json.loads(LOCK.read_text(encoding="utf-8")))) or "lock is current")
