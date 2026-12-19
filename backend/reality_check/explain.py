"""Plain-language explanation. Deterministic templates first; a local LLM (Ollama) may only
rephrase the headline, never change the decision. If Ollama is down the template is used."""
import json
import os
import urllib.request

ACTIONS = {
    "object": "Put the object back where the program expects it, or re-teach the points.",
    "reach": "Move the object closer to the robot, or re-teach the points.",
    "path": "Remove the obstacle from the robot's path.",
    "human": "Keep hands out of the cell; the robot resumes automatically when the zone is clear.",
    "plan": "Fix the program: it refers to something that does not exist.",
}


def notifications(result) -> list[str]:
    """Messages for the employee: things the robot is working around but a person should clean up."""
    out, seen = [], set()
    for c in result.checks:
        if c.kind == "path" and c.observed:
            if (c.subject, c.status) in seen:
                continue
            seen.add((c.subject, c.status))
            x, y = c.observed["x"], c.observed["y"]
            if c.status == "FIX":
                out.append(f"Please remove '{c.subject}' at ({x:.0f}, {y:.0f}) mm from the cell — "
                           f"the robot is detouring around it.")
            elif c.status == "STOP":
                out.append(f"Robot stopped: remove '{c.subject}' at ({x:.0f}, {y:.0f}) mm from its path.")
        if c.kind == "object" and c.status == "STOP":
            out.append(f"Robot stopped: check '{c.subject}' — {c.reason}.")
    return out


def explain(result) -> tuple[str, list[str], str]:
    stops = [c for c in result.checks if c.status == "STOP"]
    fixes = [c for c in result.checks if c.status == "FIX"]
    oks = [c for c in result.checks if c.status == "GO"]
    result.notifications = notifications(result)

    if result.decision == "STOP":
        head = f"STOP — {stops[0].reason}."
        if len(stops) > 1:
            head += f" (+{len(stops) - 1} more problem{'s' if len(stops) > 2 else ''})"
        action = ACTIONS.get(stops[0].kind, "Check the cell before restarting.")
    elif result.decision == "FIX":
        parts = [f"{c.subject} moved {c.offset_mm:.0f} mm" for c in fixes if c.kind == "object"]
        parts += [f"detour around {s}" for s in dict.fromkeys(c.subject for c in fixes if c.kind == "path")]
        head = f"FIX — {'; '.join(parts)}. Corrected plan is reachable and keeps clearance."
        rerouted = [c for c in fixes if c.kind == "path"]
        action = ("Running the detour; operator notified to clear the obstacle." if rerouted
                  else "Review the corrected points, then run.")
    else:
        head = f"GO — the scene matches the plan; all {len(oks)} assumptions hold."
        action = "Run."

    lines = [f"[{c.status}] {c.reason}" for c in stops + fixes + oks]
    return head, lines, action


def rephrase_with_ollama(headline: str, lines: list[str], timeout: float = 4.0) -> str | None:
    """Optional: ask a local Ollama model for a one-sentence operator message. Returns None on any failure."""
    model = os.environ.get("RC_OLLAMA_MODEL")
    if not model:
        return None
    prompt = ("You explain robot safety-check results to a factory operator in one short sentence. "
              "Do not change the decision word (GO/FIX/STOP). Facts:\n" + headline + "\n" + "\n".join(lines))
    body = json.dumps({"model": model, "prompt": prompt, "stream": False}).encode()
    req = urllib.request.Request(os.environ.get("RC_OLLAMA_URL", "http://127.0.0.1:11434") + "/api/generate",
                                 data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())["response"].strip()
    except Exception:
        return None
