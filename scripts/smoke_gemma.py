"""Synthetic native Google probes. No real manual data or API key printed."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gemma_provider import backend as gm
from gemma_provider.quota import GemmaQuota
from pydantic import BaseModel, ConfigDict


class Probe(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    answer: str


def check(client, model):
    r = client.chat(model=model, format=Probe.model_json_schema(),
                    messages=[{"role": "system", "content": "Synthetic API connectivity test."},
                              {"role": "user", "content": "Return the JSON object with answer equal to C14, and no other text."}])
    if r.finish_reason not in (None, "stop") or Probe.model_validate_json(r.message.content).answer != "C14":
        raise ValueError("synthetic structured probe failed")
    return {"model": model, "status": "passed", "usage": r.usage}


def main():
    try:
        with GemmaQuota() as quota:
            client, _ = gm.make_client()
            client = quota.wrap(client)
            for model in (gm.GEMMA, gm.LITE):
                quota.begin_case()
                print(json.dumps(check(client, model)), flush=True)
    except gm.GemmaConfigError as exc:
        print("Configuration: " + str(exc), file=sys.stderr)
        raise SystemExit(2) from None
    except Exception as exc:
        reason = getattr(locals().get("quota"), "stop_reason", None)
        print("Gemma smoke stopped: " + (reason or type(exc).__name__), file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
