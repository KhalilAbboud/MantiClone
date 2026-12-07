"""Check OPENROUTER credentials and JSON response contract using only synthetic data.
Run from repo root with PYTHONPATH=src. No PDF, ticket or user data is sent.
"""
import argparse
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from openrouter_provider import backend as op
from openrouter_provider.quota import OpenRouterQuota
from pydantic import BaseModel, ConfigDict


class Probe(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    answer: str


def check(client, model):
    result = client.chat(model=model, format=Probe.model_json_schema(),
                         messages=[{"role":"system", "content":"This is a synthetic API connectivity test."},
                                   {"role":"user", "content":"Return the JSON object with answer equal to C14, and no other text."}])
    if result.finish_reason not in (None,"stop") or Probe.model_validate_json(result.message.content).answer != "C14":
        raise ValueError("synthetic structured probe failed")
    return {"model":model, "status":"passed", "usage":result.usage}


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--vision",action="store_true",help="Explicitly send a synthetic test image to OpenRouter")
    args=ap.parse_args(argv)
    try:
        with OpenRouterQuota() as quota:
            client,_=op.make_client()
            client=quota.wrap(client)
            for model in dict.fromkeys((client.settings.model,client.settings.judge_model)):
                quota.begin_case()
                print(json.dumps(check(client,model)),flush=True)
            if args.vision:
                from PIL import Image, ImageDraw
                import yaml
                img=Image.new("RGB",(400,200),"white")
                ImageDraw.Draw(img).text((35,35),"TEST PANEL C14",fill="black")
                stream=io.BytesIO();img.save(stream,"PNG")
                prompt=yaml.safe_load((ROOT/"prompts/visual_analysis_v2.yaml").read_text(encoding="utf-8"))
                quota.begin_case()
                result=op.make_vision(client,prompt)(stream.getvalue())
                print(json.dumps({"model":client.settings.vision_model,"vision_contract":"passed","readable":result["readable"],
                                  "visible_text":result["visible_text"]}),flush=True)
    except op.OpenRouterConfigError as exc:
        print("Configuration: "+str(exc),file=sys.stderr);raise SystemExit(2) from None
    except Exception as exc:
        reason=getattr(locals().get("quota"),"stop_reason",None)
        print("OpenRouter smoke stopped: "+(reason or type(exc).__name__),file=sys.stderr)
        raise SystemExit(1) from None


if __name__=="__main__":
    main()
