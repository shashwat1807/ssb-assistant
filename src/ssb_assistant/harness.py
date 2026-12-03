"""Small custom agent harness: tool schemas, allow-list, bounded loop, retries and traces."""
import json, time
from dataclasses import dataclass, field
from typing import Callable
from .config import settings
from .db import connect

@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict
    function: Callable[[dict], dict]

@dataclass
class RunTrace:
    steps: list = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    status: str = "running"

def run_agent(agent_name: str, item_id: int, system: str, user: str,
              tools: list[Tool], max_steps: int | None = None) -> dict:
    if not settings.anthropic_api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is missing.")
    allowed = {t.name: t for t in tools}
    from anthropic import Anthropic
    from anthropic import NotFoundError
    api = Anthropic(api_key=settings.anthropic_api_key)
    trace = RunTrace()
    messages = [{"role":"user","content":user}]
    status, final = "failed", None
    max_steps = max_steps or settings.max_agent_steps
    agent_model = settings.agent_model
    started = time.time()
    try:
        for step in range(max_steps):
            request = {
                "model": agent_model,
                "max_tokens": 1800,
                "system": system,
                "tools": [{"name": t.name, "description": t.description,
                           "input_schema": t.input_schema} for t in tools],
                "messages": messages,
            }
            try:
                response = api.messages.create(**request)
            except NotFoundError:
                if agent_model == settings.model:
                    raise
                previous_model = agent_model
                agent_model = settings.model
                trace.steps.append({
                    "step": step + 1,
                    "model_fallback": {
                        "from": previous_model,
                        "to": agent_model,
                        "reason": "Configured agent model was not found or is unavailable to this API key.",
                    },
                })
                request["model"] = agent_model
                response = api.messages.create(**request)
            trace.input_tokens += response.usage.input_tokens
            trace.output_tokens += response.usage.output_tokens
            tool_uses = [b for b in response.content if b.type == "tool_use"]
            if not tool_uses:
                final = "".join(b.text for b in response.content if b.type == "text")
                status = "completed"
                trace.steps.append({"step":step+1,"assistant_text":final})
                break
            messages.append({"role":"assistant","content":response.content})
            tool_results = []
            for call in tool_uses:
                if call.name not in allowed:
                    result = {"error":f"Tool not allowed: {call.name}"}
                else:
                    try:
                        result = allowed[call.name].function(call.input)
                    except Exception as exc:
                        result = {"error":str(exc)}
                trace.steps.append({"step":step+1,"tool":call.name,
                                    "input":call.input,"result":result})
                tool_results.append({"type":"tool_result","tool_use_id":call.id,
                                     "content":json.dumps(result, ensure_ascii=False)})
            messages.append({"role":"user","content":tool_results})
        else:
            status = "step_limit"
            final = "Agent reached its step limit; sent to human review."
    except Exception as exc:
        trace.steps.append({"error":str(exc)})
        status = "failed"
        final = f"Agent failed safely: {exc}"
    if status != "completed":
        with connect() as con:
            con.execute("INSERT INTO review_queue(item_type,item_id,reason) VALUES (?,?,?)",
                        (agent_name, item_id, final or status))
    cost = (trace.input_tokens * settings.input_cost +
            trace.output_tokens * settings.output_cost) / 1_000_000
    with connect() as con:
        con.execute("""INSERT INTO agent_traces
          (agent_name,item_id,status,trace_json,input_tokens,output_tokens,estimated_cost_usd)
          VALUES (?,?,?,?,?,?,?)""",
          (agent_name,item_id,status,json.dumps(trace.steps,ensure_ascii=False,indent=2),
           trace.input_tokens,trace.output_tokens,cost))
    return {"status":status,"result":final,"trace":trace.steps,
            "input_tokens":trace.input_tokens,"output_tokens":trace.output_tokens,
            "estimated_cost_usd":cost}
