"""
BONUS: AGENTIC RAG — matches your 'Agentic-RAG-E2E' diagram's
LLM (Reason & Respond) -> AGENT (Plan & Act) -> TOOLS (Execute) stages.

This builds directly on Steps 1-5 you already ran: it reuses the same
retriever (RAG) to get the recommended book's name/author/edition from
the syllabus, then hands that to a *tool-calling* local LLM that plans
and executes web_search_tool -> source_finder_tool -> download_tool,
exactly like the diagram's flow.

Requirements:
- Ollama >= 0.3, running (`ollama serve`)
- A tool-calling-capable model pulled, e.g. `ollama pull llama3.1`
  (not every local model supports tool calling -- llama3.1, qwen2.5,
  and mistral-nemo do; smaller/older models may not)
"""
import inspect
import json

from openai import OpenAI

from step5_rag_answer import retriever
from tools_agentic import TOOL_IMPL, TOOL_SCHEMAS


def call_tool_safely(name: str, args: dict, trace: list) -> dict:
    """Call a tool defensively.

    Small/local tool-calling models (like llama3.1 over Ollama) don't
    always follow the JSON schema exactly -- they sometimes invent an
    argument name instead of passing through a previous tool's full
    output (e.g. calling source_finder_tool(title=...) instead of
    source_finder_tool(search_results=[...])). Instead of crashing the
    whole run on a TypeError, this:
      1. drops any argument the model hallucinated that isn't real,
      2. auto-fills missing required arguments from the previous
         tool's actual output in `trace` (which we trust more than
         the model's memory of it),
      3. only reports back an error (so the agent loop can react)
         if it truly can't be called.
    """
    func = TOOL_IMPL[name]
    sig = inspect.signature(func)
    valid_params = set(sig.parameters)

    clean_args = {k: v for k, v in args.items() if k in valid_params}

    required = {
        p for p, v in sig.parameters.items() if v.default is inspect.Parameter.empty
    }
    missing = required - clean_args.keys()

    if missing and trace:
        last_output = trace[-1]["output"]
        if "search_results" in missing and isinstance(last_output, list):
            clean_args["search_results"] = last_output
            missing.discard("search_results")
        if "url" in missing and isinstance(last_output, dict) and last_output.get("chosen_url"):
            clean_args["url"] = last_output["chosen_url"]
            missing.discard("url")
        if "filename" in missing and isinstance(last_output, dict):
            title = last_output.get("title") or last_output.get("chosen_url") or "download"
            safe_name = "".join(c if c.isalnum() else "_" for c in str(title))[:60]
            clean_args["filename"] = f"{safe_name}.pdf"
            missing.discard("filename")

    if missing:
        return {"error": f"Missing required argument(s) for {name}: {sorted(missing)}"}

    try:
        return func(**clean_args)
    except Exception as e:
        return {"error": f"{name} failed: {e}"}

client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
LOCAL_MODEL = "llama3.1"

SYSTEM_PROMPT = """You are a university library assistant agent.

You will be given retrieved syllabus context (a recommended book's
title/author/edition) -- this tells you WHAT book, but never contains
the actual file.

Plan (Agent step): decide you need to (1) search the web for the
book, (2) pick the best legitimate source, (3) attempt to fetch it.
Act: call web_search_tool, then source_finder_tool, then
download_tool, in that order.
Respond: if download succeeds, tell the student the file is ready.
If the tool refuses because no open-access source exists, explain
that clearly and give the reference link so they can access it
legally. Never suggest pirated/unauthorized sites.

IMPORTANT: When you need to act, you MUST issue an actual function/tool
call -- never type out the JSON for a tool call as plain text in your
reply. If you are not calling a tool, you are giving your final answer
to the student."""


def _extract_json_objects(text: str) -> list[str]:
    """Find top-level {...} substrings in text, respecting nesting."""
    objs, depth, start = [], 0, None
    for i, ch in enumerate(text or ""):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start is not None:
                objs.append(text[start : i + 1])
    return objs


def extract_pseudo_tool_call(content: str):
    """Fallback for local models (llama3.1 over Ollama is prone to this)
    that describe a tool call as JSON *text* in the message content
    instead of using the API's native tool-calling field. Without this,
    the agent loop would silently give up and treat that text as the
    final answer -- which is exactly what was happening. Scans the
    content for a `{"name": "...", "parameters"/"arguments": {...}}`
    shape and, if found, treats it as if the model had made a real
    tool call."""
    for raw in _extract_json_objects(content):
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        name = obj.get("name")
        if name in TOOL_IMPL:
            return name, (obj.get("parameters") or obj.get("arguments") or {})
    return None


def run_agentic_demo(student_prompt: str) -> dict:
    # RAG step (reuses Steps 1-5's retriever -- same index, same embeddings)
    docs = retriever.invoke(student_prompt)
    rag_context = "\n\n".join(d.page_content for d in docs[:2])

    messages = [
        {
            "role": "user",
            "content": f"Student request: \"{student_prompt}\"\n\n"
            f"Retrieved syllabus context:\n{rag_context}\n\n"
            "Plan and execute the steps needed to get this book to the student.",
        }
    ]

    trace = []
    for _ in range(6):
        response = client.chat.completions.create(
            model=LOCAL_MODEL,
            messages=[{"role": "system", "content": SYSTEM_PROMPT}] + messages,
            tools=TOOL_SCHEMAS,
        )
        msg = response.choices[0].message
        messages.append({"role": "assistant", "content": msg.content, "tool_calls": msg.tool_calls})

        if msg.tool_calls:
            for call in msg.tool_calls:
                name = call.function.name
                args = json.loads(call.function.arguments)
                result = call_tool_safely(name, args, trace)
                trace.append({"tool": name, "input": args, "output": result})
                messages.append(
                    {"role": "tool", "tool_call_id": call.id, "content": json.dumps(result)}
                )
            continue

        # No native tool call -- check whether the model just typed the
        # tool call out as text instead (see extract_pseudo_tool_call).
        pseudo = extract_pseudo_tool_call(msg.content)
        if pseudo is None:
            return {"rag_context": rag_context, "trace": trace, "final_answer": msg.content}

        name, args = pseudo
        result = call_tool_safely(name, args, trace)
        trace.append({"tool": name, "input": args, "output": result})
        messages.append(
            {
                "role": "user",
                "content": f"(Note: your last reply described a tool call as text "
                f"instead of calling it -- I ran it for you.)\n\n"
                f"Result of {name}: {json.dumps(result)}\n\n"
                "Continue the plan: call the next tool needed (as an actual "
                "tool call, not text), or give your final answer to the student "
                "if you are done.",
            }
        )

    return {"rag_context": rag_context, "trace": trace, "final_answer": "Stopped: max turns."}


DEFAULT_PROMPT = "Download the Think Data Structures book"
# ^ Deliberately not the Weiss textbook from the diagram's example -- that
# one is in-copyright, so the agent will correctly refuse to auto-download
# it and hand back a reference link instead (still a good thing to show!).
# "Think Data Structures" by Allen Downey is released under a Creative
# Commons license and hosted as a direct PDF, so this prompt lets the
# download_tool actually succeed live.


def get_live_prompt() -> str:
    """Type the student's request live during the session instead of using
    the hardcoded default. Falls back to the default on blank input."""
    try:
        typed = input(
            f"\nStudent request (Enter for default: '{DEFAULT_PROMPT}'): "
        ).strip()
    except EOFError:
        typed = ""
    return typed or DEFAULT_PROMPT


if __name__ == "__main__":
    result = run_agentic_demo(get_live_prompt())

    print("\n--- RAG context handed to the agent ---")
    print(result["rag_context"])

    print("\n--- Agent's tool trace (Plan & Act -> Execute) ---")
    for step in result["trace"]:
        print(f"  [{step['tool']}] input={step['input']}")
        print(f"    -> {step['output']}")

    print("\n--- Final answer to student ---")
    print(result["final_answer"])