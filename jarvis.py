import json
import os
import re
import math
import shlex
from datetime import datetime, timezone
from typing import List, Dict, Any, Optional, Tuple, Callable

from openai import OpenAI

client = OpenAI()

# ----------------------------
# Models / cost controls
# ----------------------------
CHAT_MODEL = "gpt-5-mini"
EMBED_MODEL = "text-embedding-3-small"

MAX_OUTPUT_TOKENS = 900
HISTORY_TURNS_TO_KEEP = 12

# Tool-calling behavior
TOOL_DECISION_MAX_TOKENS = 220      # small: just enough for JSON decision
TOOL_NLG_MAX_TOKENS = 220           # small: just enough to phrase result
USE_LLM_TO_PHRASE_TOOL_RESULTS = True   # set False to save cost

# Semantic memory retrieval
TOP_K_MEMORY = 8
MIN_COSINE_SIM = 0.15

MEMORY_FILE = "memory.json"
NOTES_FILE = "notes.json"
TODOS_FILE = "todos.json"


# ----------------------------
# Helpers
# ----------------------------
def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _looks_like_secret(text: str) -> bool:
    t = text.strip()
    secret_patterns = [
        r"\bsk-[A-Za-z0-9_\-]{10,}\b",
        r"\bapi[_-]?key\b",
        r"\bpassword\b",
        r"\bsecret\b",
        r"\btoken\b",
        r"\bprivate\s*key\b",
        r"-----BEGIN (?:RSA|OPENSSH|EC|DSA) PRIVATE KEY-----",
    ]
    return any(re.search(p, t, re.IGNORECASE) for p in secret_patterns)


def cosine_similarity(a: List[float], b: List[float]) -> float:
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (math.sqrt(na) * math.sqrt(nb))


def embed_text(text: str) -> List[float]:
    resp = client.embeddings.create(model=EMBED_MODEL, input=text)
    return resp.data[0].embedding


def _load_list(path: str) -> List[Dict[str, Any]]:
    if not os.path.exists(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _save_list(path: str, items: List[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(items, f, indent=2, ensure_ascii=False)


# ----------------------------
# Semantic long-term memory
# ----------------------------
def load_memory() -> List[Dict[str, Any]]:
    mem = _load_list(MEMORY_FILE)
    cleaned = []
    for item in mem:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text", "")).strip()
        emb = item.get("embedding")
        if text and isinstance(emb, list) and emb:
            cleaned.append({"text": text, "created_at": item.get("created_at", ""), "embedding": emb})
        elif text:
            cleaned.append({"text": text, "created_at": item.get("created_at", ""), "embedding": None})
    return cleaned


def save_memory(memory: List[Dict[str, Any]]) -> None:
    _save_list(MEMORY_FILE, memory)


def remember_fact(memory: List[Dict[str, Any]], text: str) -> str:
    text = text.strip()
    if not text:
        return "Tell me what to remember after `remember:`"
    if _looks_like_secret(text):
        return "I won’t store that—looks like it could be a secret (API key/password/token)."
    if any(m["text"].lower() == text.lower() for m in memory):
        return "Already stored."

    emb = embed_text(text)
    memory.append({"text": text, "created_at": _utc_now_iso(), "embedding": emb})
    save_memory(memory)
    return f"Saved to memory. (Total: {len(memory)})"


def list_memory(memory: List[Dict[str, Any]]) -> str:
    if not memory:
        return "Memory is empty."
    lines = ["Memory:"]
    for i, item in enumerate(memory, start=1):
        lines.append(f"{i}. {item['text']}")
    return "\n".join(lines)


def forget_fact(memory: List[Dict[str, Any]], arg: str) -> str:
    arg = arg.strip()
    if not arg:
        return "Use `forget: <number>` or `forget: <text>`"

    if arg.isdigit():
        idx = int(arg)
        if idx < 1 or idx > len(memory):
            return f"Invalid number. Choose 1–{len(memory)}."
        removed = memory.pop(idx - 1)
        save_memory(memory)
        return f"Forgot: {removed['text']}"

    needle = arg.lower()
    before = len(memory)
    memory[:] = [m for m in memory if needle not in m["text"].lower()]
    after = len(memory)
    if after == before:
        return "I didn’t find anything matching that."
    save_memory(memory)
    return f"Forgot {before - after} item(s). (Total: {after})"


def clear_memory(memory: List[Dict[str, Any]]) -> str:
    memory.clear()
    save_memory(memory)
    return "Memory cleared."


def upgrade_memory_embeddings(memory: List[Dict[str, Any]]) -> str:
    changed = 0
    for item in memory:
        if item.get("embedding") is None:
            item["embedding"] = embed_text(item["text"])
            changed += 1
    if changed:
        save_memory(memory)
        return f"Upgraded {changed} memory item(s) with embeddings."
    return "Nothing to upgrade."


def select_relevant_memory(memory: List[Dict[str, Any]], user_input: str) -> List[str]:
    if not memory:
        return []
    q_emb = embed_text(user_input)
    scored: List[Tuple[float, str]] = []

    for item in memory:
        emb = item.get("embedding")
        if not isinstance(emb, list) or not emb:
            continue
        sim = cosine_similarity(q_emb, emb)
        scored.append((sim, item["text"]))

    scored.sort(key=lambda x: x[0], reverse=True)
    top = [(s, t) for s, t in scored[:TOP_K_MEMORY] if s >= MIN_COSINE_SIM]
    return [t for _, t in top]


# ----------------------------
# Notes / Todos (local tools)
# ----------------------------
def notes_load() -> List[Dict[str, Any]]:
    return _load_list(NOTES_FILE)


def notes_save(items: List[Dict[str, Any]]) -> None:
    _save_list(NOTES_FILE, items)


def todos_load() -> List[Dict[str, Any]]:
    return _load_list(TODOS_FILE)


def todos_save(items: List[Dict[str, Any]]) -> None:
    _save_list(TODOS_FILE, items)


def tool_time() -> str:
    now = datetime.now().astimezone()
    return now.strftime("Local time: %Y-%m-%d %H:%M:%S %Z")


def tool_calc(expr: str) -> str:
    allowed = re.fullmatch(r"[0-9\.\s\+\-\*\/\(\)%]+", expr)
    if not allowed:
        return "Calc error: only numbers and + - * / ( ) % are allowed."
    try:
        result = eval(expr, {"__builtins__": {}}, {})
        return f"Result: {result}"
    except Exception as e:
        return f"Calc error: {e}"


def tool_note_add(text: str) -> str:
    text = text.strip()
    if not text:
        return "Usage: note add <text>"
    if _looks_like_secret(text):
        return "I won’t store that—looks like it could be a secret."
    notes = notes_load()
    notes.append({"text": text, "created_at": _utc_now_iso()})
    notes_save(notes)
    return f"Saved note. (Total notes: {len(notes)})"


def tool_note_list() -> str:
    notes = notes_load()
    if not notes:
        return "No notes yet."
    lines = ["Notes:"]
    start = max(1, len(notes) - 19)
    for i, n in enumerate(notes[-20:], start=start):
        lines.append(f"{i}. {n['text']}")
    return "\n".join(lines)


def tool_note_search(query: str) -> str:
    query = query.strip().lower()
    if not query:
        return "Usage: note search <keywords>"
    notes = notes_load()
    hits = [(i + 1, n["text"]) for i, n in enumerate(notes) if query in n.get("text", "").lower()]
    if not hits:
        return "No matches."
    lines = ["Matches:"]
    for idx, text in hits[:20]:
        lines.append(f"{idx}. {text}")
    return "\n".join(lines)


def tool_todo_add(text: str) -> str:
    text = text.strip()
    if not text:
        return "Usage: todo add <task>"
    todos = todos_load()
    todos.append({"text": text, "done": False, "created_at": _utc_now_iso()})
    todos_save(todos)
    return f"Added todo. (Total todos: {len(todos)})"


def tool_todo_list() -> str:
    todos = todos_load()
    if not todos:
        return "No todos yet."
    lines = ["Todos:"]
    for i, t in enumerate(todos, start=1):
        mark = "✓" if t.get("done") else " "
        lines.append(f"{i}. [{mark}] {t['text']}")
    return "\n".join(lines)


def tool_todo_done(num: str) -> str:
    if not num.isdigit():
        return "Usage: todo done <number>"
    idx = int(num)
    todos = todos_load()
    if idx < 1 or idx > len(todos):
        return f"Invalid number. Choose 1–{len(todos)}."
    todos[idx - 1]["done"] = True
    todos_save(todos)
    return f"Marked done: {todos[idx - 1]['text']}"


def tool_todo_clear_done() -> str:
    todos = todos_load()
    before = len(todos)
    todos = [t for t in todos if not t.get("done")]
    todos_save(todos)
    return f"Cleared {before - len(todos)} done todo(s)."


# ----------------------------
# Tool registry + safety gates
# ----------------------------
ToolFunc = Callable[..., str]

TOOLS: Dict[str, Dict[str, Any]] = {
    "time": {"desc": "Get the current local time.", "args": {}, "fn": lambda: tool_time(), "danger": False},
    "calc": {"desc": "Evaluate a basic math expression.", "args": {"expr": "string"}, "fn": lambda expr: tool_calc(expr), "danger": False},

    "note_add": {"desc": "Add a note.", "args": {"text": "string"}, "fn": lambda text: tool_note_add(text), "danger": False},
    "note_list": {"desc": "List notes.", "args": {}, "fn": lambda: tool_note_list(), "danger": False},
    "note_search": {"desc": "Search notes by keywords.", "args": {"query": "string"}, "fn": lambda query: tool_note_search(query), "danger": False},

    "todo_add": {"desc": "Add a todo task.", "args": {"text": "string"}, "fn": lambda text: tool_todo_add(text), "danger": False},
    "todo_list": {"desc": "List todos.", "args": {}, "fn": lambda: tool_todo_list(), "danger": False},
    "todo_done": {"desc": "Mark a todo as done by number.", "args": {"num": "string"}, "fn": lambda num: tool_todo_done(num), "danger": False},
    "todo_clear_done": {"desc": "Delete completed todos.", "args": {}, "fn": lambda: tool_todo_clear_done(), "danger": True},

    "memory_list": {"desc": "List long-term memory facts.", "args": {}, "fn": None, "danger": False},
    "memory_remember": {"desc": "Store a long-term memory fact.", "args": {"text": "string"}, "fn": None, "danger": False},
    "memory_forget": {"desc": "Forget a memory item by number or matching text.", "args": {"arg": "string"}, "fn": None, "danger": True},
    "memory_clear": {"desc": "Clear all long-term memory.", "args": {}, "fn": None, "danger": True},
    "memory_upgrade": {"desc": "Add embeddings to any older memory items missing embeddings.", "args": {}, "fn": None, "danger": True},
}


# ----------------------------
# LLM response parsing
# ----------------------------
def extract_output_text(resp) -> str:
    text = getattr(resp, "output_text", None)
    if isinstance(text, str) and text.strip():
        return text.strip()

    data = resp.model_dump() if hasattr(resp, "model_dump") else {}
    chunks: List[str] = []
    for item in data.get("output", []) or []:
        for block in (item.get("content") or []):
            if block.get("type") in ("output_text", "text"):
                t = block.get("text", "")
                if t:
                    chunks.append(t)
    return "\n".join(chunks).strip()


def _extract_json_object(s: str) -> Optional[dict]:
    """
    Best effort: find first {...} JSON object in a string.
    """
    s = s.strip()
    if not s:
        return None

    # If the model wrapped it in code fences
    s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.IGNORECASE).strip()
    s = re.sub(r"\s*```$", "", s).strip()

    # Direct parse
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass

    # Find first JSON object substring
    m = re.search(r"\{.*\}", s, flags=re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


# ----------------------------
# LLM: decide tool vs chat
# ----------------------------
def build_tool_list_text() -> str:
    lines = []
    for name, meta in TOOLS.items():
        args = meta.get("args", {})
        arg_str = ", ".join([f"{k}:{v}" for k, v in args.items()]) if args else "(no args)"
        danger = "YES" if meta.get("danger") else "NO"
        lines.append(f"- {name} | args: {arg_str} | destructive: {danger} | {meta.get('desc')}")
    return "\n".join(lines)


def decide_action(user_input: str, memory: List[Dict[str, Any]], history: List[Dict[str, str]]) -> Dict[str, Any]:
    """
    Returns a dict like:
      {"action":"tool","tool":"todo_add","args":{"text":"..."}}
      {"action":"chat"}
    """
    relevant = []
    try:
        relevant = select_relevant_memory(memory, user_input)
    except Exception:
        relevant = []

    system_lines = [
        "You are JARVIS. Your job right now is ONLY to decide whether to use a local tool.",
        "If a local tool can satisfy the request, choose a tool.",
        "Otherwise choose chat.",
        "",
        "Return ONLY valid JSON (no extra text).",
        "Schema:",
        '{"action":"tool","tool":"<tool_name>","args":{...}}  OR  {"action":"chat"}',
        "",
        "Available tools:",
        build_tool_list_text(),
    ]
    if relevant:
        system_lines.append("")
        system_lines.append("Relevant long-term memory (may help decide):")
        for fact in relevant:
            system_lines.append(f"- {fact}")

    messages = [{"role": "system", "content": "\n".join(system_lines)}]
    # light history so it has context for what “that” refers to
    messages.extend(history[-6:])
    messages.append({"role": "user", "content": user_input})

    resp = client.responses.create(
        model=CHAT_MODEL,
        input=messages,
        max_output_tokens=TOOL_DECISION_MAX_TOKENS,
        reasoning={"effort": "low"},
    )

    obj = _extract_json_object(extract_output_text(resp))
    if not obj or "action" not in obj:
        # fall back: treat as chat
        return {"action": "chat"}
    return obj


def phrase_tool_result(user_input: str, tool_name: str, tool_result: str) -> str:
    """
    Optional second tiny call to make output feel more assistant-like.
    """
    resp = client.responses.create(
        model=CHAT_MODEL,
        input=[
            {"role": "system", "content": "You are JARVIS. Reply in plain text, concise and helpful."},
            {"role": "user", "content": f"User asked: {user_input}\nTool used: {tool_name}\nTool result:\n{tool_result}\n\nRespond to the user using the tool result."},
        ],
        max_output_tokens=TOOL_NLG_MAX_TOKENS,
        reasoning={"effort": "low"},
    )
    out = extract_output_text(resp)
    return out or tool_result


# ----------------------------
# Main chat response (when not using tools)
# ----------------------------
def generate_chat_response(user_input: str, memory: List[Dict[str, Any]], history: List[Dict[str, str]]) -> str:
    relevant = []
    try:
        relevant = select_relevant_memory(memory, user_input)
    except Exception:
        relevant = []

    system_lines = [
        "You are JARVIS, Shawn's personal assistant.",
        "Reply with a helpful answer in plain text.",
        "Be concise by default, but be thorough when needed.",
    ]
    if relevant:
        system_lines.append("Relevant long-term memory (use only if helpful):")
        for fact in relevant:
            system_lines.append(f"- {fact}")

    messages = [{"role": "system", "content": "\n".join(system_lines)}]
    messages.extend(history[-HISTORY_TURNS_TO_KEEP * 2 :])
    messages.append({"role": "user", "content": user_input})

    try:
        resp = client.responses.create(
            model=CHAT_MODEL,
            input=messages,
            max_output_tokens=MAX_OUTPUT_TOKENS,
            reasoning={"effort": "low"},
        )
    except Exception as e:
        return f"(Jarvis encountered an error: {e})"

    out = extract_output_text(resp)
    return out or "(Jarvis produced no text output.)"


# ----------------------------
# CLI
# ----------------------------
def help_text() -> str:
    return (
        "Commands (direct):\n"
        "  help\n"
        "  memory\n"
        "  remember: <fact>\n"
        "  forget: <num|text>\n"
        "  clear memory\n"
        "  upgrade memory\n"
        "  exit\n"
        "\n"
        "Local tool commands (direct):\n"
        "  time\n"
        "  calc <expression>\n"
        "  note add <text>\n"
        "  note list\n"
        "  note search <keywords>\n"
        "  todo add <task>\n"
        "  todo list\n"
        "  todo done <number>\n"
        "  todo clear-done\n"
        "\n"
        "Natural language (agent mode):\n"
        "  'Add a todo to study AWS tomorrow'\n"
        "  'Search my notes for jarvis budget'\n"
        "  'What time is it?'\n"
    )


def run_direct_commands(user_input: str, memory: List[Dict[str, Any]]) -> Optional[str]:
    """
    Keep your explicit commands working (fast path, no LLM).
    """
    u = user_input.strip()
    low = u.lower()

    if low == "help":
        return help_text()

    if low == "memory":
        return list_memory(memory)

    if low == "clear memory":
        return clear_memory(memory)

    if low == "upgrade memory":
        return upgrade_memory_embeddings(memory)

    if low.startswith("remember:"):
        fact = u[len("remember:"):].strip()
        return remember_fact(memory, fact)

    if low.startswith("forget:"):
        arg = u[len("forget:"):].strip()
        return forget_fact(memory, arg)

    return None


def run_direct_tool_commands(user_input: str, memory: List[Dict[str, Any]]) -> Optional[str]:
    """
    Direct tool commands (fast path, no LLM).
    """
    parts = shlex.split(user_input)
    if not parts:
        return None

    cmd = parts[0].lower()

    if cmd == "time":
        return tool_time()

    if cmd == "calc":
        expr = user_input[len("calc"):].strip()
        return tool_calc(expr)

    if cmd == "note":
        if len(parts) < 2:
            return "Usage: note <add|list|search> ..."
        sub = parts[1].lower()
        if sub == "add":
            text = user_input.split("add", 1)[1].strip() if "add" in user_input else ""
            return tool_note_add(text)
        if sub == "list":
            return tool_note_list()
        if sub == "search":
            q = user_input.split("search", 1)[1].strip() if "search" in user_input else ""
            return tool_note_search(q)
        return "Usage: note <add|list|search> ..."

    if cmd == "todo":
        if len(parts) < 2:
            return "Usage: todo <add|list|done|clear-done> ..."
        sub = parts[1].lower()
        if sub == "add":
            text = user_input.split("add", 1)[1].strip() if "add" in user_input else ""
            return tool_todo_add(text)
        if sub == "list":
            return tool_todo_list()
        if sub == "done":
            if len(parts) < 3:
                return "Usage: todo done <number>"
            return tool_todo_done(parts[2])
        if sub in ("clear-done", "cleardone"):
            return tool_todo_clear_done()
        return "Usage: todo <add|list|done|clear-done> ..."

    return None


def confirm(prompt: str) -> bool:
    ans = input(f"{prompt} (y/n): ").strip().lower()
    return ans in ("y", "yes")


def execute_tool_action(action: Dict[str, Any], memory: List[Dict[str, Any]]) -> str:
    """
    Executes a tool action dict.
    """
    tool = str(action.get("tool", "")).strip()
    args = action.get("args") or {}

    if tool not in TOOLS:
        return f"(Unknown tool: {tool})"

    meta = TOOLS[tool]
    if meta.get("danger"):
        if not confirm(f"Jarvis: This action can change/delete local data. Proceed with {tool}?"):
            return "Cancelled."

    # memory tools handled here (need access to memory list)
    if tool == "memory_list":
        return list_memory(memory)
    if tool == "memory_remember":
        text = str(args.get("text", "")).strip()
        return remember_fact(memory, text)
    if tool == "memory_forget":
        arg = str(args.get("arg", "")).strip()
        return forget_fact(memory, arg)
    if tool == "memory_clear":
        return clear_memory(memory)
    if tool == "memory_upgrade":
        return upgrade_memory_embeddings(memory)

    # normal tools
    fn = meta.get("fn")
    if not fn:
        return f"(Tool not implemented: {tool})"

    # validate args lightly
    spec = meta.get("args", {})
    try:
        if not spec:
            return fn()
        # pass only expected args
        kwargs = {k: str(args.get(k, "")).strip() for k in spec.keys()}
        return fn(**kwargs)
    except Exception as e:
        return f"(Tool error: {e})"


def main() -> None:
    memory = load_memory()
    history: List[Dict[str, str]] = []

    print("\nGood evening, Shawn. I am JARVIS. How may I assist you?\n")
    print("Type 'help' for commands.\n")

    while True:
        user_input = input("You: ").strip()

        if user_input.lower() == "exit":
            print("Jarvis: Goodbye, Shawn.")
            break

        if not user_input:
            print("Jarvis: Please say something.")
            continue

        # 1) Direct commands (no LLM)
        direct = run_direct_commands(user_input, memory)
        if direct is not None:
            print(f"\nJarvis: {direct}\n")
            continue

        # 2) Direct tool commands (no LLM)
        direct_tool = run_direct_tool_commands(user_input, memory)
        if direct_tool is not None:
            print(f"\nJarvis (tool): {direct_tool}\n")
            history.append({"role": "user", "content": user_input})
            history.append({"role": "assistant", "content": f"(tool) {direct_tool}"})
            history = history[-HISTORY_TURNS_TO_KEEP * 2 :]
            continue

        # 3) Agent mode: LLM decides tool vs chat
        try:
            action = decide_action(user_input, memory, history)
        except Exception as e:
            action = {"action": "chat"}
            history.append({"role": "assistant", "content": f"(Tool decision error: {e})"})

        if action.get("action") == "tool":
            tool_name = str(action.get("tool", "")).strip()
            tool_result = execute_tool_action(action, memory)

            if USE_LLM_TO_PHRASE_TOOL_RESULTS:
                reply = phrase_tool_result(user_input, tool_name, tool_result)
            else:
                reply = f"{tool_result}"

            print(f"\nJarvis: {reply}\n")

            history.append({"role": "user", "content": user_input})
            history.append({"role": "assistant", "content": f"(tool:{tool_name}) {tool_result}\n{reply}"})
            history = history[-HISTORY_TURNS_TO_KEEP * 2 :]
            continue

        # 4) Normal chat
        reply = generate_chat_response(user_input, memory, history)
        print(f"\nJarvis: {reply}\n")

        history.append({"role": "user", "content": user_input})
        history.append({"role": "assistant", "content": reply})
        history = history[-HISTORY_TURNS_TO_KEEP * 2 :]


if __name__ == "__main__":
    main()