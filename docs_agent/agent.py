# Agent.py should run everything and return the results
import json
import re
from config import client, MODEL, TEMPERATURE
from tools import TOOLS, TOOL_FUNCTIONS

READ_TOOLS = {"search_documents", "read_page"}

def ask_model(messages):
    """Calling the model with Tools"""
    response = client.chat.completions.create(
        model=MODEL, messages=messages, tools=TOOLS, temperature=TEMPERATURE
    )
    print(f"   (prompt tokens: {response.usage.prompt_tokens})")
    return response.choices[0].message

MAX_STEPS = 8  # Limit iterations

def run_agent(messages):
    used_tools = set()  # Tools used to understand whats happening
    seen_calls = set() # To not repeat the same search over again
    sources = set() # Pages read

    for step in range(1, MAX_STEPS + 1):
        msg = ask_model(messages)
        messages.append(msg)

        if not msg.tool_calls:
            if not used_tools & READ_TOOLS:   # Must have used a reading tool
                print(f"[step {step}] Answer blocked: no document was read")
                messages.append({"role": "user", "content":
                    "You have not searched or read any document yet. Use search_documents first"})
                continue
            n_searches = sum(1 for n, _ in seen_calls if n == "search_documents")
            if n_searches < 2:
                print(f"[step {step}] Answer blocked: only {n_searches} search")
                messages.append({"role": "user", "content":
                    "Before answering, search again with a different phrasing to cover other angles, "
                    "e.g. 'x depends on' or 'drawbacks of x'."})
                continue
            if not (msg.content or "").strip(): # In case the answer is empty
                print(f"[step {step}] Empty answer blocked")
                messages.append({"role": "user", "content":
                    "Your answer was empty. Answer the question using the search results above, "
                    "with citations. If the snippets are not enough, use read_page first."})
                continue
            return f"{msg.content}\n\n📎 Pages consulted: {', '.join(sorted(sources))}"

        for call in msg.tool_calls:
            name = call.function.name
            args = json.loads(call.function.arguments)
            print(f"[step {step}] 🔧 {name}({args})")
            key = (name, json.dumps(args, sort_keys=True))
            if key in seen_calls:
                result = ("You already made this exact call and got the same result. "
                          "Try different keywords, or use read_page on one of the pages found.")
            else:
                result = TOOL_FUNCTIONS[name](**args)
                seen_calls.add(key)
            print(f"   ↳ {result[:300]}")
            used_tools.add(name)
            if name == "read_page":
                sources.add(f"{args['filename']} p.{args['page']}")
            if name == "search_documents":
                for f, p in re.findall(r"\[(.+?\.pdf), p\.(\d+)\]", result):
                    sources.add(f"{f} p.{p}")
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})   

    return "⚠️ Reached max steps without finishing." 