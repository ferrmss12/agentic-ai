# Agent.py should run everything and return the results
import json
from config import client, MODEL, TEMPERATURE
from tools import TOOLS, TOOL_FUNCTIONS

def ask_model(messages):
    """Calling the model with Tools"""
    response = client.chat.completions.create(
        model=MODEL, messages=messages, tools=TOOLS, temperature=TEMPERATURE
    )
    return response.choices[0].message

MAX_STEPS = 8  # Limit iterations

def run_agent(messages):
    used_tools = set()  # Tools used by the model to understand whats happening
    last_url = None  # Track the read URL

    for step in range(1, MAX_STEPS + 1):
        msg = ask_model(messages)
        messages.append(msg)

        if not msg.tool_calls:
            # Quality control: Not responses without fetch
            if "fetch_page" not in used_tools:
                print(f"[step {step}] Answer blocked: no page was fetched")
                messages.append({
                    "role": "user",
                    "content": "You have not used fetch_page yet, so you cannot know the price. "
                               "Use fetch_page on one of the URLs from the search results first.",
                })
                continue  # otra vuelta al bucle
            return f"{msg.content}\n📎 Source: {last_url}"  

        for call in msg.tool_calls:
            name = call.function.name
            args = json.loads(call.function.arguments)
            print(f"[step {step}] 🔧 {name}({args})")
            result = TOOL_FUNCTIONS[name](**args)
            print(f"   ↳ {result[:300]}")
            used_tools.add(name)
            if name == "fetch_page":
                last_url = args["url"]   # 📎 apuntamos la fuente
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})

    return "⚠️ Reached max steps without finishing." 