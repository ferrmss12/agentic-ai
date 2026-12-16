from config import SYSTEM_PROMPT
from agent import run_agent

messages = [{"role": "system", "content": SYSTEM_PROMPT},
           {"role": "user", "content": "Which use does CanSig have in the treatment of cancer?"},]

print(run_agent(messages))

# Note: We want the model to not made prices up, so the first response without tools is relevant
# Install web scrappers: uv pip install requests beatifulsoup4

