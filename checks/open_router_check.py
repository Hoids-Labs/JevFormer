# import os

# import requests
# from dotenv import load_dotenv

# load_dotenv()

# api_key = os.getenv("OPENROUTER_KEY")
# if not api_key:
#     raise SystemExit("OPENROUTER_KEY not found in .env")

# resp = requests.get(
#     "https://openrouter.ai/api/v1/key",
#     headers={"Authorization": f"Bearer {api_key}"},
# )
# resp.raise_for_status()

# data = resp.json()["data"]["free_model_daily_requests"]
# print(f"Used:      {data['used']}")
# print(f"Limit:     {data['limit']}")
# print(f"Remaining: {data['remaining']}")

import json
import os

import requests
from dotenv import load_dotenv

load_dotenv()
resp = requests.get(
    "https://openrouter.ai/api/v1/key",
    headers={"Authorization": f"Bearer {os.getenv('OPENROUTER_KEY')}"},
)
print(json.dumps(resp.json(), indent=2))
