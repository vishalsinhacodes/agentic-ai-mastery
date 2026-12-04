import os
import json
from dotenv import load_dotenv
from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam, ChatCompletionToolParam

load_dotenv()

client = OpenAI()
MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

# ---------- 1. The real Python function (fake database for now) ----------
TICKETS = {
    4521: {"status": "open", "priority": "high", "assignee": "Rahul"},
    4522: {"status": "closed", "priority": "low", "assignee": "Priya"},
}

def get_ticket_status(ticket_id: int) -> str:
    ticket = TICKETS.get(ticket_id)
    if ticket is None:
        return json.dumps({"error": f"Ticket {ticket_id} not found"})
    return json.dumps(ticket)
    
# ---------- 2. The description the MODEL sees ----------
tools: list[ChatCompletionToolParam] = [
    {
        "type": "function",
        "function": {
            "name": "get_ticket_status",
            "description": "Get the current status, priority and assignee of a support ticket by its ID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ticket_id": {
                        "type": "integer",
                        "description": "The numeric ticket ID, e.g. 4521",
                    }
                },
                "required": ["ticket_id"],
            },
        },
    }
]

# ---------- 3. Ask a question that needs the tool ----------
# messages: list[ChatCompletionMessageParam] = [
#     {"role": "system", "content": "You are a support assistant. Use tools to look up ticket data."},
#     {"role": "user", "content": "What is the status of ticket #4521?"},
# ]

messages: list[ChatCompletionMessageParam] = [
    {"role": "system", "content": "You are a support assistant. Use tools to look up ticket data."},
    {"role": "user", "content": "compare tickets 4521 and 4522"},
]

response = client.chat.completions.create(
    model=MODEL,
    messages=messages,
    tools=tools,
    temperature=0,
)

reply = response.choices[0].message
print("Content      :", reply.content)
print("Tool calls   :", reply.tool_calls)

if reply.tool_calls:
    for call in reply.tool_calls:
        if call.type != "function":
            continue    # skip non-function tool calls
        
        print("\n   id      :", call.id)
        print(" name        :", call.function.name)
        print(" arguments   :", call.function.arguments, type(call.function.arguments))