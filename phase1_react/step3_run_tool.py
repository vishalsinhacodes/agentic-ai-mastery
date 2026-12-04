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

EMPLOYEES = {
    "Rahul": "rahul@xyz.com",
    "Priya": "priya@xyz.com",
}

def get_employee_email(name: str) -> str:
    email = EMPLOYEES.get(name)
    if email is None:
        return json.dumps({"error": f"Employee {name} not found"})
    return json.dumps({"name": name, "email": email})

AVAILABLE_TOOLS = {
    "get_ticket_status": get_ticket_status,
    "get_employee_email": get_employee_email,
}
    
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
    },
    {
        "type": "function",
        "function": {
            "name": "get_employee_email",
            "description": "Get the email address of an employee by their name.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "Employee first name, e.g. Rahul",
                    }
                },
                "required": ["name"]
            },
        },
    },
]

# ---------- 3. Ask a question that needs the tool ----------
# messages: list[ChatCompletionMessageParam] = [
#     {"role": "system", "content": "You are a support assistant. Use tools to look up ticket data."},
#     {"role": "user", "content": "What is the status of ticket #4521?"},
# ]

messages: list[ChatCompletionMessageParam] = [
    {"role": "system", "content": "You are a support assistant. Use tools to look up ticket data."},
    {"role": "user", "content": "What is the email of the person assigned to ticket 4521?"},
]

response = client.chat.completions.create(
    model=MODEL,
    messages=messages,
    tools=tools,
    temperature=0,
)

reply = response.choices[0].message
# print("Content      :", reply.content)
# print("Tool calls   :", reply.tool_calls)

# if reply.tool_calls:
#     for call in reply.tool_calls:
#         if call.type != "function":
#             continue    # skip non-function tool calls
        
#         print("\n   id      :", call.id)
#         print(" name        :", call.function.name)
#         print(" arguments   :", call.function.arguments, type(call.function.arguments))

if reply.tool_calls:
    # ---- 1. Record the assistant's tool request in history ----
    messages.append(
        {
            "role": "assistant",
            "content": reply.content,
            "tool_calls": [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.function.name,
                        "arguments": call.function.arguments,
                    },
                }
                for call in reply.tool_calls
                if call.type == "function"
            ],
        }
    )
    
    # ---- 2. Run each tool and append its result ----
    for call in reply.tool_calls:
        if call.type != "function":
            continue
        
        name = call.function.name
        args = json.loads(call.function.arguments)      # str -> dict
        
        print(f"Running {name} with {args}")
        func = AVAILABLE_TOOLS[name]
        result = func(**args)       # get_ticket_status(ticket_id=4521)
        print(f"    result: {result}")
        
        messages.append(
            {
                "role": "tool",
                "tool_call_id": call.id,        # must match the request id
                "content": result,
            }
        )
        
        
    # for i, m in enumerate(messages):
    #     print(i, m)
            
    # ---- 3. Ask the model again, now with the tool results ----
    final_response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        tools=tools,
        temperature=0,
    )
    print("\n Final answer:\n", final_response.choices[0].message.content)
    
else:
    print(" Direct answer:\n", reply.content)