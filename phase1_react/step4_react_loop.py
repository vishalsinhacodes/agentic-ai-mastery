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

SYSTEM_PROMPT = (
    "You are a support assistant. Use tools to look up ticket and employee data. "
    "Never guess data - always use a tool if you need information."
)

def run_tool(name: str, arguments: str) -> str:
    """Run one tool safely. Always returns a string for the model."""
    func = AVAILABLE_TOOLS.get(name)
    if func is None:
        return json.dumps({"error": f"Unknown tool: {name}"})
    try:
        args = json.loads(arguments)
        return func(**args)
    except Exception as e:
        return json.dumps({"error": f"{type(e).__name__}: {e}"})
    
def run_agent(question: str, max_iterations: int = 5) -> str:
    messages: list[ChatCompletionMessageParam] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question}
    ]
    
    for iteration in range(1, max_iterations + 1):
        print(f"\n--- Iteration {iteration} ---")
        
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=tools,
            temperature=0,
        )
        reply = response.choices[0].message
        
        # --- EXIT: no tool requested -> this is the final answer ---
        if not reply.tool_calls:
            print("Model gave final answer")
            return reply.content or ""
        
        # --- CONTINUE: model wants tools ---
        function_calls = [c for c in reply.tool_calls if c.type == "function"]
        
        messages.append(
            {
                "role": "assistant",
                "content": reply.content,
                "tool_calls": [
                    {
                        "id": c.id,
                        "type": "function",
                        "function": {
                            "name": c.function.name,
                            "arguments": c.function.arguments,
                        },
                    }
                    for c in function_calls
                ],
            }
        )
        
        for call in function_calls:
            print(f"{call.function.name}({call.function.arguments})")
            result = run_tool(call.function.name, call.function.arguments)
            print(f"    {result}")
            messages.append(
                {"role": "tool", "tool_call_id": call.id, "content": result}
            )
    # ---- SAFETY NET: loop ended without a final answer ----
    return "Stopped: reached max iterations without a final answer."

# if __name__ == "__main__":
#     # answer = run_agent("What is the email of the person assigned to ticket 4521?")
#     # answer = run_agent("Hi, how are you?")
#     # answer = run_agent("What's the status of ticket 9999?")
#     answer = run_agent("Give me the emails of the assignees of tickets 4521 and 4522")
#     # answer = run_agent("What is the email of the person assigned to ticket 4521?")
#     # answer = run_agent("What is the email of the person assigned to ticket 4521?")
#     print("\n Final answer:\n", answer)

if __name__ == "__main__":
    questions = [
        "Hi, how are you?",
        "What's the status of ticket 9999?",
        "Give me the emails of the assignees of tickets 4521 and 4522",
    ]
    for q in questions:
        print("\n" + "=" * 60)
        print("❓", q)
        print("✅", run_agent(q))

    print("\n" + "=" * 60)
    print("❓ (max_iterations=1)", questions[2])
    print("✅", run_agent(questions[2], max_iterations=1))