import os
from dotenv import load_dotenv
from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam

load_dotenv()  # Load environment variables from .env file

client = OpenAI()
MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

messages: list[ChatCompletionMessageParam] = [
    {"role": "system", "content": "You are a helpful support assistant."},
    {"role": "user", "content": "What is the status of ticket #4521?"},
]

response = client.chat.completions.create(
    model=MODEL,
    messages=messages,
    temperature=0,
)

reply = response.choices[0].message
print("Role     :", reply.role)
print("Content  :", reply.content)

print("\n---    Turn 2  ---")
messages.append(
    {"role": "assistant", "content": reply.content}
)

messages.append(
        {"role": "user", "content": "How do ticket priorities usually work?"}
)

response = client.chat.completions.create(
    model=MODEL,
    messages=messages,
    temperature=0,
)

reply = response.choices[0].message
print("Role     :", reply.role)
print("Content  :", reply.content)