import argparse
from asyncio import subprocess
import os
import sys
import json

from openai import OpenAI

API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = os.getenv("OPENROUTER_BASE_URL", default="https://openrouter.ai/api/v1")

read_file = {
  "type": "function",
  "function": {
    "name": "Read",
    "description": "Read and return the contents of a file",
    "parameters": {
      "type": "object",
      "properties": {
        "file_path": {
          "type": "string",
          "description": "The path to the file to read"
        }
      },
      "required": ["file_path"]
    }
  }
}

write_file = {
  "type": "function",
  "function": {
    "name": "Write",
    "description": "Write content to a file",
    "parameters": {
      "type": "object",
      "required": ["file_path", "content"],
      "properties": {
        "file_path": {
          "type": "string",
          "description": "The path of the file to write to"
        },
        "content": {
          "type": "string",
          "description": "The content to write to the file"
        }
      }
    }
  }
}

bash_tool = {
  "type": "function",
  "function": {
    "name": "Bash",
    "description": "Execute a shell command",
    "parameters": {
      "type": "object",
      "required": ["command"],
      "properties": {
        "command": {
          "type": "string",
          "description": "The command to execute"
        }
      }
    }
  }
}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("-p", required=True)
    args = p.parse_args()

    if not API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

    messages=[{"role": "user", "content": args.p}]

    while True:
        chat = client.chat.completions.create(
            model="anthropic/claude-haiku-4.5",
            messages=messages,
            tools = [read_file, write_file, bash_tool]
        )

        if not chat.choices or len(chat.choices) == 0:
            raise RuntimeError("no choices in response")

        messages.append({
            "role": "assistant", 
            "content": chat.choices[0].message.content, 
            "tool_calls": chat.choices[0].message.tool_calls if chat.choices[0].message.tool_calls else None
        })

        # You can use print statements as follows for debugging, they'll be visible when running tests.
        print("Logs from your program will appear here!", file=sys.stderr)

        if not chat.choices[0].message.tool_calls:
            print(chat.choices[0].message.content)
            break
        else:
            for tool_call in chat.choices[0].message.tool_calls:
                if tool_call.function.name == "Read":
                    arguments = tool_call.function.arguments
                    j = json.loads(arguments) 
                    file_path = j["file_path"]
                    with open(file_path, "r") as f:
                        file_contents = f.read()
                    messages.append({   
                        "role": "tool", 
                        "tool_call_id": tool_call.id, 
                        "content": file_contents
                    })
                elif tool_call.function.name == "Write":
                    arguments = tool_call.function.arguments
                    j = json.loads(arguments) 
                    file_path = j["file_path"]
                    content = j["content"]
                    with open(file_path, "w") as f:
                        f.write(content)
                    messages.append({   
                        "role": "tool", 
                        "tool_call_id": tool_call.id, 
                        "content": f"Wrote to {file_path}"
                    })
                elif tool_call.function.name == "Bash":
                    arguments = tool_call.function.arguments
                    j = json.loads(arguments) 
                    command = j["command"]
                    result = subprocess.run(command, shell=True, capture_output=True, text=True)
                    messages.append({   
                        "role": "tool", 
                        "tool_call_id": tool_call.id, 
                        "content": result.stdout + result.stderr
                    })
                else:
                    raise RuntimeError(f"Unknown tool {tool_call.function.name}")

        if chat.choices[0].finish_reason == "stop":
            break

if __name__ == "__main__":
    main()
