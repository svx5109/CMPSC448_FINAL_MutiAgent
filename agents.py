import os
import time
from collections.abc import Iterable
from openai import OpenAI
from openai.types.responses import ToolParam
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(api_key = os.getenv("OPENAI_API_KEY"))

# A GPT-6 Luna agent
class Agent:
    # Initializes an agent with a name and a system prompt
    def __init__(self, name: str, system_prompt: str, tools: Iterable[ToolParam]):
        self.name = name
        self.system_prompt = system_prompt
        self.model = "gpt-6-luna"
        self.tools = tools

    # Agent is given a task and returns a response
    def run(self, task: str):
        print(f"\n{self.name} is working...")

        response = client.responses.create(
            model=self.model,
            instructions=self.system_prompt,
            input=task,
            tools=self.tools,
        )

        return response.output_text