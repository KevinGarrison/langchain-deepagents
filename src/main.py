from deepagents.middleware import SubAgentMiddleware
from langchain.chat_models import init_chat_model
from deepagents import create_deep_agent
from tools.tool_websearch import WebSearchTool
from dotenv import load_dotenv

load_dotenv()

# System prompt to steer the agent to be an expert researcher
research_instructions = """You are an expert researcher. Your job is to conduct thorough research and then write a polished report.

You have access to an internet search tool as your primary means of gathering information.

## `internet_search`

Use this to run an internet search for a given query. You can specify the max number of results to return, the topic, and whether raw content should be included.
"""


def main():
    tools = [WebSearchTool().brave_search]

    agent = create_deep_agent(
    model=init_chat_model(model="gpt-4.1"),
    tools=tools,
    system_prompt=research_instructions
    )

    result = agent.invoke({"messages": [{"role": "user", "content": "What is langgraph?"}]})

    # Print the agent's response
    print(result["messages"][1])
    
    



if __name__ == "__main__":
    main()