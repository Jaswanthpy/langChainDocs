# Install dependencies
# pip install -U langchain langchain-openai

from langchain_openai import ChatOpenAI
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate

# Define a tool
@tool
def get_weather(city: str) -> str:
    """Get weather for a given city."""
    return f"It's always sunny in {city}!"

# Initialize ChatGPT model (OpenAI)
llm = ChatOpenAI(
    model="gpt-4o-mini",  # or gpt-4o / gpt-4.1
    temperature=0
)

# Prompt template
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant"),
    ("human", "{input}"),
    ("placeholder", "{agent_scratchpad}"),
])

# Create agent
agent = create_tool_calling_agent(
    llm=llm,
    tools=[get_weather],
    prompt=prompt,
)

# Agent executor
agent_executor = AgentExecutor(
    agent=agent,
    tools=[get_weather],
    verbose=True,
)

# Run the agent
response = agent_executor.invoke({
    "input": "what is the weather in sf"
})

print(response["output"])
