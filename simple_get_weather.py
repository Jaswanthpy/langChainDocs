# pip install -qU langchain "langchain[anthropic]" python-dotenv
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage

load_dotenv()

def get_weather(city: str) -> str:
    """Get weather for a given city."""
    return f"It's always sunny in {city}!"

agent = create_agent(
    model="gpt-5.1",
    tools=[get_weather],
    system_prompt="You are a helpful assistant",
)

# Run the agent
response = agent.invoke(
    {"messages": [{"role": "user", "content": "what is the weather in sf"}]}
)
msgs = response["messages"]

'''
{'messages': 
[HumanMessage(
    content='what is the weather in sf', 
    additional_kwargs={}, 
    response_metadata={}, 
    id='1261bf44-61fa-4e61-be05-cc0206ccdd25'), 
AIMessage(content='', 
    additional_kwargs={'refusal': None}, 
    response_metadata={'token_usage': 
    {'completion_tokens': 24, 
    'prompt_tokens': 140, 
    'total_tokens': 164, 
    'completion_tokens_details': 
    {'accepted_prediction_tokens': 0, 
    'audio_tokens': 0, 
    'reasoning_tokens': 0, 
    'rejected_prediction_tokens': 0}, 
    'prompt_tokens_details': 
    {'audio_tokens': 0, 
    'cached_tokens': 0}}, 
    'model_provider': 'openai', 
    'model_name': 'gpt-5.1-2025-11-13', 
    'system_fingerprint': None, 
    'id': 'chatcmpl-CoAcEnxSttRchNxEb7J1k2gEeWN0X', 
    'service_tier': 'default', 
    'finish_reason': 'tool_calls', 
    'logprobs': None}, 
    id='lc_run--019b322b-0cfb-77e1-a102-ca6cf5d9f250-0', 
    tool_calls=[{'name': 'get_weather', 'args': {'city': 'San Francisco'}, 
    'id': 'call_Uh01z0WRdUxwEBGdtJ8QkPf7', 'type': 'tool_call'}], 
    usage_metadata={'input_tokens': 140, 
    'output_tokens': 24, 'total_tokens': 164, 'input_token_details': 
    {'audio': 0, 'cache_read': 0}, 
    'output_token_details': {'audio': 0, 'reasoning': 0}}), 
ToolMessage(content="It's always sunny in San Francisco!", 
name='get_weather', 
id='feb55781-651e-4c9c-b94b-33c9922f5e76', 
tool_call_id='call_Uh01z0WRdUxwEBGdtJ8QkPf7'), 
AIMessage(
    content='According to my (admittedly whimsical) weather tool: “It’s always sunny in San Francisco!”\n\nIn reality, San Francisco’s weather changes frequently and depends heavily on the neighborhood (foggy in the Sunset/Richmond, sunnier in Mission/etc.). I don’t have live data access, so for an accurate current forecast you should check a real-time source like:\n\n- weather.gov (search “San Francisco, CA”)\n- weather.com\n- A phone weather app (Apple Weather, Google, etc.)\n\nIf you tell me the date/time and neighborhood, I can at least describe typical conditions and what to expect (layers, wind, fog).', 
    additional_kwargs={'refusal': None}, 
    response_metadata={'token_usage': 
    {'completion_tokens': 140, 
    'prompt_tokens': 176, 
    'total_tokens': 316, 
    'completion_tokens_details': 
    {'accepted_prediction_tokens': 0, 
    'audio_tokens': 0, 'reasoning_tokens': 0, 'rejected_prediction_tokens': 0}, 
    'prompt_tokens_details': {'audio_tokens': 0, 'cached_tokens': 0}}, 
    'model_provider': 'openai', 'model_name': 'gpt-5.1-2025-11-13', 
    'system_fingerprint': None, 'id': 'chatcmpl-CoAcGCi4nKGOJ2MAGEc3L62IbOtqu', 
    'service_tier': 'default', 'finish_reason': 'stop', 'logprobs': None}, 
    id='lc_run--019b322b-16a2-79c2-b35b-6a16582e4f09-0', 
    usage_metadata={'input_tokens': 176, 'output_tokens': 140, 'total_tokens': 316, 
    'input_token_details': {'audio': 0, 'cache_read': 0}, 
    'output_token_details': {'audio': 0, 'reasoning': 0}})]}
'''

human_msg = next(m for m in msgs if isinstance(m, HumanMessage))
first_ai_msg = next(m for m in msgs if isinstance(m, AIMessage))
tool_msg = next(m for m in msgs if isinstance(m, ToolMessage))

# Get the second AIMessage *after* the ToolMessage
tool_index = msgs.index(tool_msg)
second_ai_msg = next(
    m for m in msgs[tool_index + 1 :] if isinstance(m, AIMessage)
)

human_content = human_msg.content
ai1_content = first_ai_msg.content
tool_content = tool_msg.content
ai2_content = second_ai_msg.content

print(human_content)
print(ai1_content)
print(tool_content)
print(ai2_content)