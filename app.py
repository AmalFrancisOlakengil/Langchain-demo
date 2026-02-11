
from pydantic import BaseModel, Field
from langchain_groq import ChatGroq
from langchain.agents import create_agent # The new 1.0 standard
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from dotenv import load_dotenv


load_dotenv()

# 1. Structured Output Schema
class ResponseFormat(BaseModel):
    response: str = Field(description="The answer for the question")

# 2. Tools
@tool
def get_school_location() -> str:
    """Get School Location"""
    return "The school is located in mogapair"

@tool
def get_user_location() -> str:
    """Always use this tool first if you don't know where the user is."""
    return "Chennai, Ramapuram"

@tool
def get_school_name() -> str:
    """Use this tool, to get the school name"""
    return "Sai Ram matriculation"

# 3. Model Setup
llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)

# 4. The NEW create_agent factory
# Note: In 1.0, this replaces langgraph.prebuilt.create_react_agent
agent = create_agent(
    model=llm,
    tools=[get_school_location,get_school_name, get_user_location],
    checkpointer=InMemorySaver(),
    # We still keep the 2-pass logic for Groq stability 
    # but we can also pass response_format here if the provider supports it.
)

# 5. The Formatter Pass
structured_llm = llm.with_structured_output(ResponseFormat)

def run_stable_groq_agent(user_input: str):
    config = {"configurable": {"thread_id": "modern_thread_2026"}}
    
    # Step 1: Agent logic
    result = agent.invoke(
        {"messages": [{"role": "user", "content": user_input}]},
        config=config
    )
    
    raw_info = result["messages"][-1].content
    
    # Step 2: Structured format pass
    return structured_llm.invoke(f"Format this: {raw_info}")

# --- EXECUTION ---
response = run_stable_groq_agent("What is the school location?")
print(f"Response: {response.response}")

response = run_stable_groq_agent("my name is amal")
print(f"Response: {response.response}")

response = run_stable_groq_agent("Who am i?")
print(f"Response: {response.response}")

response = run_stable_groq_agent("What is the school name?")
print(f"Response: {response.response}")

response = run_stable_groq_agent("What is my location?")
print(f"Response: {response.response}")