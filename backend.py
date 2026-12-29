import os
import certifi
from dotenv import load_dotenv

load_dotenv()

os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

from typing import TypedDict, Annotated
import operator
import uuid

import psycopg
from psycopg.rows import dict_row

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.postgres import PostgresSaver
from langchain_core.messages import (
    AnyMessage,
    HumanMessage,
    AIMessage,
    SystemMessage,
    
)
from langchain_groq import ChatGroq
from tools.tavily_tool import tavily_search
from tools.flight_tool import search_flights

def get_database_url():
    database_url = os.getenv("DATABASE_URL")
    
    if not database_url:
        raise ValueError("DATABASE_URL is missing. Please add your Render PostgreSQL External Database URL to the .env file."
                         )
    
    if "sslmode=" not in database_url:
        seperator = "&" if "?" in database_url else "?"
        database_url = f"{database_url}{seperator}sslmode=require"
        
    return database_url

#url = get_database_url()
#print(url)

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY is missing. Please add your GROQ API key to the .env file.")

# ========================================
# LLM
# ========================================

llm = ChatGroq(
    model = "openai/gpt-oss-120b",
    api_key = GROQ_API_KEY,
)

class TravelState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]
    user_query: str
    flight_results: str
    hotel_results: str
    itinerary: str
    llm_calls: int
    
    
# ========================================
# Flight Agent
# ========================================

def flight_agent(state: TravelState):
    query = state["user_query"]
    flight_data = search_flights(query)
    
    return {
        "flight_results": flight_data,
        "messages": [
            AIMessage(content="Flight results fetched successfully.")
        ],
        "llm_calls": state.get("llm_calls", 0) + 1
    }
    
    
# ========================================
# Hotel Agent
# ========================================

def hotel_agent(state: TravelState):
    query = f"Best hotels for the trip: {state['user_query']}"
    hotel_results = tavily_search(query)
    
    return {
        "hotel_results": hotel_results,
        "messages": [
            AIMessage(content="Hotel results fetched successfully.")
        ],
        "llm_calls": state.get("llm_calls", 0) + 1
    }
    
# ========================================
# Itinerary Agent
# ========================================

def itinerary_agent(state: TravelState):
    prompt = f"""
You are a travel assistant. Based on the user's query, flight results, and hotel results.
Create a complete travel itinerary for the user. The itinerary should include:

User Query:
{state['user_query']}

Flight Results:
{state['flight_results']}

Hotel Results:
{state['hotel_results']}

Make the itinerary practical, detailed, budget_aware, and easy to follow. Include day-wise activities, travel tips, and any other relevant information.
Return the itinerary in a clear and organized format.
"""

    response = llm.invoke([
        SystemMessage(content="You are an expert travel planner."),
        HumanMessage(content=prompt)
    ])
    
    return {
        "itinerary": response.content,
        "messages": [
           response
        ],
        "llm_calls": state.get("llm_calls", 0) + 1
    }
    
    
# ========================================
# Final Response Agent
# ========================================

def final_agent(state: TravelState):
    flight_data = str(state.get("flight_results",""))[:4000]
    hotel_data = str(state.get("hotel_results",""))[:4000]
    itinerary_data = str(state.get("itinerary",""))[:4000]
    final_response = f"""
    Generate the final travel response for the user.
    
    User Request:
    {state['user_query']}
    
    Flights:
    {flight_data}
    
    Hotels:
    {hotel_data}
    
    Itinerary:
    {itinerary_data}
    
    Format the final response beautifully using these sections:
    
    1. Trip Summary
    2. Flight Information
    3. Hotel Recommendations
    4. Day-wise Itinerary
    5. Estimated Costs
    6. Final Tips and Recommendations
    
    Important:
    - Be clear and practical.
    - Mention that live flight API may not provide ticket prices if pricing is unavailable.
    - Keep the response useful for real travel planning.
    """
    
    response = llm.invoke([
        SystemMessage(content="You are a professional AI travel booking assistant."),
        HumanMessage(content=final_response)
    ])
    
    return {
        "messages": [response],
        "llm_calls": state.get("llm_calls", 0) + 1
    }
    
# ========================================
# Build Graph
# ========================================
    
graph = StateGraph(TravelState)
    
graph.add_node("flight_agent", flight_agent)
graph.add_node("hotel_agent", hotel_agent)      
graph.add_node("itinerary_agent", itinerary_agent)
graph.add_node("final_agent", final_agent)
    
    
graph.add_edge(START, "flight_agent")
graph.add_edge("flight_agent", "hotel_agent")
graph.add_edge("hotel_agent", "itinerary_agent")
graph.add_edge("itinerary_agent", "final_agent")
graph.add_edge("final_agent", END)
    
# ========================================
# PostgreSQL Checkpointer
# ========================================

DatabaseURL = get_database_url()

_conn = psycopg.connect(DatabaseURL,
                       autocommit=True,
                       row_factory=dict_row
                       )

checkpointer = PostgresSaver(_conn)
checkpointer.setup()

travel_graph = graph.compile(checkpointer=checkpointer)


# ========================================
# Function for FastAPI
# ========================================

def run_travel_agent(user_input: str, thread_id: str | None = None):
    if not thread_id:
        thread_id = f"user_{uuid.uuid4().hex}"
        
    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }
    
    result = travel_graph.invoke(
        {
            "messages": [
                HumanMessage(content=user_input)
            ],
            "user_query": user_input,
            "flight_results": "",
            "hotel_results": "",
            "itinerary": "",
            "llm_calls": 0
        },
        config=config
    )
    
    final_answer = result["messages"][-1].content
    
    return {
        "thread_id": thread_id,
        "final_answer": final_answer,
        "flight_results": result.get("flight_results", ""),
        "hotel_results": result.get("hotel_results", ""),
        "itinerary": result.get("itinerary", ""),
        "llm_calls": result.get("llm_calls", 0)
    }
    
    