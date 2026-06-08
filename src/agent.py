import os
import json
from typing import TypedDict, List, Dict

from dotenv import load_dotenv
from langgraph.graph import StateGraph, END
from langchain_google_genai import ChatGoogleGenerativeAI

#from src.rag import retrieve_context
#from src.tools import predict_purchase, dataset_stats
#from rag import retrieve_context
#from tools import predict_purchase, dataset_stats
#from src.rag import retrieve_context
#from src.tools import predict_purchase, dataset_stats
try:
    from src.rag import retrieve_context
    from src.tools import predict_purchase, dataset_stats
except ImportError:
    from rag import retrieve_context
    from tools import predict_purchase, dataset_stats

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0
)


class AgentState(TypedDict):
    message: str
    session_id: str
    history: List[Dict[str, str]]
    route: str
    tool_output: str
    response: str


memory_store = {}


def router_node(state: AgentState):
    message = state["message"]
    history = state.get("history", [])

    prompt = f"""
You are a routing agent for an e-commerce assistant.

You have three tools:

1. retrieval_tool:
Use this when the user asks conceptual or factual questions about e-commerce,
online shopping, bounce rate, conversion rate, customer retention, recommender systems,
customer experience, or consumer behaviour.

2. prediction_tool:
Use this when the user asks for a prediction about whether a website visitor will purchase,
or provides visitor/session features such as Administrative, ProductRelated, BounceRates,
ExitRates, PageValues, Month, VisitorType, Weekend.

3. stats_tool:
Use this when the user asks for dataset statistics such as average, mean, median,
standard deviation, minimum or maximum of a dataset column.

Conversation history:
{history}

User message:
{message}

Respond with only one word:
retrieval
prediction
stats
"""

    decision = llm.invoke(prompt).content.strip().lower()

    if "prediction" in decision:
        route = "prediction"
    elif "stats" in decision:
        route = "stats"
    else:
        route = "retrieval"

    return {"route": route}


def retrieval_node(state: AgentState):
    message = state["message"]

    context = retrieve_context(message, k=5)

    prompt = f"""
You are an e-commerce domain assistant.

Answer the user's question using only the retrieved context below.
If the context is not enough, say that the available documents do not contain enough information.

Retrieved context:
{context}

User question:
{message}

Give a clear and concise answer.
"""

    response = llm.invoke(prompt).content

    return {
        "tool_output": context,
        "response": response
    }


def prediction_node(state: AgentState):
    message = state["message"]

    prompt = f"""
Extract the visitor/session features from the user message and return ONLY valid JSON.

Required fields:
Administrative, Administrative_Duration, Informational, Informational_Duration,
ProductRelated, ProductRelated_Duration, BounceRates, ExitRates, PageValues,
SpecialDay, Month, OperatingSystems, Browser, Region, TrafficType, VisitorType, Weekend.

If a value is missing, use a reasonable default:
Administrative=0
Administrative_Duration=0
Informational=0
Informational_Duration=0
ProductRelated=1
ProductRelated_Duration=0
BounceRates=0
ExitRates=0
PageValues=0
SpecialDay=0
Month="May"
OperatingSystems=2
Browser=2
Region=1
TrafficType=1
VisitorType="Returning_Visitor"
Weekend=false

User message:
{message}
"""

    json_input = llm.invoke(prompt).content.strip()
    json_input = json_input.replace("```json", "").replace("```", "").strip()

    prediction_result = predict_purchase(json_input)

    final_prompt = f"""
The HW1 model produced this prediction:

{prediction_result}

Explain it to the user in natural language.
Mention that the result comes from the trained HW1 Random Forest model.
"""

    response = llm.invoke(final_prompt).content

    return {
        "tool_output": prediction_result,
        "response": response
    }


def stats_node(state: AgentState):
    message = state["message"]

    prompt = f"""
Extract the dataset column name from the user message.
Return ONLY the column name, with exact capitalization if possible.

Available columns include:
Administrative, Administrative_Duration, Informational, Informational_Duration,
ProductRelated, ProductRelated_Duration, BounceRates, ExitRates, PageValues,
SpecialDay, Month, OperatingSystems, Browser, Region, TrafficType, VisitorType,
Weekend, Revenue.

User message:
{message}
"""

    column_name = llm.invoke(prompt).content.strip()
    column_name = column_name.replace("`", "").replace('"', "").replace("'", "").strip()

    stats_result = dataset_stats(column_name)

    final_prompt = f"""
The dataset statistics tool returned:

{stats_result}

Explain this result clearly to the user.
"""

    response = llm.invoke(final_prompt).content

    return {
        "tool_output": stats_result,
        "response": response
    }


def route_decision(state: AgentState):
    if state["route"] == "prediction":
        return "prediction"
    if state["route"] == "stats":
        return "stats"
    return "retrieval"


graph = StateGraph(AgentState)

graph.add_node("router", router_node)
graph.add_node("retrieval", retrieval_node)
graph.add_node("prediction", prediction_node)
graph.add_node("stats", stats_node)

graph.set_entry_point("router")

graph.add_conditional_edges(
    "router",
    route_decision,
    {
        "retrieval": "retrieval",
        "prediction": "prediction",
        "stats": "stats"
    }
)

graph.add_edge("retrieval", END)
graph.add_edge("prediction", END)
graph.add_edge("stats", END)

agent_app = graph.compile()


def chat_with_agent(message: str, session_id: str = "default"):
    history = memory_store.get(session_id, [])

    state = {
        "message": message,
        "session_id": session_id,
        "history": history,
        "route": "",
        "tool_output": "",
        "response": ""
    }

    result = agent_app.invoke(state)

    history.append({"user": message})
    history.append({"assistant": result["response"]})
    memory_store[session_id] = history

    return result["response"]


if __name__ == "__main__":
    print(chat_with_agent(
        "What is bounce rate?",
        session_id="test"
    ))

    print(chat_with_agent(
        "What is the average PageValues in the dataset?",
        session_id="test"
    ))

    print(chat_with_agent(
        "Predict if this visitor will purchase: Administrative 2, ProductRelated 15, ProductRelated_Duration 500, BounceRates 0.02, ExitRates 0.04, PageValues 5, Month May, VisitorType Returning_Visitor, Weekend false.",
        session_id="test"
    ))