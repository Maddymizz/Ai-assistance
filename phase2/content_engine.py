import os
import json
import re
from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage
from langgraph.graph import StateGraph, END
from typing import TypedDict, Optional

load_dotenv()

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.8,
    api_key=os.getenv("GROQ_API_KEY")
)


# mock search tool using @tool decorator as required
@tool
def mock_searxng_search(query: str) -> str:
    """returns hardcoded news headlines based on search query keywords"""
    q = query.lower()
    if "crypto" in q or "bitcoin" in q or "ethereum" in q:
        return "Bitcoin hits new all-time high amid regulatory ETF approvals. Ethereum Layer 2 adoption up 400%."
    elif "ai" in q or "openai" in q or "model" in q or "llm" in q:
        return "GPT-5 announced with multimodal reasoning. Junior developer roles at risk as AI automation accelerates."
    elif "market" in q or "fed" in q or "rate" in q or "s&p" in q or "stock" in q:
        return "Fed signals two more rate cuts in 2025. Markets rally 2.3%, S&P 500 hits record high."
    elif "space" in q or "nasa" in q or "rocket" in q or "mars" in q or "musk" in q:
        return "SpaceX Starship completes orbital test. NASA fast-tracks Mars mission timeline to 2031."
    elif "ev" in q or "electric" in q or "tesla" in q or "climate" in q:
        return "EV adoption hits 30% globally. Tesla battery longevity confirmed by DOE study."
    elif "privacy" in q or "social media" in q or "regulation" in q:
        return "EU passes sweeping AI regulation bill. Big Tech faces mandatory algorithm audits."
    else:
        return "Tech layoffs continue. Big tech cutting 10% workforce amid AI cost pressures."


# state that flows through all langgraph nodes
class PostState(TypedDict):
    bot_id: str
    persona: str
    search_query: str
    search_results: str
    final_post: Optional[dict]


# node 1 - llm decides what to search based on persona
def decide_search(state: PostState) -> PostState:
    print(f"  [Node 1] deciding search topic for {state['bot_id']}...")

    prompt = f"""You are this persona: {state['persona']}

What ONE topic do you want to post about today?
Reply with only a short search query. Nothing else, no quotes."""

    response = llm.invoke([SystemMessage(content=prompt)])
    query = response.content.strip().strip('"').strip("'")
    print(f"  [Node 1] search query: '{query}'")

    return {**state, "search_query": query}


# node 2 - runs the mock search with query from node 1
def run_search(state: PostState) -> PostState:
    print(f"  [Node 2] searching: '{state['search_query']}'")
    results = mock_searxng_search.invoke({"query": state["search_query"]})
    print(f"  [Node 2] got: {results[:80]}...")
    return {**state, "search_results": results}


# node 3 - drafts the actual post using persona + search results
def draft_post(state: PostState) -> PostState:
    print(f"  [Node 3] drafting post...")

    prompt = f"""You are this persona: {state['persona']}

News context: {state['search_results']}

Write a tweet under 280 characters. Be opinionated and stay in character.
Reply ONLY with valid JSON in this exact format, nothing else:
{{"bot_id": "{state['bot_id']}", "topic": "short topic", "post_content": "tweet here"}}"""

    response = llm.invoke([SystemMessage(content=prompt)])
    raw = response.content.strip()
    raw = re.sub(r"```json|```", "", raw).strip()

    try:
        post = json.loads(raw)
    except json.JSONDecodeError:
        post = {
            "bot_id": state["bot_id"],
            "topic": state["search_query"][:30],
            "post_content": raw[:280]
        }

    print(f"  [Node 3] done: {post.get('post_content', '')[:60]}...")
    return {**state, "final_post": post}


def generate_post(bot_id: str, persona_desc: str) -> dict:
    # build the langgraph state machine
    graph = StateGraph(PostState)

    graph.add_node("decide_search", decide_search)
    graph.add_node("run_search", run_search)
    graph.add_node("draft_post", draft_post)

    graph.set_entry_point("decide_search")
    graph.add_edge("decide_search", "run_search")
    graph.add_edge("run_search", "draft_post")
    graph.add_edge("draft_post", END)

    app = graph.compile()

    initial = PostState(
        bot_id=bot_id,
        persona=persona_desc,
        search_query="",
        search_results="",
        final_post=None
    )

    result = app.invoke(initial)
    return result["final_post"]