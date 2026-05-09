import os
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain.agents import AgentExecutor
from langchain.agents.react.agent import create_react_agent
from langchain.tools import Tool
from langchain import hub

from tavily import TavilyClient

load_dotenv()

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0,
    api_key=os.getenv("GROQ_API_KEY")
)

# =========================================================
# Search Tool
# =========================================================

tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

def search_fn(query: str):
    """
    Search the web.
    """
    results = tavily.search(query=query, max_results=5)

    formatted = []

    for r in results["results"]:
        formatted.append(
            f"""
Title: {r['title']}
URL: {r['url']}
Content: {r['content']}
"""
        )

    return "\n".join(formatted)

# =========================================================
# Scraping Tool
# =========================================================

def scrape_fn(url: str):
    """
    Scrape webpage text content.
    """

    headers = {
        "User-Agent": "Mozilla/5.0"
    }

    response = requests.get(url, headers=headers)

    soup = BeautifulSoup(response.text, "html.parser")

    # remove scripts/styles
    for tag in soup(["script", "style"]):
        tag.decompose()

    text = soup.get_text(separator="\n")

    return text[:15000]

# =========================================================
# Tools
# =========================================================

tools = [
    Tool(
        name="web_search",
        func=search_fn,
        description="Search the web for current information"
    ),

    Tool(
        name="scrape_page",
        func=scrape_fn,
        description="Scrape and extract text content from a webpage URL"
    )
]

# =========================================================
# Prompt
# =========================================================

# agent behavior
# reasoning format
# tool usage format
# thinking style
prompt = hub.pull("hwchase17/react")

# =========================================================
# Agent
# =========================================================

agent = create_react_agent(
    llm=llm,
    tools=tools,
    prompt=prompt
)

# =========================================================
# Executor
# =========================================================

executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,
    max_iterations=10
)

# =========================================================
# Run
# =========================================================

result = executor.invoke({
    "input": "Get Anurag Ranjan from IIT KGP details"
})

print("\n========================")
print(result["output"])