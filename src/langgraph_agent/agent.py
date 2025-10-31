import os
import requests
from firecrawl import FirecrawlApp
from langchain.tools import tool
from langgraph.graph import StateGraph, END
from fastapi import FastAPI
from pydantic import BaseModel

# --- 1. Agent Tools ---

@tool("firecrawl_scraper")
def scrape_url_for_agent(url: str) -> str:
    """Scrape a single URL using the self-hosted Firecrawl API and return clean markdown content."""
    # Retrieve credentials from the environment
    api_url = os.getenv("FIRECRAWL_API_URL")
    api_key = os.getenv("FIRECRAWL_API_KEY")
    
    if not api_url or not api_key:
        return "Error: Firecrawl API configuration missing."

    # Initialize Firecrawl with the self-hosted URL
    app = FirecrawlApp(api_key=api_key, api_url=api_url)
    
    # Use the scrape endpoint
    try:
        scrape_result = app.scrape_url(url, {'onlyMainContent': True})
        return scrape_result.get('markdown', 'Content not found.')
    except Exception as e:
        return f"Scraping failed for {url}: {e}"

# --- 2. LangGraph State & Nodes ---

class AgentState(BaseModel):
    urls: list = []
    scraped_data: list = []
    react_ui_url: str = ""

def scrape_data_node(state: AgentState):
    print(f"Starting scrape for {len(state.urls)} URLs.")
    
    new_scraped_data = []
    for url in state.urls:
        content = scrape_url_for_agent.run(url)
        new_scraped_data.append({"url": url, "content": content[:500] + "..."}) # Truncate for brevity
    
    return {"scraped_data": new_scraped_data}

def send_to_ui_node(state: AgentState):
    """Send the final result to your React UI webhook."""
    print(f"Sending {len(state.scraped_data)} results to UI: {state.react_ui_url}")
    
    try:
        response = requests.post(
            state.react_ui_url, 
            json={"status": "completed", "results": state.scraped_data}
        )
        response.raise_for_status()
        print("Successfully sent data to UI.")
        return {}
    except Exception as e:
        print(f"Failed to send data to UI: {e}")
        return {}

# --- 3. Build the LangGraph ---

def build_graph():
    workflow = StateGraph(AgentState)
    
    workflow.add_node("scrape_data", scrape_data_node)
    workflow.add_node("send_to_ui", send_to_ui_node)
    
    workflow.set_entry_point("scrape_data")
    workflow.add_edge("scrape_data", "send_to_ui")
    workflow.add_edge("send_to_ui", END)
    
    return workflow.compile()

# --- 4. FastAPI Endpoint to start the Agent ---

app = FastAPI()
agent_graph = build_graph()

class ScrapeRequest(BaseModel):
    urls: list[str]
    react_ui_url: str # The external URL to send results back to

@app.post("/start_scrape")
def start_scrape_endpoint(request: ScrapeRequest):
    """API endpoint triggered by n8n to start the LangGraph workflow."""
    
    initial_state = {
        "urls": request.urls,
        "react_ui_url": request.react_ui_url
    }
    
    # Run the graph (this is synchronous, consider async/background tasks for production)
    final_state = agent_graph.invoke(initial_state)
    
    return {"status": "Agent workflow finished", "results_summary": f"Scraped {len(final_state.get('scraped_data', []))} pages."}

if __name__ == "__main__":
    # For local testing without Docker/uvicorn
    # final_state = agent_graph.invoke({"urls": ["http://example.com"], "react_ui_url": "http://example.com/webhook"})
    # print(final_state)
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)