from langgraph.graph import StateGraph
import dspy, json
import networkx as nx
import matplotlib.pyplot as plt
from agents.summarize_agent import SummarizeAgent
from agents.analyze_agent import AnalyzeAgent
from agents.decision_agent import DecisionAgent
from utils.logger import log_event

# Configure DSPy backend
lm = dspy.LM("openai/gpt-4o-mini", api_key="YOUR_OPENAI_API_KEY")
dspy.configure(lm=lm)

graph = StateGraph()

summarizer = SummarizeAgent()
analyzer = AnalyzeAgent()
decider = DecisionAgent()

graph.add_node("summarize", summarizer.forward)
graph.add_node("analyze", analyzer.forward)
graph.add_node("decide", decider.forward)

graph.add_edge("summarize", "analyze")
graph.add_edge("analyze", "decide")

def escalate(state):
    log_event("System", "escalate", state)
    print("🚨 Escalating issue")
    return {"status": "escalated"}

def report(state):
    log_event("System", "report", state)
    print("✅ Report generated")
    return {"status": "ok"}

graph.add_node("escalate", escalate)
graph.add_node("report", report)
graph.add_conditional_edges("decide", lambda s: s["decision"], ["escalate", "report"])

graph.set_entry_point("summarize")
graph.set_finish_point(["escalate", "report"])

# Optional visualization
def visualize_workflow(filename="workflow_graph.png"):
    G = nx.DiGraph()
    for node, edges in graph.graph.items():
        for edge in edges:
            G.add_edge(node, edge)
    plt.figure(figsize=(7, 5))
    nx.draw_networkx(G, with_labels=True, node_color="lightblue", node_size=1800)
    plt.title("Agent Workflow")
    plt.savefig(filename)
    print(f"🗺️ Workflow graph saved to {filename}")

visualize_workflow()
