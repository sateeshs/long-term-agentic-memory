from fastapi import FastAPI, WebSocket
from fastapi.responses import HTMLResponse
from workflows.main_graph import graph
import json, asyncio

app = FastAPI(title="Agent Workflow Dashboard")

# --- simple HTML dashboard ---
html = """
<!DOCTYPE html>
<html>
<head>
  <title>Agent Dashboard</title>
  <style>
    body { font-family: sans-serif; background:#0d1117; color:#f0f6fc; }
    pre { background:#161b22; padding:10px; border-radius:8px; }
  </style>
</head>
<body>
  <h2>🧠 Agent Workflow Stream</h2>
  <pre id="log"></pre>
  <script>
    const log = document.getElementById('log');
    const ws = new WebSocket(`ws://${location.host}/ws`);
    ws.onmessage = (event) => {
      const msg = JSON.parse(event.data);
      log.textContent += `[${msg.agent}] ${msg.step} → ${JSON.stringify(msg.data)}\\n`;
      log.scrollTop = log.scrollHeight;
    };
  </script>
</body>
</html>
"""

@app.get("/")
async def root():
    return HTMLResponse(html)

# --- WebSocket to stream agent events ---
@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    queue = asyncio.Queue()

    # Patch log_event to forward to WebSocket
    from utils.logger import log_event as base_log
    def live_log(agent, step, data):
        base_log(agent, step, data)
        asyncio.create_task(queue.put({"agent": agent, "step": step, "data": data}))

    # Monkey-patch logger in agents dynamically
    import agents.summarize_agent as sa, agents.analyze_agent as aa, agents.decision_agent as da
    sa.log_event = live_log
    aa.log_event = live_log
    da.log_event = live_log

    # Run the workflow asynchronously
    async def run_workflow():
        initial = {"document": "Customer very upset about repeated billing errors."}
        result = graph.invoke(initial)
        await queue.put({"agent": "System", "step": "done", "data": result})

    asyncio.create_task(run_workflow())

    # Stream log updates to client
    while True:
        msg = await queue.get()
        await ws.send_text(json.dumps(msg))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
