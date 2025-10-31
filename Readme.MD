#### Build longterm Agentic memory

```
docker compose up --build -d
## In case of error
docker compose down --remove-orphans
docker compose up build --no-cache playwright-service
docker compose --verbose build
```
```
cd src
docker compose down -v
docker compose build --no-cache
docker compose up
```

##### 🧹 Tip: If you moved folders, clean old cache
```
docker builder prune -af
docker compose down -v

```
```
docker compose \
  -f firecrawl/docker-compose.yaml \
  -f src/docker-compose.yaml \
  up --build

```
my_agent_app/
├── app.py
├── agents/
│   ├── summarize_agent.py
│   ├── analyze_agent.py
│   └── decision_agent.py
├── workflows/
│   └── main_graph.py
├── utils/
│   └── logger.py
└── server.py        👈 new FastAPI dashboard

- Then open http://localhost:8000

summarize → analyze → decide
                 ↘︎      ↙︎
              report  escalate
https://www.youtube.com/watch?v=fNRLeu-dd9M
https://www.youtube.com/watch?v=I9ZtkgYZnOw
- litellm
    - Give different models in a string
