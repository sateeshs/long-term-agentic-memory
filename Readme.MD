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

##### Check and create network

```
docker network ls
docker ps


docker network create shared_net
docker network create firecrawl_n8n_shared
```


##### Remove all
```
docker compose \
  -f firecrawl/docker-compose.yaml \
  -f src/docker-compose.yaml \
down --remove-orphans
```


#### Command

```
docker ps
docker logs -f ac03c5effcbc
docker inspect b6d3975169ff


http://localhost:5678/setup

http://localhost:5678/settings/usage

curl -X POST http://localhost:3002/api/v1/scrape   -H "Content-Type: application/json"   -d '{"url":"https://www.amazon.com"}'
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
