# Use a Python base image with necessary scraping dependencies (like Chrome/Playwright dependencies)
FROM python:3.11-slim

WORKDIR /app

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy your LangGraph code
COPY agent.py .

# Command to run your agent (e.g., if you use a FastAPI endpoint)
CMD ["uvicorn", "agent:app", "--host", "0.0.0.0", "--port", "8000"]