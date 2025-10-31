import logging, json, datetime, os

LOG_FILE = "workflow_trace.jsonl"

def setup_logger():
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    if os.path.exists(LOG_FILE):
        os.remove(LOG_FILE)
    return logging.getLogger("agent_logger")

logger = setup_logger()

def log_event(agent_name, step, data):
    entry = {
        "time": datetime.datetime.utcnow().isoformat(),
        "agent": agent_name,
        "step": step,
        "data": data,
    }
    logger.info(f"{agent_name}: {step} -> {data}")
    with open(LOG_FILE, "a") as f:
        f.write(json.dumps(entry) + "\n")
