# app.py
from workflows.main_graph import graph

if __name__ == "__main__":
    # Example customer message
    message = """
    I’ve reached out five times about incorrect billing and no one has helped.
    I’m frustrated and considering cancelling my service.
    """
    initial_state = {"document": message, "text": message}
    result = graph.invoke(initial_state)
    print("\n=== Final Result ===")
    print(result)

