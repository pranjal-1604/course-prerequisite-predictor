import os
from fastmcp import FastMCP
from langchain_neo4j import Neo4jGraph
from langchain_groq import ChatGroq
from langchain_neo4j import GraphCypherQAChain
from dotenv import load_dotenv

load_dotenv()

# 1. Initialize the MCP Server
mcp = FastMCP("CourseRoadmapServer")

# 2. Setup the Graph and LLM (same as before)
graph = Neo4jGraph(
    url=os.getenv("NEO4J_URI"),
    username=os.getenv("NEO4J_USERNAME"),
    password=os.getenv("NEO4J_PASSWORD")
)
llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)

# Create the internal chain for reasoning
chain = GraphCypherQAChain.from_llm(
    llm=llm, 
    graph=graph, 
    allow_dangerous_requests=True
)

# 3. Define the MCP Tool
@mcp.tool()
def get_learning_roadmap(course_goal: str) -> str:
    """
    Retrieves the full prerequisite path for a given course.
    """
    # Clean the input to remove any formatting hallucinations
    search_term = course_goal.split(":")[0].strip()
    
    # We use a strict instruction that forbids exact matching {id: ...}
    # and forces the use of the WHERE ... CONTAINS clause.
    instruction = (
        f"Find the 'Course' node where 'toLower(id)' CONTAINS toLower('{search_term}'). "
        "Do not use exact match brackets like {id: ...}. "
        "Once found, follow the outgoing 'REQUIRES' relationships to find "
        "all prerequisite courses. Return the 'id' of each prerequisite."
        "simply return the ids found in the form of an array of strings,no other things in response just the list of strings"
    )
    
    response = chain.invoke({"query": instruction})
    return response["result"]

# 4. Start the MCP Server
# if __name__ == "__main__":
#     # transport="stdio" is required for integration with Claude Desktop
#     mcp.run(transport="stdio")

if __name__ == "__main__":
    # Change transport to 'sse' and specify a port (e.g., 8000)
    mcp.run(transport="sse", port=8000)