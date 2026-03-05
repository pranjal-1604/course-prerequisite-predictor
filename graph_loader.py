import json
import os
from langchain_core.documents import Document
from langchain_experimental.graph_transformers import LLMGraphTransformer
from langchain_neo4j import Neo4jGraph
from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()

# 1. Initialize LLM and Graph
llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)
# Update your Step 1 in preReq_graph_loader.py
graph = Neo4jGraph(
    url=os.getenv("NEO4J_URI"),
    username=os.getenv("NEO4J_USERNAME"),
    password=os.getenv("NEO4J_PASSWORD"),
    database="neo4j"  # Add this explicitly
)
# 2. Load the mock data from your JSON file
with open("mock_courses.json", "r") as f:
    raw_courses = json.load(f)

# 3. Convert JSON to LangChain Documents
documents = [
    Document(
        page_content=f"Course: {c['Title']}. Description: {c['Description']}",
        metadata={"id": c["id"], "level": c["DifficultyLevel"]}
    ) for c in raw_courses
]

# 4. Initialize the Transformer
# We strictly allow 'Course' nodes and 'REQUIRES' relationships
transformer = LLMGraphTransformer(
    llm=llm,
    allowed_nodes=["Course"],
    allowed_relationships=["REQUIRES"]
)

# 5. Extract and save the graph
print("Extracting relationships (this may take a moment)...")
graph_documents = transformer.convert_to_graph_documents(documents)

# Add to Neo4j
graph.add_graph_documents(graph_documents, baseEntityLabel=True, include_source=True)
print("Success! Your course graph is now live in Neo4j Aura.")