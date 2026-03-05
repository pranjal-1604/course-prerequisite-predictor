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
graph = Neo4jGraph(
    url=os.getenv("NEO4J_URI"),
    username=os.getenv("NEO4J_USERNAME"),
    password=os.getenv("NEO4J_PASSWORD")
)

# 2. Load the mock data
with open("mock_courses.json", "r") as f:
    raw_courses = json.load(f)

# 3. Convert JSON to LangChain Documents
# We explicitly put the full title in the content so the LLM identifies it as the entity name.
documents = [
    Document(
        page_content=f"Course Name: {c['Title']}. Overview: {c['Description']}",
        metadata={"id": c["id"], "level": c["DifficultyLevel"]}
    ) for c in raw_courses
]

# 4. Initialize the Transformer with Property Preservation
# Adding 'node_properties' tells the LLM to extract these specific fields 
# from your page_content and save them as node attributes.
transformer = LLMGraphTransformer(
    llm=llm,
    allowed_nodes=["Course"],
    allowed_relationships=["REQUIRES"],
    node_properties=["Title", "Description"] 
)

# 5. Extract and save the graph
print("Extracting relationships and full titles...")
graph_documents = transformer.convert_to_graph_documents(documents)

# 6. Add to Neo4j
graph.add_graph_documents(graph_documents, baseEntityLabel=True, include_source=False)
print("Success! Your refined course graph with full titles is now live.")