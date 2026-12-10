import os
from dotenv import load_dotenv
import cohere
from tavily import TavilyClient

#load env file
load_dotenv("api.env")
#fetch api key value
llm_api_key = os.getenv("COHORE_API_KEY")

tavily_api_key = os.getenv("TAVILY_API_KEY")

tavily = TavilyClient(api_key=tavily_api_key)


co = cohere.ClientV2(llm_api_key)

message = "Who is more popular: Nsync or Backstreet Boys?"

# Define the query generation tool
query_gen_tool = [
    {
        "type": "function",
        "function": {
            "name": "internet_search",
            "description": "Returns a list of relevant document snippets for a textual query retrieved from the internet",
            "parameters": {
                "type": "object",
                "properties": {
                    "queries": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "a list of queries to search the internet with.",
                    }
                },
                "required": ["queries"],
            },
        },
    }
]

# Define a system message to optimize search query generation
instructions = "Write a search query that will find helpful information for answering the user's question accurately. If you need more than one search query, write a list of search queries. If you decide that a search is very unlikely to find information that would be useful in constructing a response to the user, you should instead directly answer."

# Generate search queries (if any)
import json
"""
search_queries = []

res = co.chat(
    model="command-a-plus-05-2026",
    messages=[
        {"role": "system", "content": instructions},
        {"role": "user", "content": message},
    ],
    tools=query_gen_tool,
)

if res.message.tool_calls:
    for tc in res.message.tool_calls:
        queries = json.loads(tc.function.arguments)["queries"]
        search_queries.extend(queries)

print(search_queries)
"""

search_queries = ['NSYNC vs Backstreet Boys popularity comparison', 'album sales NSYNC Backstreet Boys', 'most popular boy band 90s NSYNC Backstreet Boys', 'cultural impact NSYNC Backstreet Boys', 'concert attendance NSYNC Backstreet Boys']
retrieved_context = []
for q in search_queries:
    # search_depth="advanced" pulls deeper, cleaner content for LLMs
    response = tavily.search(query=q, search_depth="advanced", max_results=3)
    for result in response["results"]:
        retrieved_context.append(result['content'])


print("retrieved_context : ", retrieved_context)


for info in retrieved_context:
    print(info, "\n")





#co = cohere.ClientV2()
"""
docs = [
    "Carson City is the capital city of the American state of Nevada.",
    "The Commonwealth of the Northern Mariana Islands is a group of islands in the Pacific Ocean. Its capital is Saipan.",
    "Capitalization or capitalisation in English grammar is the use of a capital letter at the start of a word. English usage varies from capitalization in other languages.",
    "Washington, D.C. (also known as simply Washington or D.C., and officially as the District of Columbia) is the capital of the United States. It is a federal district.",
    "Capital gains are profits from the sale of an asset such as stocks or real estate. In the United States, long-term capital gains are taxed at lower rates than ordinary income.",
]
"""

combined_query = "\n".join(f"- {q}" for q in search_queries)

response = co.rerank(
    model="rerank-v5.0-pro",
    query=combined_query,
    documents=retrieved_context,
    top_n=3,
    relevant_spans={"mode": "enabled", "threshold": 0.1, "max_spans": 3},
)

print("combined query : ", combined_query)
print("docs added : ", retrieved_context)
print(response)

