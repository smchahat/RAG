
import cohere
import numpy as np

import os
from dotenv import load_dotenv


#load env file
load_dotenv("../api.env")
#fetch api key value
llm_api_key = os.getenv("COHORE_API_KEY")
print("llm_api_key :", llm_api_key)

co = cohere.ClientV2(api_key=llm_api_key)

documents = [
    "Joining Slack Channels: You will receive an invite via email. Be sure to join relevant channels to stay informed and engaged.",
    "Finding Coffee Spots: For your caffeine fix, head to the break room's coffee machine or cross the street to the café for artisan coffee.",
    "Team-Building Activities: We foster team spirit with monthly outings and weekly game nights. Feel free to suggest new activity ideas anytime!",
    "Working Hours Flexibility: We prioritize work-life balance. While our core hours are 9 AM to 5 PM, we offer flexibility to adjust as needed.",
]

embed_input = [
    { "content" : 
        [{
        "type" : "text",
        "text" : doc }]} for doc in documents
]

print(embed_input)

# generate document embedding for source
doc_emb = co.embed(
    model='embed-v5.0-pro',
    inputs=embed_input,
    output_dimension=1024,
    input_type='search_document',
    embedding_types=['float']
).embeddings.float

print(doc_emb)

#Embed the question

query = "How to connect with my teammates?"

query_input = [
    {
        "content" :[
            {
                "type" : "text",
                "text" : query
            }
        ]
    }
]

query_emb = co.embed(
    inputs=query_input,
    model='embed-v5.0-pro',
    input_type="search_document",
    output_dimension=1024,
    embedding_types=['float']
).embeddings.float


print(query_emb)

def find_similarity(a, b):
    return np.dot(a, np.transpose(b))[0]

sim_score = find_similarity(query_emb, doc_emb)

print(f"sim_score : {sim_score}")


top_picks = 2
sorted_score = np.argsort(-sim_score)[:top_picks]

print(sorted_score)


for i, idx in enumerate(sorted_score):
    print(f"Rank : {i+1}")
    print(f"Document : {documents[idx]}")


retrived_docs = [documents[n] for n in sorted_score]
print(f"retrived_docs : {retrived_docs}")

#use rerank for semantic search


re_rank_score = co.rerank(
    model="rerank-v5.0-pro",
    query=query,
    documents=[docs for docs in retrived_docs],
    top_n=2
)

print(re_rank_score)
#retrived_docs = ['Joining Slack Channels: You will receive an invite via email. Be sure to join relevant channels to stay informed and engaged.']

reranked_documents = [
    retrived_docs[result.index] for result in re_rank_score.results
]

print(reranked_documents)

message = [{
    "role" : "user",
    "content" : query
}]

response = co.chat(
    model= "command-a-plus-05-2026",
    messages = message,
    documents = reranked_documents
).message

print(response.content[1].text)