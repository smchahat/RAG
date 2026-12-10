#code to check similarity between sentences/texts

import cohere
import numpy as np

import os
from dotenv import load_dotenv


#load env file
load_dotenv("api.env")
#fetch api key value
llm_api_key = os.getenv("COHORE_API_KEY")

co = cohere.ClientV2(api_key=llm_api_key)


phrases = ['i love animals', 'rocky is my pet animal', 'ice-cream is cold']

model = "embed-v5.0-pro"
input_type = "search_query"
res = co.embed(
    texts=phrases,
    model=model,
    input_type=input_type,
    output_dimension=1024,
    embedding_types=["float"],
)
p1, p2, icecream = res.embeddings.float

print("p1 : ", p1)
print("p2 : "  , p2)

print("icecream : ", icecream)
# compare them
def calculate_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


print(
    f"For the following sentences:\n1: {phrases[0]}\n2: {phrases[1]}\n3: The similarity score is: {calculate_similarity(p1, p2):.2f}\n"
)

print(
    f"For the following sentences:\n1: {phrases[0]}\n2: {phrases[2]}\n3: The similarity score is: {calculate_similarity(p1, icecream):.2f}\n"
)

print(
    f"For the following sentences:\n1: {phrases[1]}\n2: {phrases[2]}\n3: The similarity score is: {calculate_similarity(p2, icecream):.2f}\n"
)