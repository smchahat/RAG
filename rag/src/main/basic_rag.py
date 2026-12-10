import os
from dotenv import load_dotenv
import cohere

#load env file
load_dotenv("api.env")
#fetch api key value
llm_api_key = os.getenv("COHORE_API_KEY")


co = cohere.ClientV2(llm_api_key)

# hard coded doc
documents = [
    {
        "data": {
            "title": "Tall penguins",
            "snippet": "Emperor penguins are the tallest.",
        }
    },
    {
        "data": {
            "title": "Penguin habitats",
            "snippet": "Emperor penguins only live in Antarctica.",
        }
    },
    {
        "data": {
            "title": "What are animals?",
            "snippet": "Animals are different from plants.",
        }
    }    
]

message = [ {"role" : "user", "content" : "what is tall penguins" } ]
response = co.chat(
    model="command-a-plus-05-2026",
    messages=message,
    documents=documents,
)


print(response.message.content)