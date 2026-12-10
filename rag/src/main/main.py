import os
from dotenv import load_dotenv
import cohere

#load env file
load_dotenv("api.env")
#fetch api key value
llm_api_key = os.getenv("COHORE_API_KEY")


co = cohere.ClientV2(llm_api_key)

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
    },
    {
        "data": {
            "title": "Who is Ashima",
            "snippet": "Ashima is a dog",
        }
    }    
]



system_message = "You respond concisely, in about 5 words or less"

res = co.chat(
    model="command-a-plus-05-2026",
    messages=[
        {"role": "system", "content": system_message},
        {
            "role": "user",
            "content": "Write a title for a blog post about API design. Only output the title text.",
        },
        {"role": "assistant", "content": "Designing Perfect APIs"},
        {
            "role": "user",
            "content": "Another one about generative AI.",
        },
    ],
)

# "AI: The Generative Age"

print(res.message)

"""
message = [ {"role" : "user", "content" : "who is ashima" } ]
response = co.chat(
    model="command-a-plus-05-2026",
    messages=message,
    documents=documents,
)


print(response)



response = co.chat(
    model="command-a-plus-05-2026", 
    messages=[{"role": "user", "content": "hello world!"}]
)



res = response.json.__get__("finish_reason")

print(response.message.content[0].text)

print("hello world")



response = co.chat(
    model="command-a-plus-05-2026", 
    messages=[{"role": "user", "content": "what is a rag in tech"}]
)
type = response.message.content[0].type

print("type is : ", type)
print(response.message.content[0].f{type})"""