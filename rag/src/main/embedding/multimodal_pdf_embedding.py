import cohere
import os
from dotenv import load_dotenv
import base64
import json
import chromadb
from PIL import Image
from io import BytesIO
from pdf2image import convert_from_path

load_dotenv("../api.env")
#fetch api key value
llm_api_key = os.getenv("COHORE_API_KEY")

co = cohere.ClientV2(llm_api_key)


def encode_image_to_base64(image):
    buffer = BytesIO()
    #print("hello d")
    image.save(buffer, format="PNG")
    base64_str = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{base64_str}"

def process_pdfs(pdf_dir):
    input_data = []

    print(f"pdf_dir : {pdf_dir}")

    print("filename : ", os.listdir(pdf_dir))

    for filename in os.listdir(pdf_dir):
        if filename.lower().endswith(".pdf"):
            pdf_path = os.path.join(pdf_dir, filename)
            print(f"Processing {filename}...")

            # Convert PDF pages to images
            pages = convert_from_path(pdf_path, dpi=200)

            #print("pages : ",pages)
            
            for page in pages:
                base64_image = encode_image_to_base64(page)

                #print(f"base64_image : {base64_image}")

                page_entry = {
                    "content": [
                        {"type": "text", "text": f"{filename}"},
                        {"type": "image_url", "image_url": {"url": base64_image}}
                    ]
                }

                input_data.append(page_entry)
            
    return input_data



pdf_paths=r'C:\Users\chaha\OneDrive\Documents\code\python\ML\rag\src\pdfs'
# Run it
input_array = process_pdfs(pdf_paths)

#print(input_array[0])


embedded_input = []

for i in range(0, len(input_array)):
    response = co.embed(
        model="embed-v5.0-pro",
        input_type="search_document",
        inputs=[input_array[i]],
        embedding_types=["float"],
    )

    print(response.embeddings.float[0])
    break