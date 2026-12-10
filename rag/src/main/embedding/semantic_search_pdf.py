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

#read a pdf 