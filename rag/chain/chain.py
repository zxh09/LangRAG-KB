import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()

llm = init_chat_model(
    'openai:qwen-max',
    base_url=os.getenv('OPENAI_API_BASE')
)

response = llm.invoke("你好，你是？")

print(response.content)
