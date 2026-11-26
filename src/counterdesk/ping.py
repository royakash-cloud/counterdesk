from dotenv import load_dotenv
from groq import Groq

load_dotenv()
client = Groq()
response = client.chat.completions.create(model="qwen/qwen3.8-27b", messages=[{"role": "user", "content": "Say OK"}])
print(response.choices[0].message.content)
#print(response.model_dump_json(indent=2))