from google import genai
from dotenv import load_dotenv
import os

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

MODEL_NAME = "gemini-embedding-001"


def get_embedding(text):

    response = client.models.embed_content(
        model=MODEL_NAME,
        contents=text
    )

    return response.embeddings[0].values