import os

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from app.LLM_client.dto import IntentResponse, CourseResponseDTO, OrderResponseDTO
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError("GEMINI_API_KEY is not set in the environment variables.")

model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    temperature=0.3,
    api_key=api_key,
)

intent_classifier = model.with_structured_output(IntentResponse)
course_response_parser = model.with_structured_output(CourseResponseDTO)
order_response_parser = model.with_structured_output(OrderResponseDTO)
