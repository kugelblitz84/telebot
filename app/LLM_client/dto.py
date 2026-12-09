from pydantic import BaseModel
from typing import Literal
from enum import Enum
class LLMResponseDTO(BaseModel):
    intent: Literal["course_info", "general", "advice", "raterd-R", "unknown"]
    course_name: str | None = None
    reply: str


class PrefixedResponses(Enum):
    UnknownIntentResponse = "I'm sorry, I couldn't understand your request. Please ask about the available courses or provide more specific information."
    RatedRIntentResponse = "I'm sorry, I cannot provide information on that topic. Please ask about the available courses or provide more specific information."
    CourseInfoNotFoundResponse = "I'm sorry, I couldn't find the course you are looking for. Please provide a valid course name from the available courses."
    