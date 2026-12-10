from pydantic import BaseModel, Field
from typing import Literal
from enum import Enum

class OrderItemDTO(BaseModel):
    course_id: str = Field(min_length=1)
    quantity: int = Field(default=1, ge=1)


class LLMResponseDTO(BaseModel):
    intent: Literal[
        "course_info",
        "general",
        "advice",
        "rated_R",
        "order_price_inquiry",
        "place_order",
        "modify_order",
        "confirm_order",
        "cancel_order",
        "unknown"
    ]

    course_id: str | None = None
    order_items: list[OrderItemDTO] = Field(default_factory=list)
    reply: str = ""


class PrefixedResponses(Enum):
    UnknownIntentResponse = "I'm sorry, I couldn't understand your request. Please ask about the available courses or provide more specific information."
    RatedRIntentResponse = "I'm sorry, I cannot provide information on that topic. Please ask about the available courses or provide more specific information."
    CourseInfoNotFoundResponse = "I'm sorry, I couldn't find the course you are looking for. Please provide a valid course name from the available courses."
    NoOrdersFoundResponse = "You currently have no orders. Please place an order first."

