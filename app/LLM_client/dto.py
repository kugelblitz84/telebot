from pydantic import BaseModel, Field
from typing import Literal
from enum import Enum



class IntentResponse(BaseModel):
    intent: Literal[
        "course_info",
        "general",
        "advice",
        "rated_R",
        "order_info",
        "place_order",
        "modify_order",
        "confirm_order",
        "cancel_order",
        "unknown"
    ]
    query_type: Literal[
        "all",
        "topic",
        "specific"
    ] | None = None
    entity: str | None = Field(
        default=None,
        description="The course name or topic requested by the user."
    )
    course_ids: list[str] = Field(default_factory=list, description="List of course IDs that match the user's query. Used if the course_ids are already resolved either by previous querries or by the course resolver models.")
    order_ids: list[str] = Field(default_factory=list, description="List of order IDs that match the user's query. Used if the order_ids are already resolved either by previous querries or by the order resolver models.")
    reply: str = Field(
        default="",
        description="A message to the user, which may include information about the courses found or guidance on how to refine their query. This field can also contain information for the course or order resolver models that will be used to resolve relevant order_ids or course_ids based on the users querry when the requeired courses or orders are not obvious or resolved previously. "
    )


class CourseResponseDTO(BaseModel):
    course_ids: list[str] = Field(
        default_factory=list,
        description="List of course IDs that match the user's query."
    )
    reply: str = Field(
        default="",
        description="A message to the user, which may include information about the courses found or guidance on how to refine their query."
    )

class OrderResponseDTO(BaseModel):
    order_ids: list[str] = Field(
        default_factory=list,
        description="List of order IDs that match the user's query."
    )
    reply: str = Field(
        default="",
        description="A message to the user, which may include information about the orders found or guidance on how to refine their query."
    )

class PrefixedResponses(Enum):
    UnknownIntentResponse = "I'm sorry, I couldn't understand your request. Please ask about the available courses or provide more specific information."
    RatedRIntentResponse = "I'm sorry, I cannot provide information on that topic. Please ask about the available courses or provide more specific information."
    CourseInfoNotFoundResponse = "I'm sorry, I couldn't find the course you are looking for. Please provide a valid course name from the available courses."
    NoOrdersFoundResponse = "You currently have no orders. Please place an order first."

