from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, AIMessage
from typing import Literal
from collections import deque
from dataclasses import dataclass, field
from uuid import uuid4

@dataclass
class OrderModel:
    course_id: str
    unit_price: int
    quantity: int = 1
    order_status: Literal["pending", "confirmed", "cancelled"] = "pending"
    order_id: str = field(default_factory=lambda: uuid4().hex)

    @property
    def price(self) -> int:
        return self.unit_price * self.quantity

session: dict[str, deque[BaseMessage]] = {}
orders_by_user: dict[str, list[OrderModel]] = {}

MAX_HISTORY_LENGTH = 10

def get_history(session_id: str) :
    if session_id not in session:
        session[session_id] = deque(maxlen=MAX_HISTORY_LENGTH)
    return list(session[session_id])


def clear_history(session_id: str) :
    if session_id in session:
        session[session_id].clear()
    return "Session history cleared successfully."
        
def append_message(session_id: str, message: str, message_type: Literal["human", "system", "ai"]) :
    if session_id not in session:
        session[session_id] = deque(maxlen=MAX_HISTORY_LENGTH)
    if message_type == "human":
        session[session_id].append(HumanMessage(content=message))
    elif message_type == "system":
        session[session_id].append(SystemMessage(content=message))
    elif message_type == "ai":
        session[session_id].append(AIMessage(content=message))
    else :
        raise ValueError(f"Invalid message type: {message_type}. Must be 'human', 'system', or 'ai'.")


def get_orders(user_id: str) -> list[OrderModel]:
    return orders_by_user.get(user_id, [])

def add_order(user_id: str, order_item: OrderModel):
    orders_by_user.setdefault(user_id, []).append(order_item)
