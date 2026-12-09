from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, AIMessage
from typing import Literal
from collections import deque
session: dict[str, deque[BaseMessage]] = {}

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