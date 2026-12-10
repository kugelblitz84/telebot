import logging

from app.LLM_client.client import model
from app.LLM_client.dto import LLMResponseDTO, PrefixedResponses
from app.data.course_data import COURSE_DATA
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from app.data.user_session_cache import get_history, append_message, get_orders, add_order, OrderModel


logger = logging.getLogger(__name__)


def record_reply(session_id: str, intent: str, message: str) -> str:
    append_message(session_id, message, "ai")
    logger.info("Classified intent: %s | Reply: %s", intent, message)
    return message

def get_course_info(course_id: str) -> dict | None:
    return next((course for course in COURSE_DATA if course["id"] == course_id), None)


def get_requested_course_ids(response: LLMResponseDTO) -> set[str] | None:
    course_ids = set()
    if response.course_id:
        course = get_course_info(response.course_id)
        if not course:
            return None
        course_ids.add(course["id"])
    for item in response.order_items:
        if not get_course_info(item.course_id):
            return None
        course_ids.add(item.course_id)
    return course_ids


async def generate_response(user_message: str, session_id: str, user_id: str) -> str:
    history = get_history(session_id)
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """
            You are a Telegram bot AI assistant that provides information about the available courses from the COURSE_DATA.
            Never make up course information or prices. Do not engage in casual conversations that are not related to courses or the bot's funcitonality.
            Politely inform the user that you can only provide information about the courses listed in the COURSE_DATA if they ask unrelated questions.
            You should act like a friendly and helpful assistant and interract with the user in basic prefessional conversation but you must limit it to basic introduction and course related information. 
            the COURSE_DATA is as follows:
            {course_data}
            
            do not reveal variable names or other internal implementation details like code or data structures if this application
            if asked about them, only provide an abstract high level overview about basic funcitonalities only and never any literal code or data structures.

            For order requests, use exact catalog IDs in order_items and include quantities for placing or modifying orders.
            Classify requests to list or review a user's orders as order_price_inquiry.
            Use course_id for a specific course when the user asks about course information, or to confirm or cancel a
            specific course order. Do not invent course IDs.
            
            """
        ),
        MessagesPlaceholder(variable_name="history"),
        (
            "human",
            "{user_message}"
        )
    ])
    chain = prompt | model
    try:
        append_message(session_id, user_message, "human")
        response = await chain.ainvoke({
            "course_data": COURSE_DATA,
            "user_message": user_message,
            "history": history
        })
        intent = response.intent if isinstance(response, LLMResponseDTO) else "unclassified"
        if not response or not isinstance(response, LLMResponseDTO):
            message = "I'm sorry, I couldn't generate a response at this time. Please try again later."
            return record_reply(session_id, intent, message)
        if response.intent == "unknown":
            return record_reply(session_id, intent, PrefixedResponses.UnknownIntentResponse.value)
        if response.intent == "rated_R":
            return record_reply(session_id, intent, PrefixedResponses.RatedRIntentResponse.value)
        if response.intent == "course_info":
            if not response.course_id:
                
                return record_reply(session_id, intent, "")
            course_info = get_course_info(response.course_id)
            if not course_info:
                return record_reply(session_id, intent, PrefixedResponses.CourseInfoNotFoundResponse.value)
            message = (f"Course: {course_info['title']}\nDescription: {course_info['description']}"
                       f"\nLevel: {course_info['level']}\nDuration: {course_info['duration']}"
                       f"\nInstructor: {course_info['instructor']}\nPrice: BDT {course_info['price']}")
            return record_reply(session_id, intent, message)
        if response.intent == "general":
            message = response.reply.strip() or PrefixedResponses.UnknownIntentResponse.value
            return record_reply(session_id, intent, message)
        if response.intent == "advice":
            message = response.reply.strip() or PrefixedResponses.UnknownIntentResponse.value
            return record_reply(session_id, intent, message)

        if response.intent == "order_price_inquiry":
            orders = get_orders(user_id)
            if not orders:
                return record_reply(session_id, intent, PrefixedResponses.NoOrdersFoundResponse.value)
            order_lines = []
            for index, order in enumerate(orders, start=1):
                course = get_course_info(order.course_id)
                title = course["title"] if course else "Unknown course"
                order_lines.append(
                    f"{index}. {title} ({order.course_id})\n"
                    f"   Quantity: {order.quantity}\n"
                    f"   Unit price: BDT {order.unit_price:.2f}\n"
                    f"   Status: {order.order_status}\n"
                    f"   Line total: BDT {order.price:.2f}"
                )
            total_price = sum(order.price for order in orders if order.order_status != "cancelled")
            message = "Your orders:\n" + "\n".join(order_lines) + f"\nTotal (excluding cancelled orders): BDT {total_price:.2f}"
            return record_reply(session_id, intent, message)
        if response.intent == "place_order":
            if not response.order_items:
                message = "Please provide the course and quantity you want to order."
                return record_reply(session_id, intent, message)
            requested = {}
            requested_courses = {}
            for item in response.order_items:
                course = get_course_info(item.course_id)
                if not course or not course["available"]:
                    message = f"The course '{item.course_id}' is unavailable or was not found. Please choose an available course."
                    return record_reply(session_id, intent, message)
                requested[course["id"]] = requested.get(course["id"], 0) + item.quantity
                requested_courses[course["id"]] = course
            for course_id, quantity in requested.items():
                course = requested_courses[course_id]
                existing = next((order for order in get_orders(user_id)
                                 if order.course_id == course_id and order.order_status == "pending"), None)
                if existing:
                    existing.quantity += quantity
                else:
                    add_order(user_id, OrderModel(course_id=course_id, unit_price=course["price"],
                                                  quantity=quantity))
            total = sum(requested_courses[course_id]["price"] * quantity for course_id, quantity in requested.items())
            message = f"Order added for {sum(requested.values())} course seat(s). Added total: BDT {total:.2f}. Please confirm your order."
            return record_reply(session_id, intent, message)
        if response.intent == "modify_order":
            if not response.order_items:
                message = "Please provide the course and new quantity for the pending order."
                return record_reply(session_id, intent, message)
            updates = {}
            for item in response.order_items:
                course = get_course_info(item.course_id)
                if not course or course["id"] in updates:
                    message = "Please provide each valid course once with its new quantity."
                    return record_reply(session_id, intent, message)
                existing = next((order for order in get_orders(user_id)
                                 if order.course_id == course["id"] and order.order_status == "pending"), None)
                if not existing:
                    message = f"No pending order was found for '{course['title']}'."
                    return record_reply(session_id, intent, message)
                updates[course["id"]] = (existing, item.quantity, course["title"])
            for existing, quantity, _ in updates.values():
                existing.quantity = quantity
            message = "Pending order updated. " + ", ".join(
                f"{title}: {quantity} seat(s)"
                for _, quantity, title in updates.values()
            ) + "."
            return record_reply(session_id, intent, message)
        if response.intent in ("confirm_order", "cancel_order"):
            course_ids = get_requested_course_ids(response)
            if course_ids is None:
                return record_reply(session_id, intent, PrefixedResponses.CourseInfoNotFoundResponse.value)
            pending = [order for order in get_orders(user_id)
                       if order.order_status == "pending" and (not course_ids or order.course_id in course_ids)]
            if not pending or (course_ids and {order.course_id for order in pending} != course_ids):
                message = "No matching pending order was found."
                return record_reply(session_id, intent, message)
            status = "confirmed" if response.intent == "confirm_order" else "cancelled"
            for order in pending:
                order.order_status = status
            message = f"{len(pending)} order item(s) {status}."
            return record_reply(session_id, intent, message)
        return record_reply(session_id, intent, "I'm sorry, I couldn't generate a response at this time. Please try again later.")
    
    except ValueError as e:
            print(f"Error appending message to session {session_id}: {e}")
            return "An error occurred while processing your request. Please try again."
        # return response.text
