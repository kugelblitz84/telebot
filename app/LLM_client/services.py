from app.LLM_client.client import model
from app.data.course_data import COURSE_DATA
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from app.data.user_session_cache import get_history, clear_history, append_message

async def generate_response(user_message: str, session_id: str):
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
            
            """
        ),
        MessagesPlaceholder(variable_name="history"),
        (
            "human",
            "{user_message}"
        )
    ])
    messages = prompt.invoke({
        "course_data": COURSE_DATA,
        "user_message": user_message,
        "history": history
    })
    
    response = await model.ainvoke(messages)
    try:
        append_message(session_id, user_message, "human")
        append_message(session_id, response.text, "ai")
    except ValueError as e:
        print(f"Error appending message to session {session_id}: {e}")
        return "An error occurred while processing your request. Please try again."
    return response.text
