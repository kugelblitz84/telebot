from app.LLM_client.client import model
from app.data.course_data import COURSE_DATA
from langchain_core.prompts import ChatPromptTemplate 


async def generate_response(user_message: str):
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
            """
        ),
        (
            "human",
            "{user_message}"
        )
    ])
    messages = prompt.invoke({
        "course_data": COURSE_DATA,
        "user_message": user_message
    })
    
    response = await model.ainvoke(messages)
    return response.text
