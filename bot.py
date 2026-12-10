import os

from dotenv import load_dotenv
from telegram.constants import ChatAction
from telegram import Bot, Update
from telegram.ext import (
    Application,
    CommandHandler,
    MessageHandler,
    ContextTypes,
    filters,
)

import logging

from app.LLM_client.services import generate_response
from app.data.user_session_cache import clear_history

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) :
    if update.message is None:
        return
    await update.message.reply_text("Hello! I'm your bot. How can I assist you today?")
    
async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if update.message is None or update.effective_user is None:
        return
    try:
        user_message = update.message.text
        if not user_message:
            await update.message.reply_text("Please send a valid message.")
            return
        await context.bot.send_chat_action(chat_id=update.message.chat_id, action=ChatAction.TYPING)
        session_id = str(update.message.chat_id)
        user_id = str(update.effective_user.id)
        response = await generate_response(user_message, session_id, user_id)
        await update.message.reply_text(response)
    except Exception as e:
        logging.error(f"Error occurred while handling message: {e}")
        await update.message.reply_text("An error occurred while processing your request.")

async def handleResetCommand(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if update.message is None:
        return
    response = clear_history(str(update.message.chat_id))
    await update.message.reply_text(response)


def main():
    # logging.getLogger("httpx").setLevel(logging.INFO)
    logging.getLogger("telegram.ext.ExtBot").setLevel(logging.DEBUG)
    logging.getLogger("telegram.ext.Updater").setLevel(logging.DEBUG)
    logging.getLogger("telegram.ext.Application").setLevel(logging.DEBUG)
    logging.getLogger("httpcore").setLevel(logging.DEBUG)
    load_dotenv()  
    token = os.getenv("API_TOKEN")
    if not token:
        raise ValueError("API_TOKEN is not set in the environment variables.")
    
    app = Application.builder().token(token).build()
    # update_requests = Application.builder().get_updates_request(custom_request)
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("resetCommand", handleResetCommand))
    app.add_handler(
        MessageHandler(
            filters.TEXT & ~filters.COMMAND,
            handle_message
        )
    )

    app.run_polling()


if __name__ == "__main__":
    logging.basicConfig(
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        level=logging.INFO
    )
    main()
