import logging
from telegram import Update
from telegram.ext import Application, CommandHandler, MessageHandler, filters
from config import BOT_TOKEN
from modules.handlers import start, handle_message

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)

async def error_handler(update: object, context):
    import traceback
    tb = "".join(traceback.format_exception(None, context.error, context.error.__traceback__))
    logging.getLogger(__name__).error("Unhandled error:\n%s", tb)
    if update and hasattr(update, "effective_chat"):
        await context.bot.send_message(
            chat_id=update.effective_chat.id,
            text="❌ An internal error occurred. Please try again."
        )

def main():
    app = Application.builder().token(BOT_TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    app.add_error_handler(error_handler)

    print("🤖 Bot is polling…")
    app.run_polling(allowed_updates=Update.ALL_TYPES)

if __name__ == "__main__":
    main()