"""Start Dumb Chatbot. `python Chatbot.py` opens the app, `python Chatbot.py --cli` chats in the terminal."""
import sys

from dumbbot.app import main

if __name__ == "__main__":
    sys.exit(main())
