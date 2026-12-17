from agent import checkout_order, chat_session

def start():
    while True:
        try:
            user_content = input("Enter your message (type quit to end chat): ")
            if user_content.lower() in ["quit", "exit"]:
                print(checkout_order())
                break
            if not user_content.strip():
                continue

            response = chat_session.send_message(user_content)
            text = response.text
            if text:
                print(f"Agent: {text}\n")
            else:
                print("Empty response.text")
        except Exception as e:
            print(f"An error occurred: {type(e).__name__}: {e}")


if __name__ == "__main__":
    start()
