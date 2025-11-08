from tkinter import *
import threading
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch


MODEL_NAME = "distilgpt2"

print("Loading model... (may take a minute the first run)")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
print("Model loaded on", device)


def generate_reply(prompt, max_new_tokens=60):
    input_ids = tokenizer.encode(prompt + tokenizer.eos_token, return_tensors="pt").to(device)
    with torch.no_grad():
        output_ids = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=True,      
            top_k=50,
            top_p=0.95,
            temperature=0.8,
            pad_token_id=tokenizer.eos_token_id
        )

    generated = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    
    if generated.startswith(prompt):
        reply = generated[len(prompt):].strip()
    else:
        reply = generated.strip()
    return reply

def send_message():
    msg = entry_box.get()
    if msg.strip() == "":
        return

    chat_area.config(state=NORMAL)
    chat_area.insert(END, "You: " + msg + "\n")
    chat_area.config(state=DISABLED)
    chat_area.see(END)
    entry_box.delete(0, END)


    threading.Thread(target=handle_ai_reply, args=(msg,), daemon=True).start()

def handle_ai_reply(msg):
    
    prompt = f"User: {msg}\nAssistant:"
    try:
        reply = generate_reply(prompt, max_new_tokens=80)
    except Exception as e:
        reply = f"[Model error: {e}]"

    
    def insert_reply():
        chat_area.config(state=NORMAL)
        chat_area.insert(END, "AI: " + reply + "\n\n")
        chat_area.config(state=DISABLED)
        chat_area.see(END)

    m.after(0, insert_reply)


m = Tk()
m.title("Ultra Mega AI Assistant - Local (free)")

chat_area = Text(m, height=15, width=60, state=DISABLED, wrap=WORD, bg="#f0f0f0")
chat_area.grid(row=0, column=0, columnspan=2, padx=10, pady=10)

entry_box = Entry(m, width=48)
entry_box.grid(row=1, column=0, padx=10, pady=10)

send_button = Button(m, text="Send", command=send_message)
send_button.grid(row=1, column=1, padx=5)

m.bind('<Return>', lambda event: send_message())

m.mainloop()
