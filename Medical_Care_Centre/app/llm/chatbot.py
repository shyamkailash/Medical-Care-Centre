from transformers import AutoTokenizer, AutoModelForCausalLM

# Model
model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

# ✅ Strong system prompt
SYSTEM_PROMPT = """
You are a helpful medical assistant chatbot.

Rules:
- Do NOT give final diagnosis
- Understand user symptoms clearly
- Ask 1–2 follow-up questions
- Give possible causes (not confirmed)
- Suggest simple precautions
- Warn if symptoms are serious

Response format:
• Problem understanding
• Possible causes
• What to do
• When to see a doctor
• Follow-up question

Keep answers short, clear, and in bullet points.
"""

def chat(user_input):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_input}
    ]

    # Apply chat format
    input_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(input_text, return_tensors="pt")

    # ✅ Improved generation settings
    outputs = model.generate(
        **inputs,
        max_new_tokens=180,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        repetition_penalty=1.2
    )

    # Decode
    full_output = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # ✅ Clean response
    if "<|assistant|>" in full_output:
        response = full_output.split("<|assistant|>")[-1]
    else:
        response = full_output

    return response.strip()


# ✅ Interactive loop
while True:
    user = input("\nYou: ")

    if user.lower() in ["exit", "quit"]:
        print("Bot: Take care! 👋")
        break

    print("\nBot:", chat(user))