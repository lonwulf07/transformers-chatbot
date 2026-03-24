import os
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer, StoppingCriteria, StoppingCriteriaList
from peft import PeftModel
import torch
import threading

app = FastAPI()

BASE_MODEL_ID = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
ADAPTER_PATH = os.getenv("ADAPTER_PATH", "../my-tinyllama-adapter")

print("Loading base model into RAM...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
base_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID, device_map="cpu")

print("Applying your LoRA adapter...")
model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)

# --- NEW: The Stopping Guardrail ---
class StopOnString(StoppingCriteria):
    def __init__(self, tokenizer, stop_string="### Human:"):
        self.tokenizer = tokenizer
        self.stop_string = stop_string

    def __call__(self, input_ids, scores, **kwargs):
        # Decode the last 15 tokens to check if it started typing the human's turn
        decoded_text = self.tokenizer.decode(input_ids[0][-15:], skip_special_tokens=True)
        return self.stop_string in decoded_text

# Wrap it in a list as Hugging Face expects
stop_criteria = StoppingCriteriaList([StopOnString(tokenizer)])
# ----------------------------------

print("Model Ready!")

class Message(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    messages: list[Message]

@app.post("/chat")
async def generate_response(request: ChatRequest):
    prompt = "### Human: You are a helpful, professional, and highly intelligent AI assistant. Always respond with full sentences and avoid using emojis unless absolutely necessary.\n### Assistant: Understood. How can I help you today?\n"
    
    for msg in request.messages:
        if msg.role == "user":
            prompt += f"### Human: {msg.content}\n"
        else:
            prompt += f"### Assistant: {msg.content}\n"
    
    prompt += "### Assistant:"

    inputs = tokenizer(prompt, return_tensors="pt")
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

    generation_kwargs = dict(
        **inputs,
        streamer=streamer,
        max_new_tokens=200,
        temperature=0.7,
        top_p=0.9,
        do_sample=True,
        repetition_penalty=1.1,
        pad_token_id=tokenizer.eos_token_id,
        stopping_criteria=stop_criteria  # <--- Applied the brakes here!
    )

    thread = threading.Thread(target=model.generate, kwargs=generation_kwargs)
    thread.start()

    # --- NEW: The Stream Buffer Filter ---
    async def token_generator():
        buffer = ""
        for chunk in streamer:
            buffer += chunk
            
            # If the model tries to output the Human tag, cut it off and kill the stream!
            if "### Human:" in buffer:
                safe_text = buffer.split("### Human:")[0]
                if safe_text.strip():
                    yield safe_text
                break
            
            # Hold back chunks that look like they might be the start of the stop string
            if buffer.endswith("### ") or buffer.endswith("###"):
                continue
            
            yield buffer
            buffer = ""

    return StreamingResponse(token_generator(), media_type="text/plain")