import torch
import os
import glob
from transformers import AutoTokenizer, AutoModelForCausalLM
from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# Dynamic path lookup for the requested model
base_cache = r"C:\Users\GHRAI\.cache\huggingface\hub\models--Qwen--Qwen3-0.6B\snapshots"
snapshots = glob.glob(os.path.join(base_cache, "*"))
if snapshots:
    model_path = snapshots[0]
    print(f"Detected model path: {model_path}")
else:
    model_path = "Qwen/Qwen2.5-0.5B"
    print(f"No local snapshot found, using: {model_path}")

print("Loading model...")
try:
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=True
    )
    print("Model loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")
    model_name = "Qwen/Qwen2.5-0.5B"
    print(f"Attempting fallback to HuggingFace hub: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto")

@app.route('/generate', methods=['POST'])
def generate():
    try:
        data = request.json
        # Handle 'ingredients' for compatibility with existing Flutter code
        user_input = data.get('ingredients', [])
        
        if isinstance(user_input, list):
            user_message = " ".join(user_input)
        else:
            user_message = str(user_input)

        if not user_message:
            return jsonify({'error': 'No input provided'}), 400

        # persona: cooking assistant
        # language: Arabic only
        # length: Medium
        system_instruction = (
            "أنت مساعد طهي محترف ومبدع. "
            "مهمتك هي اقتراح وصفات طعام لذيذة بناءً على المكونات التي يقدمها المستخدم. "
            "يجب أن تكون إجاباتك مفيدة وشيقة وباللغة العربية الفصحى. "
            "اقترح طريقة تحضير واضحة ومكونات إضافية بسيطة إذا لزم الأمر."
        )

        # Build prompt using chat template
        messages = [
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": user_message}
        ]
        
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

        with torch.no_grad():
            generated_ids = model.generate(
                **model_inputs,
                max_new_tokens=512,
                temperature=0.6,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id
            )
        
        # Remove the input tokens from the output
        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]

        response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
        
        return jsonify({'response': response.strip()})
        
    except Exception as e:
        print(f"Error during generation: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/')
def home():
    return "Environmental AI Assistant Backend is running!"

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)
