from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM

try:
    tokenizer = AutoTokenizer.from_pretrained("mrm8488/t5-base-finetuned-emotion")
    model = AutoModelForSeq2SeqLM.from_pretrained("mrm8488/t5-base-finetuned-emotion")

    def detect_emotion(text):
        input_text = f"emotion: {text}"
        inputs = tokenizer.encode(input_text, return_tensors="pt", truncation=True)
        outputs = model.generate(inputs)
        emotion = tokenizer.decode(outputs[0], skip_special_tokens=True)
        return emotion
except Exception as e:
    print(f"Error loading emotion model: {e}")
    def detect_emotion(text):
        return "unknown"
