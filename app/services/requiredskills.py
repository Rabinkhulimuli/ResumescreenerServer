import re

def extract_required_sentences(text):
    sentences = re.split(r'[.!?]', text)
    required = []

    for s in sentences:
        if any(word in s.lower() for word in ["must", "required", "experience", "strong"]):
            required.append(s.strip())

    return required