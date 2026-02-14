from transformers import pipeline

# NER pipeline
ner_pipeline = pipeline("ner", model="dslim/bert-base-NER", aggregation_strategy="simple")  # type: ignore

def extract_skills_ner(text: str):
    """
    Extract skills from job description using HuggingFace NER.
    Returns a clean list of skill strings.
    """
    entities = ner_pipeline(text)
    skills = []

    for ent in entities:
        # Pick entity_group you care about: e.g., MISC, ORG, PER, LOC
        # dslim/bert-base-NER mostly uses PER, LOC, ORG, MISC
        if ent["entity_group"] in ["MISC", "ORG"]:  
            skills.append(ent["word"].lower())
    
    # Remove duplicates
    return list(set(skills))