
from transformers import pipeline

# Sample resume
resume_text = """
Candidate has knowledge of Python, Java, SQL and Machine Learning.
Completed a Student Performance Prediction project.
Has knowledge of data analysis and programming.
"""

# Same task for all models
prompt = (
    "Extract the technical skills from this resume:\n"
    + resume_text
)

print("Loading models...")

# Model 1: BERT
bert = pipeline(
    "fill-mask",
    model="google-bert/bert-base-uncased"
)

# Model 2: GPT-2
gpt2 = pipeline(
    "text-generation",
    model="openai-community/gpt2"
)

# Model 3: FLAN-T5
flan_t5 = pipeline(
    "text2text-generation",
    model="google/flan-t5-small"
)

print("\nAll models loaded successfully!")

# BERT uses a fill-mask task.
# Give it a sentence with a missing word.
bert_input = "Python and [MASK] are programming languages."

bert_result = bert(
    bert_input,
    top_k=3
)

# GPT-2 generates text
gpt2_result = gpt2(
    prompt,
    max_new_tokens=60,
    do_sample=False,
    pad_token_id=50256
)

# FLAN-T5 follows the instruction
flan_result = flan_t5(
    prompt,
    max_new_tokens=60
)

# Display results
print("\n" + "=" * 50)

print("\nBERT RESULTS:")
for item in bert_result:
    print(item["token_str"], "Score:", round(item["score"], 4))

print("\nGPT-2 RESULTS:")
print(gpt2_result[0]["generated_text"])

print("\nFLAN-T5 RESULTS:")
print(flan_result[0]["generated_text"])

print("\nMODEL COMPARISON COMPLETED!")