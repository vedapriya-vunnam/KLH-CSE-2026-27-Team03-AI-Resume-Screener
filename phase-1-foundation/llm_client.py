
import os
import time
from dotenv import load_dotenv
from google import genai
from usage_logger import log_usage

# Load API key from .env
load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("Gemini API key not found!")

# Connect to Gemini
client = genai.Client(api_key=API_KEY)


def generate_response(prompt):

    start_time = time.time()

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    end_time = time.time()
    latency = end_time - start_time

    input_tokens = response.usage_metadata.prompt_token_count
    output_tokens = response.usage_metadata.candidates_token_count

    log_usage(
        model="gemini-3.5-flash-lite",
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        latency=round(latency, 3)
    )

    return {
        "response": response.text,
        "latency": round(latency, 3),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens
    }

if __name__ == "__main__":

    prompt = "Extract the skills from: I know Python, Java and SQL."

    result = generate_response(prompt)

    print("\nAI RESPONSE:")
    print(result["response"])

    print("\nTOKEN INFORMATION:")
    print("Input tokens:", result["input_tokens"])
    print("Output tokens:", result["output_tokens"])
    print("Latency:", result["latency"], "seconds")