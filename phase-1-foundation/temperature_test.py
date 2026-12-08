
import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("Gemini API key not found!")

client = genai.Client(api_key=API_KEY)

MODEL_NAME = "gemini-3.5-flash-lite"

prompt = """
Extract the technical skills from this resume:

I know Python, Java, SQL and Machine Learning.
I completed a Student Performance Prediction project.
"""

temperatures = [0.0, 0.5, 1.0]

for temperature in temperatures:

    print("\n" + "=" * 50)
    print("TEMPERATURE:", temperature)

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config={"temperature": temperature}
    )

    print("\nAI RESPONSE:")
    print(response.text)

print("\nTEMPERATURE TESTING COMPLETED!")