
import csv
from pathlib import Path
from datetime import datetime

# Gemini 3.5 Flash-Lite standard paid-tier prices
INPUT_PRICE = 0.30
OUTPUT_PRICE = 2.50

def calculate_cost(input_tokens, output_tokens):

    input_cost = (input_tokens / 1_000_000) * INPUT_PRICE
    output_cost = (output_tokens / 1_000_000) * OUTPUT_PRICE

    return round(input_cost + output_cost, 8)

def log_usage(model, input_tokens, output_tokens, latency):

    total_tokens = input_tokens + output_tokens
    estimated_cost = calculate_cost(input_tokens, output_tokens)

    file_path = Path(__file__).with_name("usage_log.csv")

    file_exists = file_path.exists()

    with open(file_path, "a", newline="", encoding="utf-8") as file:

        writer = csv.writer(file)

        if not file_exists:
            writer.writerow([
                "Timestamp",
                "Model",
                "Input Tokens",
                "Output Tokens",
                "Total Tokens",
                "Latency",
                "Estimated Cost USD"
            ])

        writer.writerow([
            datetime.now().isoformat(timespec="seconds"),
            model,
            input_tokens,
            output_tokens,
            total_tokens,
            latency,
            estimated_cost
        ])

    print("\nUsage successfully recorded!")
    print("Total tokens:", total_tokens)
    print("Estimated cost: $", estimated_cost)