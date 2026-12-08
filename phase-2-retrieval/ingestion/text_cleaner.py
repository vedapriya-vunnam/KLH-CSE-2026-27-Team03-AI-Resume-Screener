
import re


def clean_text(text):

    # Clean each line separately
    lines = text.splitlines()

    cleaned_lines = []

    for line in lines:

        # Remove extra spaces within a line
        line = re.sub(r"\s+", " ", line).strip()

        # Keep only non-empty lines
        if line:
            cleaned_lines.append(line)

    return "\n".join(cleaned_lines)


if __name__ == "__main__":

    sample_text = """
    RESUME


    Name: Candidate A


    Technical Skills:
    Python     Java     SQL


    Experience: 2 years
    """

    cleaned_text = clean_text(sample_text)

    print("\nCLEANED RESUME TEXT:")
    print("--------------------")
    print(cleaned_text)
