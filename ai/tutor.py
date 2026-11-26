
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

client = OpenAI(api_key=api_key) if api_key else None


def ask_math_tutor(question):

    if client is None:
        return "Please configure your OPENAI_API_KEY in the .env file."

    prompt = f"""
    You are MathMate AI, a friendly college-level mathematics tutor.

    Your scope is ONLY:
    1. Bisection Method
    2. Newton-Raphson Method
    3. Regula Falsi Method

    Teach in simple language suitable for a college student.

    Explain concepts step by step.
    Use formulas when required.
    Give small numerical examples where helpful.
    If a student makes a mistake, explain it politely.

    Do not answer unrelated topics.

    Student question:
    {question}
    """

    try:
        response = client.responses.create(
            model="gpt-4o-mini",
            input=prompt
        )

        return response.output_text

    except Exception as e:
        return f"AI request failed: {e}"
