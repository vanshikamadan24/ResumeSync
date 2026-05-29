import requests
from utils.prompts import analysis_prompt


def analyze_resume(resume_text, jd_text, api_key):

    prompt = analysis_prompt.format(
        resume=resume_text,
        jd=jd_text
    )

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "http://localhost:8501",
        "X-Title": "ResumeIQ"
    }

    payload = {
        "model": "openai/gpt-oss-20b:free",
        "messages": [
            {
                "role": "user",
                "content": prompt
            }
        ]
    }

    response = requests.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers=headers,
        json=payload
    )

    result = response.json()

    if "choices" not in result:

        error_message = result.get(
            "error",
            {}
        ).get(
            "message",
            "Unknown OpenRouter API Error"
        )

        return f"OpenRouter API Error: {error_message}"

    return result["choices"][0]["message"]["content"]
