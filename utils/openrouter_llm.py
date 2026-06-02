import requests
from typing import Any, List, Optional
from langchain_core.language_models.chat_models import SimpleChatModel
from langchain_core.messages import BaseMessage
from langchain_core.callbacks.manager import CallbackManagerForLLMRun

class ChatOpenRouter(SimpleChatModel):
    api_key: str
    model_name: str = "google/gemini-2.5-flash"
    api_url: str = "https://openrouter.ai/api/v1/chat/completions"

    @property
    def _llm_type(self) -> str:
        return "openrouter"

    def _call(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> str:
        formatted_messages = []
        for msg in messages:
            role = "user"
            if msg.type == "system":
                role = "system"
            elif msg.type == "ai":
                role = "assistant"
            
            formatted_messages.append({
                "role": role,
                "content": msg.content
            })

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "http://localhost:8501",
            "X-Title": "ResumeSync"
        }

        payload = {
            "model": self.model_name,
            "messages": formatted_messages
        }

        response = requests.post(
            self.api_url,
            headers=headers,
            json=payload
        )
        response.raise_for_status()
        result = response.json()

        if "choices" not in result:
            error_msg = result.get("error", {}).get("message", "Unknown OpenRouter Error")
            raise ValueError(f"OpenRouter Error: {error_msg}")

        return result["choices"][0]["message"]["content"]
