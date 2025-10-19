from typing import Dict, Any
import json
import ollama


class BaseAgent:
    def __init__(self, name: str, instructions: str):
        self.name = name
        self.instructions = instructions

    async def run(self, messages: list) -> Dict[str, Any]:
        """Default run method to be overridden by child classes"""
        raise NotImplementedError("Subclasses must implement run()")

    def _query_ollama(self, prompt: str, model: str = "llama3.2") -> str:
        """Query local Ollama/llama model via the `ollama` package.

        Returns the model's text content. The repo uses response objects
        where the chat API returns a dict with `message` -> `content`.
        This method normalizes to a plain string.
        """
        try:
            response = ollama.chat(
                model=model,
                messages=[
                    {"role": "system", "content": self.instructions},
                    {"role": "user", "content": prompt},
                ],
            )

            # Ollama python client typically returns a dict like:
            # { 'message': { 'content': '...' }, ... }
            if isinstance(response, dict):
                if "message" in response and "content" in response["message"]:
                    return response["message"]["content"]

            # Fallback: try to extract common fields or string-ify
            # Some Ollama wrappers may return an object with 'choices'
            try:
                # handle response.choices[0].message.content-like shapes
                if hasattr(response, "choices"):
                    choices = getattr(response, "choices")
                    if len(choices) > 0:
                        first = choices[0]
                        if hasattr(first, "message") and hasattr(first.message, "content"):
                            return first.message.content
            except Exception:
                pass

            return str(response)
        except Exception as e:
            print(f"Error querying Ollama: {str(e)}")
            raise

    def _parse_json_safely(self, text: str) -> Dict[str, Any]:
        """Safely parse JSON from text, handling potential errors"""
        try:
            # Try to find JSON-like content between curly braces
            start = text.find("{")
            end = text.rfind("}")
            if start != -1 and end != -1:
                json_str = text[start : end + 1]
                return json.loads(json_str)
            return {"error": "No JSON content found"}
        except json.JSONDecodeError:
            return {"error": "Invalid JSON content"}
