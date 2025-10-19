from typing import Dict, Any
from pdfminer.high_level import extract_text # pip install pdfminer.six
from .base_agent import BaseAgent
import json
import re

class ExtractorAgent(BaseAgent):
    def __init__(self):
        super().__init__(
            name="Extractor",
            instructions="""Extract and structure information from resumes.
            Focus on: personal info, work experience, education, skills, and certifications.
            Provide output in a clear, structured format."""
        )
    
    async def run(self, messages: list) -> Dict[str, Any]:
        """Process the resume and extract information"""
        print("📄 Extractor: Processing resume")
        
        resume_data = eval(messages[-1]["content"])
        
        # Extract text from PDF
        if resume_data.get("file_path"):
            raw_text = extract_text(resume_data["file_path"])
        else:
            raw_text = resume_data.get("text", "")

        # Get structured information from Ollama
        extracted_raw = self._query_ollama(raw_text)

        # Try to parse JSON out of the model response
        extracted_info = {"skills": [], "experience": [], "education": {}}
        try:
            # If response is already a dict-like string, normalize quotes
            if isinstance(extracted_raw, str):
                # attempt to find JSON substring
                start = extracted_raw.find("{")
                end = extracted_raw.rfind("}")
                if start != -1 and end != -1:
                    json_str = extracted_raw[start:end+1]
                    extracted_info = json.loads(json_str)
                else:
                    # leave extracted_info as default and fallback later
                    extracted_info = extracted_info
            elif isinstance(extracted_raw, dict):
                extracted_info = extracted_raw
            else:
                extracted_info = extracted_info
        except Exception:
            # parsing failed; leave extracted_info default and fallback below
            extracted_info = extracted_info

        # Normalize structured output keys and ensure they exist
        if not isinstance(extracted_info, dict):
            extracted_info = {"skills": [], "experience": [], "education": {}}

        # If skills missing or empty, run a regex-based fallback on raw_text
        skills = []
        try:
            skills = extracted_info.get("skills") or []
        except Exception:
            skills = []

        if not isinstance(skills, list):
            # sometimes skills may be a string; try to split
            if isinstance(skills, str):
                skills = [s.strip() for s in re.split(r",|;|\\n", skills) if s.strip()]
            else:
                skills = []

        if not skills:
            # Final fallback: multi-stage skill extraction from raw_text
            found = set()

            # 1) Look for an explicit 'Skills' section and split common separators
            skills_section = None
            m = re.search(r"(?ims)^(skills?)\s*[:\-]?\s*(.+?)(?:\n\s*\n|\n[A-Z][a-zA-Z\s]{0,40}:|\Z)", raw_text)
            if m:
                skills_section = m.group(2).strip()
                # Split on commas, semicolons, newlines, bullets
                tokens = re.split(r",|;|\n|\u2022|\u2023|\-|\*|•", skills_section)
                for tok in tokens:
                    t = tok.strip()
                    if t:
                        found.add(t)

            # 2) If skills_section not found or found empty, scan for common skill tokens
            if not found:
                vocab = [
                    "python", "java", "c\+\+", "c#", "javascript", "typescript",
                    "sql", "postgresql", "mysql", "mongodb", "redis", "nosql",
                    "aws", "azure", "gcp", "docker", "kubernetes", "terraform",
                    "pandas", "numpy", "scikit-learn", "sklearn", "tensorflow", "pytorch",
                    "spark", "hadoop", "tableau", "powerbi", "excel", "r", "matlab",
                    "react", "vue", "angular", "node", "django", "flask", "fastapi",
                    "rest", "graphql", "microservices", "ci/cd", "github actions",
                    "linux", "bash", "windows",
                ]

                # Search for vocab tokens (case-insensitive). Normalize common forms.
                for term in vocab:
                    # prepare regex-safe term
                    escaped = re.escape(term)
                    pattern = r"\b" + escaped + r"\b"
                    if re.search(pattern, raw_text, re.I):
                        norm = term
                        # Normalizations
                        if norm in ("r",):
                            norm = "R"
                        elif norm == "c\\+\\+":
                            norm = "C++"
                        elif norm == "c#":
                            norm = "C#"
                        elif norm in ("aws", "gcp", "azure"): 
                            norm = norm.upper()
                        elif norm in ("sql",):
                            norm = "SQL"
                        elif norm == "ci/cd":
                            norm = "CI/CD"

                        found.add(norm)

            # 3) As an additional heuristic, pick capitalized tokens that look like tech (e.g., React, Django)
            if not found:
                for tok in re.findall(r"\b([A-Z][a-zA-Z0-9\+#\.]{1,30})\b", raw_text):
                    if len(tok) > 1 and len(tok) < 40:
                        # filter out common words that are likely not skills
                        if tok.lower() not in ("the", "and", "for", "with", "from"):
                            found.add(tok)

            # Final normalization and sorting
            skills = sorted({s.strip() for s in found if s and len(s) < 60})

        # Ensure the extracted_info contains normalized keys
        extracted_info.setdefault("experience", extracted_info.get("experience", []))
        extracted_info.setdefault("education", extracted_info.get("education", {}))
        extracted_info["skills"] = skills

        return {
            "raw_text": raw_text,
            "structured_data": extracted_info,
            "extraction_status": "completed"
        }



# import json
# from typing import Dict, Any
# from swarm import Agent, Swarm
# from openai import OpenAI
# import PyPDF2  # pip install pypdf2
# from PyPDF2 import PdfReader  # Updated to use PdfReader


# ollama_client = OpenAI(
#     base_url="http://localhost:11434/v1",
#     api_key="ollama",  # required, but unused
# )

# # Initialize Swarm client
# client = Swarm(client=ollama_client)


# # Extractor agent: Extracts relevant information from the resume PDF
# def extractor_agent_function(pdf_path: str) -> Dict[str, Any]:
#     # Read and extract text from the PDF file
#     with open(pdf_path, "rb") as pdf_file:
#         reader = PdfReader(pdf_file)
#         resume_text = ""
#         for page in reader.pages:
#             resume_text += page.extract_text() + "\n"

#             # client = OpenAI(
#             #     base_url="http://localhost:11434/v1",
#             #     api_key="ollama",  # required, but unused
#             # )

#     # response = client.chat.completions.create(
#     #   model="llama2",
#     #   messages=[
#     #     {"role": "system", "content": "You are a helpful assistant."},
#     #     {"role": "user", "content": "Who won the world series in 2020?"},
#     #     {"role": "assistant", "content": "The LA Dodgers won in 2020."},
#     #     {"role": "user", "content": "Where was it played?"}
#     #   ]
#     # )
#     # print(response.choices[0].message.content)

#     print(f"Extracted text from PDF:{resume_text}")
#     response = ollama_client.chat.completions.create(
#         model="llama3.2",
#         messages=[
#             {
#                 "role": "user",
#                 "content": """transform this content: \n{resume_text}\n into a JSON format.
#                 Make sure to extract the important information from the resume. and provide it in JSON format.
#                 DO NOT write python code or script. Just provide the extracted information in JSON format.
#                 Don't include greetings or any other unnecessary information, just the JSON data.
#                 Do not include: 'Here is the transformed content in JSON format' or any other similar phrases.""",
#             }
#         ],
#     )
#     print(response)
#     # Accessing the completion message properly
#     extracted_data_str = response.choices[0].message.content.strip()
#     extracted_data = json.loads(extracted_data_str)
#     print(f"Extracted data: {extracted_data}")

#     return extracted_data


# extractor_agent = Agent(
#     name="Extractor Agent",
#     model="llama3.2",
#     instructions="Extract relevant information from resumes and provide it in JSON format.",
#     functions=[extractor_agent_function],
# )
