# Applied GenAI & Agentic AI

A collection of hands-on projects exploring applied generative AI and
agentic AI systems.

## Projects

### [Autonomous AI Research Agent](research_analyst)

A local research agent built with Python, Gemini, LangGraph, FastAPI, and
Serper. It plans research, searches the web, evaluates sources, and generates
source-backed reports through a browser interface.

```powershell
cd research_analyst
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
python -m uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000` after adding `GEMINI_API_KEY` and
`SERPER_API_KEY` to `research_analyst/.env`.
