# Multiagent Research Team (LangGraph + Gemini)

A Python project demonstrating a small multi-agent research workflow built with LangGraph and Gemini. It orchestrates three specialized agents — researcher, analyst, and writer — under a supervisor that routes work until completion. The system produces a synthesized report for any topic you provide.

## Features
- Researcher: generates initial findings and directions
- Analyst: extracts metrics, patterns, and recommendations
- Writer: synthesizes a comprehensive report
- Supervisor: routes between agents until the workflow is done
- In-memory checkpoints for a single session
- CLI demo and interactive session

## Prerequisites
- Python 3.10+
- Google Gemini API key

## Installation
1. Create and activate a virtual environment (recommended):
   - macOS/Linux:
     ```bash
     python3 -m venv .venv && source .venv/bin/activate
     ```
   - Windows (PowerShell):
     ```powershell
     python -m venv .venv; .venv\Scripts\Activate.ps1
     ```
2. Install dependencies (using uv or pip):
   - With uv (recommended if available):
     ```bash
     uv pip install -e .
     ```
   - Or with pip:
     ```bash
     pip install -e .
     ```

## Usage
### Quick demo
Runs three sample topics and prints a short preview for each:
```bash
python main.py
```

### Programmatic run
Call `run_research_team(topic: str)` to execute the full workflow for a single topic:
```python
from main import run_research_team

result = run_research_team("Artificial Intelligence in Healthcare")
if result and result["final_report"]:
    print(result["final_report"]) 
```

### Interactive session
Start a loop that asks for topics repeatedly and shows a preview:
```python
from main import interactive_research_session

interactive_research_session()
```

## Project Structure
- `main.py`: agents, graph wiring, runners, utilities
- `pyproject.toml`: project metadata and dependencies
- `uv.lock`: lockfile if you use uv

## Notes
- The project uses LangGraph state and a memory checkpointer for a single process. For production, consider a persistent checkpointer.
- The supervisor routes conservatively; if the model returns an unclear instruction, it follows a sensible default order (research → analysis → writing → finish).
- Replace the placeholder parsing for metrics or recommendations as needed.

## License
MIT
