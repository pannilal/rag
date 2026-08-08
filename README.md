# Ask AgPulse
I built it in ruby in v1 but switched to python later.
Ask AgPulse is an offline, evidence-based conversational commodity analyst.

It is not a search engine and not conventional RAG. Retrieval gathers local AgPulse evidence;
the evidence hierarchy decides what can be answered; local Ollama may then synthesize a
professional analyst response from that evidence packet only.

## Offline Contract

## Evidence Hierarchy
## Instuctions
```
pip install -r requirements.txt
```
```
ollama serve (install ollama and install qwen3:70b first)
```
```
py start.py
```
And you are good to go!! 
open localhost:8501 and rock AgPulse
