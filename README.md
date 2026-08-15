# Ask AgPulse
 So what it does is it advises people to invest in a particular commodity or not. It basically is an advisor for commodity traders. Since, It's an rag model it gives the data extract fromm the data it has been given to analyze the past trends. You can ingest it with pdf for sentiment analysis and csv for past pricing trends
I built it in ruby in v1 but switched to python later.
Ask AgPulse is an offline, evidence-based conversational commodity analyst.
<img width="1919" height="985" alt="image" src="https://github.com/user-attachments/assets/3f0119ae-c28d-4c45-8ca7-b96325e3ab15" />
I made an AI advisor for commodity trading. So, my father works in finance field, I came to know about commodity trading. And then this idea hit me to revolutionise the field. Instead of randomly guessing what to invest in you ask the advisor about it. What I personally found challenging was connecting the data ingestion pipeline (I failed in it couple of times). 
## Requirements:
Python 3.9 or above
Ollama
installation of qwen3:70B in ollama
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
