FROM python:3.12-slim

RUN apt-get update && apt-get install -y curl && \
    apt-get autoremove && \
    rm -rf /var/lib/apt/lists/*

RUN pip install -U "autogen-agentchat" && \
    pip install -U "autogen-ext[ollama]" && \
    pip install jsonlines && \
    pip cache purge

RUN curl -fsSL https://ollama.com/install.sh | sh

WORKDIR /root

COPY assets/main_ollama.py .
COPY assets/alpacaeval2dataset.py .
COPY assets/ollama_pull_llm.sh .

RUN chmod +x /root/ollama_pull_llm.sh && \
    /root/ollama_pull_llm.sh

CMD ["python", "-u", "/root/main_ollama.py"]
