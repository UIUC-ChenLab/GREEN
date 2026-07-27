#!/bin/bash

ollama serve &

until curl -s http://localhost:11434 > /dev/null; do
  echo "Waiting for Ollama to be ready..."
  sleep 1
done

ollama pull qwen2.5:1.5b-instruct-q8_0
ollama pull llama3.2:1b-instruct-q8_0 