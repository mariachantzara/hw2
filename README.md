# HW2 - RAG Agent

This project implements a Retrieval Augmented Generation (RAG) system with FastAPI and LangGraph.

## Project structure

- `main.py`: starts the FastAPI application
- `src/rag.py`: document loading, vector store and retrieval
- `src/tools.py`: LangGraph tool definitions
- `src/agent.py`: LangGraph agent definition
- `src/api.py`: FastAPI `/chat` endpoint
- `data/documents/`: domain documents for the knowledge base
- `data/vector_store/`: persisted vector store
- `models/best_model.pkl`: best model from HW1
- `models/scaler.pkl`: scaler from HW1

## HW1 reference

This project extends HW1.
HW1 repository: add the HW1 GitHub link here.

## How to run

```bash
pip install -r requirements.txt
python main.py