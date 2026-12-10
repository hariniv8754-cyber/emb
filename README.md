# Document Q&A Chatbot using RAG

## About the Project

This project is a Retrieval-Augmented Generation (RAG)
chatbot that answers questions using college documents.

It reads PDF, TXT and Markdown files, divides them into
smaller chunks, creates embeddings and retrieves relevant
content using cosine similarity.

The retrieved content is sent to an LLM to generate a
grounded answer with source filenames.

## Technologies Used

- Python
- FastAPI
- Sentence Transformers
- Scikit-learn
- OpenAI API
- PyPDF
- NumPy

## Features

- Loads multiple documents
- Supports PDF, TXT and Markdown
- Splits documents into chunks
- Generates semantic embeddings
- Retrieves relevant chunks
- Uses cosine similarity
- Generates answers using an LLM
- Displays source filenames
- Returns Not found when no relevant content is retrieved
- Includes prompt-injection awareness

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | / | Home |
| GET | /health | Health status |
| POST | /ask | Ask a document question |

## Installation

Install the required packages:

    py -m pip install -r requirements.txt

Add your OpenAI API key to the .env file.

## Train / Prepare

No separate model-training command is required.
The embedding model and document vectors are loaded
when the FastAPI application starts.

## Run the Application

    py -m uvicorn main:app --reload

## Swagger Documentation

Open:

http://127.0.0.1:8000/docs

## Example Question

What is the minimum attendance required?

Expected answer:
Students must maintain at least 75 percent attendance.

Source:
attendance_policy.txt