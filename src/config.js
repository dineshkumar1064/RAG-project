// src/config.js
// Central configuration for the 100% LangChain RAG system

export const CONFIG = {
  // Llama 3.3 via Groq for answer generation
  chatModel: "llama-3.3-70b-versatile",

  // Ollama local embedding model
  embedModel: "nomic-embed-text",
  ollamaUrl: "http://localhost:11434",

  // Vector store save path
  vectorStorePath: "./vector_store",

  // Retrieval settings
  retrievalTopK: 3,

  // Text splitting
  chunkSize: 500,
  chunkOverlap: 50,

  // Documents folder
  dataPath: "./data",
};
