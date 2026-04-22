// LangChain DocumentLoader → TextSplitter → OllamaEmbeddings → MemoryVectorStore

import "dotenv/config";
import { DirectoryLoader } from "langchain/document_loaders/fs/directory";
import { TextLoader } from "langchain/document_loaders/fs/text";
import { RecursiveCharacterTextSplitter } from "langchain/text_splitter";
import { OllamaEmbeddings } from "@langchain/ollama";
import { MemoryVectorStore } from "langchain/vectorstores/memory";
import { writeFileSync } from "fs";
import { CONFIG } from "./config.js";

async function main() {

  // ── STEP 1: LangChain DirectoryLoader 
  console.log("📂 Loading documents with LangChain DirectoryLoader...");
  const loader = new DirectoryLoader(CONFIG.dataPath, {
    ".txt": (path) => new TextLoader(path),
  });
  const docs = await loader.load();
  console.log(`   ✅ Loaded ${docs.length} document(s)`);
  docs.forEach((d) => console.log(`      - ${d.metadata.source}`));

  // ── STEP 2: LangChain RecursiveCharacterTextSplitter
  console.log("\n✂️  Splitting with LangChain RecursiveCharacterTextSplitter...");
  const splitter = new RecursiveCharacterTextSplitter({
    chunkSize: CONFIG.chunkSize,
    chunkOverlap: CONFIG.chunkOverlap,
  });
  const chunks = await splitter.splitDocuments(docs);
  console.log(`   ✅ Created ${chunks.length} chunks`);
  console.log(`   Chunk size: ${CONFIG.chunkSize} chars | Overlap: ${CONFIG.chunkOverlap} chars`);
  chunks.forEach((chunk) => (chunk.pageContent = chunk.pageContent.toLowerCase()));

  // ── STEP 3: LangChain OllamaEmbeddings
  console.log("\nInitializing LangChain OllamaEmbeddings...");
  console.log(`Model: ${CONFIG.embedModel} | URL: ${CONFIG.ollamaUrl}`);
  const embeddings = new OllamaEmbeddings({
    model: CONFIG.embedModel,
    baseUrl: CONFIG.ollamaUrl,
  });

  // ── STEP 4: LangChain MemoryVectorStore
  console.log("\nBuilding LangChain MemoryVectorStore...");
  const vectorStore = await MemoryVectorStore.fromDocuments(chunks, embeddings);

  // Save to disk as JSON
  writeFileSync(
    CONFIG.vectorStorePath + ".json",
    JSON.stringify(vectorStore.memoryVectors)
  );
  console.log(`✅ Vector store saved to: ${CONFIG.vectorStorePath}.json`);
  console.log(`📊 Total chunks indexed: ${chunks.length}`);
  console.log("\nDone!");
}

main().catch((err) => {
  console.error("❌ Error:", err.message);
  if (err.message.includes("ECONNREFUSED")) {
    console.error("💡 Make sure Ollama is running: ollama serve");
  }
});
