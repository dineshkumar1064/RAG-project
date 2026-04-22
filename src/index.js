import "dotenv/config";
import readline from "readline";
import { readFileSync } from "fs";
import { OllamaEmbeddings } from "@langchain/ollama";
import { MemoryVectorStore } from "langchain/vectorstores/memory";
import { ChatGroq } from "@langchain/groq";
import { ChatPromptTemplate, MessagesPlaceholder } from "@langchain/core/prompts";
import { StringOutputParser } from "@langchain/core/output_parsers";
import { RunnableSequence } from "@langchain/core/runnables";
import { HumanMessage, AIMessage } from "@langchain/core/messages";
import { CONFIG } from "./config.js";

async function main() {
  if (!process.env.GROQ_API_KEY) {
    throw new Error("GROQ_API_KEY not set in .env file");
  }

//Load vector store
  let vectorStore;
  try {
    console.log("📦 Loading LangChain MemoryVectorStore...");
    const embeddings = new OllamaEmbeddings({
      model: CONFIG.embedModel,
      baseUrl: CONFIG.ollamaUrl,
    });
    const data = JSON.parse(readFileSync(CONFIG.vectorStorePath + ".json", "utf-8"));
    vectorStore = new MemoryVectorStore(embeddings);
    vectorStore.memoryVectors = data;
    console.log("✅ Vector store loaded!\n");
  } catch (err) {
    console.error("❌ Vector store not found. Run: npm run ingest");
    console.error(err.message);
    process.exit(1);
  }

//LangChain Retriever
  const retriever = vectorStore.asRetriever({
    k: CONFIG.retrievalTopK,
    searchType: "similarity",
  });

//LangChain ChatGroq
  const llm = new ChatGroq({
    apiKey: process.env.GROQ_API_KEY,
    model: CONFIG.chatModel,
    temperature: 0.4,
    streaming: true,
  });

//LangChain Prompt with chat history
  const prompt = ChatPromptTemplate.fromMessages([
    [
      "system",
      `You are a helpful AI assistant powered by Llama 3.3.
Answer questions using the retrieved context below.
If not in context, Just say "I don't know".
Be concise and friendly.

Retrieved Context:
{context}`,
    ],
    new MessagesPlaceholder("history"),
    ["human", "{question}"],
  ]);

  // ── LangChain LCEL RAG Chain ─────────────────────────────────────────────
  const ragChain = RunnableSequence.from([
    prompt,
    llm,
    new StringOutputParser(),
  ]);

  const history = [];
  const rl = readline.createInterface({
    input: process.stdin,
    output: process.stdout,
  });

  console.log("RAG Chat");
  console.log("   LangChain + Llama 3.3 (Groq) + nomic-embed-text (Ollama)");
  console.log("═".repeat(60));
  console.log('Commands: "clear" = reset history | "exit" = quit\n');

  const ask = () => {
    rl.question("You: ", async (input) => {
      const question = input.trim();
      if (!question) return ask();

      if (question.toLowerCase() === "exit") {
        console.log("\nGoodbye!");
        rl.close();
        return;
      }

      if (question.toLowerCase() === "clear") {
        history.length = 0;
        console.log("Chat history cleared!\n");
        return ask();
      }

      try {
        process.stdout.write("\nLlama: ");

//Retrieve relevant chunks via LangChain retriever
        const docs = await retriever.invoke(question.toLowerCase());
        const context = docs.map((d) => d.pageContent).join("\n\n");

        // Stream response via LangChain chain
        const stream = await ragChain.stream({
          context,
          history,
          question,
        });

        let fullResponse = "";
        for await (const chunk of stream) {
          process.stdout.write(chunk);
          fullResponse += chunk;
        }
        console.log("\n");

// Save to history using LangChain message classes
        history.push(new HumanMessage(question));
        history.push(new AIMessage(fullResponse));

// Keep last 10 messages only
        if (history.length > 10) history.splice(0, 2);

      } catch (err) {
        console.error("\n❌ Error:", err.message);
        if (err.message.includes("ECONNREFUSED")) {
          console.error("Make sure Ollama is running: ollama serve\n");
        }
      }

      ask();
    });
  };

  ask();
}

main().catch(console.error);
