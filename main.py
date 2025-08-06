import os
from dotenv import load_dotenv
load_dotenv()
from llama_index.llms.groq import Groq
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core import Settings, VectorStoreIndex, SimpleDirectoryReader
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.core.chat_engine import CondensePlusContextChatEngine

# ─── 1. Configure Groq LLM & Embeddings ───────────────────────────────
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
llm = Groq(model="llama3-8b-8192")
embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")
Settings.llm = llm
Settings.embed_model = embed_model

# ─── 2. Load & index documents ────────────────────────────────────────
documents = SimpleDirectoryReader(input_dir="data/").load_data()
index = VectorStoreIndex.from_documents(documents)

# ─── 3. Set up memory + chat engine ────────────────────────────────────
# Keep up to ~4 500 tokens of past dialogue
memory = ChatMemoryBuffer.from_defaults(token_limit=4500)

# Combine retriever, memory, and LLM into a chat engine
chat_engine = CondensePlusContextChatEngine.from_defaults(
    index.as_retriever(), memory=memory, llm=llm
)


# ─── 4. REPL loop using chat with memory ───────────────────────────────
def main():
    print("🤖 Stateful Groq-powered RAG Bot is ready! Type a question (or 'exit'):\n")
    while True:
        user_input = input("🔍 You: ")
        if user_input.lower() in ("exit", "quit"):
            break
        response = chat_engine.chat(user_input)
        print("\n💡 Bot:", response, "\n")


if __name__ == "__main__":
    main()
