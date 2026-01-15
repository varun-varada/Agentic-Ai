import os
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
# from langchain.document_loaders import PyPDFLoader
from langchain_community.document_loaders import PyPDFLoader

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import FAISS
from langchain.chains import RetrievalQA

# Load env
load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# Gemini LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-pro",
    google_api_key=GOOGLE_API_KEY,
    temperature=0.3
)

# 1️⃣ Load PDF
loader = PyPDFLoader("sample.pdf")
docs = loader.load()

# 2️⃣ Split text
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)
chunks = splitter.split_documents(docs)

# 3️⃣ Create embeddings + vector store
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/embedding-001",
    google_api_key=GOOGLE_API_KEY
)

vectorstore = FAISS.from_documents(chunks, embeddings)

# 4️⃣ RAG Chain
rag_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=vectorstore.as_retriever(),
    return_source_documents=True
)

# 5️⃣ Hybrid Logic
def hybrid_answer(question: str):
    rag_response = rag_chain(question)

    # If relevant context exists → RAG answer
    if rag_response["source_documents"]:
        return {
            "mode": "RAG",
            "answer": rag_response["result"]
        }
    else:
        # Fallback to pure Gemini
        response = llm.invoke(question)
        return {
            "mode": "LLM",
            "answer": response.content
        }

# 6️⃣ Test Loop
while True:
    query = input("\nAsk a question (type 'exit' to quit): ")
    if query.lower() == "exit":
        break

    result = hybrid_answer(query)
    print(f"\n🔹 Mode: {result['mode']}")
    print(f"🔹 Answer:\n{result['answer']}")
