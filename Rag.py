from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS     
from langchain_community.embeddings import HuggingFaceEmbeddings 
from langchain.chains import RetrievalQA 
import os   
from dotenv import load_dotenv
import streamlit as st  
import tempfile

load_dotenv()

google_api=os.environ['GOOGLE_API_KEY']

llm=ChatGoogleGenerativeAI(google_api_key=google_api,model="gemini-2.5-flash")


st.title("PDF Q&A with RAG")



pdf_file=st.file_uploader("Upload a file",type=['pdf'])
if pdf_file:
    
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(pdf_file.read())
        file_path = tmp_file.name

    loader=PyPDFLoader(file_path)
    docs=loader.load()
    
    text_splitter=RecursiveCharacterTextSplitter(chunk_size=500,chunk_overlap=50)
    chunks=text_splitter.split_documents(docs)
    
    
    embeddings=HuggingFaceEmbeddings(model_name="all-MiniLM-L6-V2")
    vectorstores=FAISS.from_documents(chunks,embeddings)
    
    
    retriever=vectorstores.as_retriever()
    qa_chain=RetrievalQA.from_chain_type(llm=llm,retriever=retriever)
    
    
    if qa_chain:
        response=qa_chain.run(qa_chain)
        st.write(response)

