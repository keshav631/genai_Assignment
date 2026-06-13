import streamlit as st

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains import RetrievalQA

# Load PDF
loader = PyPDFLoader("notes.pdf")
documents = loader.load()

# Split PDF into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

docs = text_splitter.split_documents(documents)

# Embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Vector Database
db = FAISS.from_documents(docs, embeddings)

retriever = db.as_retriever(search_kwargs={"k": 3})

# Gemini Model
llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash",
    google_api_key=" "
)

# RAG Chain
qa = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever
)

# Streamlit UI
st.title("📚 RAG Chatbot")

question = st.text_input("Ask Question")

if st.button("Submit"):
    answer = qa.run(question)
    st.write(answer)