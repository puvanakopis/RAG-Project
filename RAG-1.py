import os
from dotenv import load_dotenv, find_dotenv

_ = load_dotenv(find_dotenv())
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

print("OpenAI API Key Load:", bool(OPENAI_API_KEY))



# -------------- Load the PDF --------------
from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("./Introduction_To_AI.pdf")
documents = loader.load()



# -------------- Split into chunks--------------
from langchain.text_splitter import RecursiveCharacterTextSplitter

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,  
    chunk_overlap=200
)
docs = text_splitter.split_documents(documents)



# -------------- embeddings & store in Chroma--------------
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma


# Use HuggingFace embeddings instead of OpenAI
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

persist_directory = "./chroma_db"

vectorstore = Chroma.from_documents(
    documents=docs,
    embedding=embeddings,
    persist_directory=persist_directory
)

vectorstore.persist()
print("Data stored in ChromaDB")