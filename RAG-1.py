# ---------------- Load Gemini ----------------
import os
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
print("API Key Loaded:", bool(GEMINI_API_KEY))
genai.configure(api_key=GEMINI_API_KEY)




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

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

persist_directory = "./chroma_db"

vectorstore = Chroma.from_documents(
    documents=docs,
    embedding=embeddings,
    persist_directory=persist_directory
)

vectorstore.persist()
print("Data stored in ChromaDB")




# -------------- Query with Gemini AI--------------
def query_with_gemini(question: str, top_k: int = 3):

    results = vectorstore.similarity_search(question, k=top_k)
    if not results:
        return "No data"
    
    context = " ".join([doc.page_content for doc in results])
    
    prompt = f"""You are an AI assistant. Use the following context to answer the question.
            Context: {context}
            Question: {question}"""
    
    model = genai.GenerativeModel()
    response = model.generate_content(prompt)    
    return response.text.strip()




# ---------------- main Function ----------------
if __name__ == "__main__":
    question = "What is Artificial Intelligence?"
    answer = query_with_gemini(question)
    print("Question:", question)
    print("Answer:", answer)