import os
import sys
import requests
import pdfplumber

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.chains import RetrievalQA

# Download IPC PDF
IPC_URL = "https://www.mha.gov.in/sites/default/files/IPAct_1860.pdf"
IPC_FILE = "Indian_Penal_Code.pdf"


def download_pdf(url, filename):
    print("Downloading Indian Penal Code document...")
    try:
        response = requests.get(url, stream=True)
        response.raise_for_status()

        with open(filename, "wb") as f:
            for chunk in response.iter_content(1024):
                f.write(chunk)

        print("Download complete.")

    except requests.RequestException as e:
        print(f"Error downloading PDF: {e}")
        sys.exit(1)


if not os.path.exists(IPC_FILE):
    download_pdf(IPC_URL, IPC_FILE)


# Extract text
def extract_text_from_pdf(pdf_path):
    try:
        with pdfplumber.open(pdf_path) as pdf:
            text = "\n".join(
                [page.extract_text() for page in pdf.pages if page.extract_text()]
            )
        return text

    except Exception as e:
        print(f"Error extracting text: {e}")
        sys.exit(1)


print("Extracting text from the IPC document...")
ipc_text = extract_text_from_pdf(IPC_FILE)

if not ipc_text:
    print("Error: Failed to extract text.")
    sys.exit(1)


# Split text
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=100
)

ipc_chunks = text_splitter.split_text(ipc_text)


# Create vector DB
embeddings = OpenAIEmbeddings()
vector_store = FAISS.from_texts(ipc_chunks, embedding=embeddings)


# Load LLM
chat_model = ChatOpenAI(model="gpt-4o-mini")  # ✅ cheaper & updated


# Create QA chain
qa_chain = RetrievalQA.from_chain_type(
    llm=chat_model,
    retriever=vector_store.as_retriever(),
    chain_type="stuff"
)


# Chatbot
def ipc_chatbot():
    print("\n📘 Indian Penal Code Chatbot (type 'exit' to quit)")

    while True:
        query = input("\nAsk a question: ").strip()

        if query.lower() == "exit":
            print("Goodbye!")
            sys.exit(0)

        response = qa_chain.invoke({"query": query})  # ✅ updated
        print("\n🤖 IPC Chatbot:", response["result"])


if __name__ == "__main__":
    ipc_chatbot()