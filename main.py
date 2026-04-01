import os
from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

#load the environment
load_dotenv()

source_path = "Data/"
storage_path = "chroma_db"

def process_animal_data():
    #allows the directory loader to access the data about the animals
    my_loader = DirectoryLoader(source_path, glob="*.txt", loader_cls=TextLoader)
    documentor = my_loader.load()

    #Use RecursiveCharacterTextSplitter to preserve semantic context across chunks
    recursive_splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    chunks = recursive_splitter.split_documents(documentor)

    #Log chunk count to verify the splitting process
    print(f"Loaded {len(chunks)} chunks")

    return chunks

chunks = process_animal_data()

def create_vector_db(chunks):
    # Google's embedding model translates human text into numerical vectors
    ai_embedding = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    # Create and save the DB to disk so it can be queried by our chatbot script
    digital_library = Chroma.from_documents(documents=chunks,embedding=ai_embedding,persist_directory=storage_path)

    print("vector db created")

    return digital_library

create_vector_db(chunks)