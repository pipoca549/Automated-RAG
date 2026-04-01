from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_chroma import Chroma
from sympy import true
from main import storage_path

# Initialize embeddings and load the existing vector database created in the ingestion script
ai_embedding = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
db = Chroma(persist_directory=storage_path,embedding_function=ai_embedding)
# Set up the retriever to find relevant document chunks based on user queries
retriever = db.as_retriever()

#setup of the LLM, temperature set to ensure it gives us accurate answers and not steering off track
temperature = 0.1
model_used = ChatGoogleGenerativeAI(model="gemini-2.5-flash",temperature=temperature)

# Define the prompt template to strictly ground the AI's answer in the provided context
ai_prompt = ChatPromptTemplate.from_template("Answer this question: {question} based on this context: {context}")

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

#rag chain
# 1. Prepare data (retrieve context + pass through the question)
# 2. Format the prompt
# 3. Invoke the model
# 4. Parse the result into a clean string
rag_chain = ({"context": retriever | format_docs, "question": RunnablePassthrough()}| ai_prompt| model_used| StrOutputParser())

#allows us to ask it as many questions as we want until we explicitly tell it to stop
while true:
    prompt = input("Ask me anything ")
    if prompt == "stop":
        break
    print(rag_chain.invoke(prompt))