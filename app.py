import json
import os
import sys
import boto3
import streamlit as st

##using Amazon Titan Embedding Model for generating embeddings
from langchain_community.embeddings import BedrockEmbeddings
from langchain_aws import BedrockLLM
##libraries fro data ingestion
import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFDirectoryLoader

##Vector Embeddings And Vector Storage
from langchain_community.vectorstores import FAISS
## LLM Models
from langchain_core.prompts import PromptTemplate
from langchain_classic.chains import RetrievalQA

##Bedrock Client
bedrock=boto3.client(service_name="bedrock-runtime", region_name="us-east-1")
bedrock_embeddings=BedrockEmbeddings(model_id="amazon.titan-embed-text-v2:0", client=bedrock)
##Data Ingestion
def data_ingestion():
    loader=PyPDFDirectoryLoader("Data")
    documents=loader.load()
    text_splitter=RecursiveCharacterTextSplitter(chunk_size=10000,
                                                chunk_overlap=1000)
    docs=text_splitter.split_documents(documents)
    return docs
##Vector Embeddings and Vector Store

def get_vector_store(docs):
    vectorstore_faiss=FAISS.from_documents(
        docs,
        bedrock_embeddings
    )
    vectorstore_faiss.save_local("faiss_index")
def llama3_model():
    llm=BedrockLLM(model_id="meta.llama3-70b-instruct-v1:0",client=bedrock,
                model_kwargs={"max_gen_len": 512})
    return llm

prompt_template="""
You are a helpful and knowledgeable assistant. Use the following pieces of retrieved context to answer the user's question. 

Guidelines:
- Answer strictly based on the provided context.
- If the context does not contain enough information to answer, say "I don't have enough information in the provided documents to answer this question."
- Do not make up or hallucinate any information.
- Be concise but thorough.
- If relevant, mention which part of the document your answer is based on.

Context:
{context}

Question: {question}

Assistant:"""

PROMPT=PromptTemplate(
    template=prompt_template, input_variables=['context','question']
)
def get_response_llm(llm, vectorstore_faiss, query):
    qa=RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vectorstore_faiss.as_retriever(
            search_type='similarity', search_kwargs={"k":3}
        ),
        return_source_documents=True,
        chain_type_kwargs={"prompt":PROMPT}
    )
    answer=qa({"query":query})
    return answer['result']

def main():
    st.set_page_config("Chat with Henry")
    st.header("Chat with Henry using AWS bedrock")
    user_question=st.text_input("Ask a Question about Henry")
    with st.sidebar:
        st.title("Update or Create Vector Store:")

        if st.button("Vectors Update"):
            with st.spinner("Processing..."):
                docs=data_ingestion()
                get_vector_store(docs)
                st.success("Done")
    if st.button("Llama Output"):
        with st.spinner("Processing..."):
            faiss_index=FAISS.load_local("faiss_index", bedrock_embeddings, allow_dangerous_deserialization=True)
            llm=llama3_model()
            st.write(get_response_llm(llm, faiss_index, user_question))
            st.success("Done")
if __name__=="__main__":
    main()