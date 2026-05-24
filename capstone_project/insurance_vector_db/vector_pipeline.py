# ============================================================
# INSURANCE DOCUMENT VECTOR PIPELINE
# USING HUGGINGFACE EMBEDDINGS + FAISS
# ============================================================

# INSTALL:
# pip install langchain faiss-cpu sentence-transformers
# pip install langchain-community langchain-huggingface
# pip install pandas pypdf python-dotenv

import os
import glob
import pandas as pd

from dotenv import load_dotenv
load_dotenv()

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_core.documents import Document

from langchain_huggingface import HuggingFaceEmbeddings

from langchain_community.vectorstores import FAISS


# ============================================================
# CONFIG
# ============================================================

DATA_FOLDER = "data"
VECTOR_DB_PATH = "insurance_vector_db"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# Best free embedding model
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"


# ============================================================
# LOAD PDF DOCUMENTS
# ============================================================

def load_pdf_documents():

    documents = []

    pdf_files = glob.glob(f"{DATA_FOLDER}/pdf/*.pdf")

    for pdf_file in pdf_files:

        print(f"Loading PDF: {pdf_file}")

        loader = PyPDFLoader(pdf_file)

        pdf_docs = loader.load()

        documents.extend(pdf_docs)

    return documents


# ============================================================
# LOAD CSV DOCUMENTS
# ============================================================

def load_csv_documents():

    documents = []

    csv_files = glob.glob(f"{DATA_FOLDER}/csv/*.csv")

    for csv_file in csv_files:

        print(f"Loading CSV: {csv_file}")

        df = pd.read_csv(csv_file)

        for index, row in df.iterrows():

            row_text = "\n".join(
                [f"{col}: {row[col]}" for col in df.columns]
            )

            doc = Document(
                page_content=row_text,
                metadata={
                    "source": csv_file,
                    "row": index
                }
            )

            documents.append(doc)

    return documents


# ============================================================
# SPLIT DOCUMENTS
# ============================================================

def split_documents(documents):

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    chunks = text_splitter.split_documents(documents)

    return chunks


# ============================================================
# CREATE VECTOR DATABASE
# ============================================================

def create_vector_db(chunks):

    print("Loading HuggingFace embedding model...")

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

    print("Creating FAISS vector store...")

    vectorstore = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    vectorstore.save_local(VECTOR_DB_PATH)

    print(f"Vector DB saved at: {VECTOR_DB_PATH}")


# ============================================================
# MAIN
# ============================================================

def ingest():

    print("Loading PDFs...")
    pdf_docs = load_pdf_documents()

    print("Loading CSVs...")
    csv_docs = load_csv_documents()

    all_documents = pdf_docs + csv_docs

    print(f"Total documents loaded: {len(all_documents)}")

    print("Splitting documents...")
    chunks = split_documents(all_documents)

    print(f"Total chunks created: {len(chunks)}")

    create_vector_db(chunks)

    print("DONE!")


