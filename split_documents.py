

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. Load the PDF
file_path = "C:/Users/SoftLaptop/Downloads/selected_topics_materials/Selected-SWE-1_26-27_Lec04.pptx.pdf"

loader = PyPDFLoader(file_path)
pages = loader.load()

# 2. Create Text Splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

# 3. Split documents into chunks
chunks = text_splitter.split_documents(pages)

# 4. Print results
print("Text splitting completed successfully!")
print("Total pages:", len(pages))
print("Total chunks:", len(chunks))

# 5. Display first chunk
print("\nFirst Chunk:")
print(chunks[0].page_content)

print("\nChunk Metadata:")
print(chunks[0].metadata)
