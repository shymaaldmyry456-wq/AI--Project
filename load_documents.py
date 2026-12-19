

from langchain_community.document_loaders import PyPDFLoader

# 1. تحديد مكان ملف PDF
file_path = "documents/Selected-SWE-1_26-27_Lec04.pptx.pdf"

# 2. إنشاء PDF Loader
loader = PyPDFLoader(file_path)

# 3. قراءة الملف
pages = loader.load()

# 4. طباعة عدد الصفحات
print("PDF loaded successfully!")
print("Number of pages:", len(pages))

# 5. عرض محتوى أول صفحة
print("\nFirst Page Content:")
print(pages[0].page_content)
