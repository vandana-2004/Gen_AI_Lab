import os
from langchain_community.llms import Cohere
from langchain_core.prompts import PromptTemplate
from langchain_google_community import GoogleDriveLoader


def load_text_from_google_drive(file_id):
    """
    Loads text from a Google Drive file.
    """
    loader = GoogleDriveLoader(file_ids=[file_id])  # ✅ FIXED
    documents = loader.load()

    if documents:
        return documents[0].page_content
    return ""


def summarize_text(text):
    """
    Uses Cohere API to summarize the given text.
    """
    cohere_api_key = os.getenv("COHERE_API_KEY")

    if not cohere_api_key:
        raise ValueError("Cohere API key not found.")

    llm = Cohere(cohere_api_key=cohere_api_key)

    prompt_template = PromptTemplate(
        input_variables=["text"],
        template="Summarize the following text:\n{text}\n\nSummary:"
    )

    prompt = prompt_template.format(text=text)
    summary = llm.invoke(prompt)

    return summary


if __name__ == "__main__":
    file_id = "YOUR_GOOGLE_DRIVE_FILE_ID"  # 🔴 Replace this

    try:
        text = load_text_from_google_drive(file_id)

        if text:
            summary = summarize_text(text)
            print("\n🔹 Summarized Text:\n")
            print(summary)
        else:
            print("❌ Failed to load text from Google Drive.")

    except Exception as e:   # ✅ FIXED
        print(f"❌ Error: {e}")