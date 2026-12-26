from io import BytesIO

from pypdf import PdfReader, PdfWriter
import json 
from pathlib import Path 

# Pages with less text than this are treated as scanned images
MIN_TEXT_CHARS = 20


def read_scanned_page(page):
    """Ask Gemini to transcribe a page that has no text layer."""

    # Imported here so normal PDFs do not need an API key
    from src.llm import transcribe_pdf

    writer = PdfWriter()
    writer.add_page(page)

    buffer = BytesIO()
    writer.write(buffer)

    return transcribe_pdf(buffer.getvalue())


def load_pdf(pdf_path):

    pdf_path = Path(pdf_path)

    # Check whether PDF exists
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    # Open PDF
    reader = PdfReader(pdf_path)

    # Store extracted information
    document_data = {
        "filename": pdf_path.name,
        "total_pages": len(reader.pages),
        "pages": []
    }
    
    print("Total pages:", len(reader.pages))
    # Extract text page by page
    for page_number, page in enumerate(reader.pages, start=1):
        print("Processing page:", page_number)

        # Layout mode keeps timetable columns on the same line
        text = page.extract_text(extraction_mode="layout") or ""

        if len(text.strip()) < MIN_TEXT_CHARS:
            print("No text layer, reading scanned page:", page_number)

            try:
                text = read_scanned_page(page)
            except Exception as error:
                print(f"WARNING: page {page_number} not read: {error}")

        document_data["pages"].append({
            "page_number": page_number,
            "text": text
            })
        
      

    return document_data


def save_processed_data(document_data, output_dir):

    output_dir = Path(output_dir)

    # Create directory if it doesn't exist
    output_dir.mkdir(parents=True, exist_ok=True)

    # Generate output filename
    filename = Path(document_data["filename"]).stem + ".json"

    output_path = output_dir / filename

    # Save extracted information
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(document_data, file, indent=4, ensure_ascii=False)

    print(f"Processed data saved at: {output_path}")


if __name__ == "__main__":

    pdf_path = "data/raw/sample.pdf"

    document_data = load_pdf(pdf_path)

    save_processed_data(document_data, "data/processed")

    print("PDF loading completed successfully!")
