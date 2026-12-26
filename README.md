# College Document and Deadline Assistant

Students ask questions about exam form deadlines, timetables and notices.
Answers come from uploaded college PDFs, with file name and page number.

## Run

    python -m venv venv
    venv\\Scripts\\activate        # Windows
    pip install -r requirements.txt
    copy .env.example .env        # then put your key and password in .env
    streamlit run frontend/app.py

Open "Upload PDFs" and add the notices.

## Notes

- Upload a revised notice under the SAME file name to replace the old one,
  or delete the old one on the Documents page.
- Scanned pages are read by Gemini.
- Upload only public college documents: their text is sent to Gemini.
