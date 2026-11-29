Put real filings here (they are git-ignored; do not commit copyrighted PDFs):

    data/docs/TCS.NS/annual_report_2024.pdf
    data/docs/INFY.NS/q2_fy25_earnings_call.pdf

Then:  python -m rag.ingest data/docs --doc-type annual_report

Where to get documents: company investor-relations pages, BSE/NSE corporate announcements,
SEC EDGAR (US companies). Scanned PDFs need OCR first.
