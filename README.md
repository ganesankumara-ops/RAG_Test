# Local RAG website

A small document-question-answering website that runs on your computer. Uploaded files, extracted text, and retrieval are stored locally in the `data` folder. Answers use the configured OpenRouter model; matching excerpts are sent to OpenRouter for generation.

## Run on Windows

1. Install Python 3.10+.
2. Enter your OpenRouter API key in `AI_API_KEY` in `api_key.env`.
3. Double-click `run.bat`. The first run creates a virtual environment and installs the app dependencies.
4. Open <http://127.0.0.1:8000>.

Edit `api_key.env` to choose a model or API-compatible service. It is a separate, local configuration file; for OpenRouter, enter your key in `AI_API_KEY`. The default endpoint and model are configured for OpenRouter:

```env
AI_API_KEY=your-openrouter-key
AI_BASE_URL=https://openrouter.ai/api/v1
AI_MODEL=openai/gpt-4o
```

Supported inputs: TXT, Markdown, PDF, and DOCX uploads (10 MB per file), or a public HTTP/HTTPS web page URL (HTML up to 2 MB). Web page content is fetched and indexed locally. Only public web hosts on standard HTTP/HTTPS ports are accepted; JavaScript-only pages are not rendered. PDFs need selectable text, and scanned-image OCR is not included. To remove the local document index, stop the app and delete the `data` folder.
