import http.client
import ipaddress
import json
import os
import re
import sqlite3
import socket
import ssl
import urllib.error
import urllib.request
from contextlib import closing
from datetime import datetime, timezone
from email.message import Message
from io import BytesIO
from pathlib import Path
from urllib.parse import urljoin, urlsplit, urlunsplit
from zipfile import ZipFile
from xml.etree import ElementTree
from html.parser import HTMLParser

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from pypdf import PdfReader


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DATABASE = DATA_DIR / "rag.sqlite3"
CONFIG_FILE = ROOT / "api_key.env"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_WEB_PAGE_BYTES = 2 * 1024 * 1024
MAX_WEB_REDIRECTS = 5
ALLOWED_EXTENSIONS = {".txt", ".md", ".pdf", ".docx"}

app = FastAPI(title="Local RAG")
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")


def load_config():
    config = {}
    if CONFIG_FILE.exists():
        for line in CONFIG_FILE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            config[key.strip()] = value.strip().strip("\"'")
    return config


def setting(name, default=""):
    return os.environ.get(name) or load_config().get(name) or default


def connect_db():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(DATABASE)
    db.row_factory = sqlite3.Row
    return db


def initialize_db():
    with closing(connect_db()) as db, db:
        db.execute(
            """CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                created_at TEXT NOT NULL
            )"""
        )
        db.execute(
            """CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                content TEXT NOT NULL
            )"""
        )
        db.execute(
            """CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                chunk_id UNINDEXED,
                file_name,
                content
            )"""
        )
        db.execute("PRAGMA foreign_keys = ON")


def extract_text(filename, content):
    extension = Path(filename).suffix.lower()
    try:
        if extension in {".txt", ".md"}:
            return content.decode("utf-8-sig")
        if extension == ".pdf":
            return "\n".join(page.extract_text() or "" for page in PdfReader(BytesIO(content)).pages)
        if extension == ".docx":
            namespace = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
            with ZipFile(BytesIO(content)) as archive:
                root = ElementTree.fromstring(archive.read("word/document.xml"))
            paragraphs = []
            for paragraph in root.iter(f"{namespace}p"):
                text = "".join(node.text or "" for node in paragraph.iter(f"{namespace}t"))
                if text:
                    paragraphs.append(text)
            return "\n".join(paragraphs)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not read {filename}: {exc}") from exc
    raise HTTPException(status_code=400, detail="Supported files are TXT, Markdown, PDF, and DOCX.")


def split_chunks(text, size=1200, overlap=200):
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start + size // 2, end)
            if boundary > start:
                end = boundary
        chunks.append(text[start:end].strip())
        if end == len(text):
            break
        start = max(end - overlap, start + 1)
    return [chunk for chunk in chunks if chunk]


def save_document(db, name, text):
    chunks = split_chunks(text)
    if not chunks:
        raise HTTPException(status_code=400, detail=f"No readable text found in {name}.")
    cursor = db.execute(
        "INSERT INTO documents (name, created_at) VALUES (?, ?)",
        (name, datetime.now(timezone.utc).isoformat()),
    )
    document_id = cursor.lastrowid
    for chunk in chunks:
        chunk_cursor = db.execute(
            "INSERT INTO chunks (document_id, content) VALUES (?, ?)",
            (document_id, chunk),
        )
        db.execute(
            "INSERT INTO chunks_fts (chunk_id, file_name, content) VALUES (?, ?, ?)",
            (chunk_cursor.lastrowid, name, chunk),
        )
    return {"id": document_id, "name": name, "chunk_count": len(chunks)}


class _PinnedHTTPConnection(http.client.HTTPConnection):
    def __init__(self, host, port, address):
        super().__init__(host, port, timeout=10)
        self.address = address

    def connect(self):
        self.sock = socket.create_connection((self.address, self.port), self.timeout)


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    def __init__(self, host, port, address):
        super().__init__(host, port, timeout=10, context=ssl.create_default_context())
        self.address = address

    def connect(self):
        sock = socket.create_connection((self.address, self.port), self.timeout)
        self.sock = self._context.wrap_socket(sock, server_hostname=self.host)


def _public_addresses(host, port):
    try:
        entries = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise HTTPException(status_code=400, detail=f"Could not resolve web page host: {host}") from exc

    addresses = []
    for entry in entries:
        address = entry[4][0].split("%", 1)[0]
        try:
            parsed_address = ipaddress.ip_address(address)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Web page host resolved to an invalid address.") from exc
        if not parsed_address.is_global:
            raise HTTPException(status_code=400, detail="Only publicly reachable web pages are allowed.")
        if address not in addresses:
            addresses.append(address)
    if not addresses:
        raise HTTPException(status_code=400, detail="Web page host did not resolve to a public address.")
    return addresses


def fetch_web_page(url):
    current_url = url
    for redirect_count in range(MAX_WEB_REDIRECTS + 1):
        try:
            parsed = urlsplit(current_url)
            port = parsed.port
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Enter a valid web page URL.") from exc
        if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password:
            raise HTTPException(status_code=400, detail="Enter a public HTTP or HTTPS page URL.")
        host_value = parsed.hostname.rstrip(".")
        try:
            host = ipaddress.ip_address(host_value).compressed
        except ValueError:
            try:
                host = host_value.encode("idna").decode("ascii").lower()
            except UnicodeError as exc:
                raise HTTPException(status_code=400, detail="Enter a valid web page hostname.") from exc
        port = port or (443 if parsed.scheme == "https" else 80)
        if port != (443 if parsed.scheme == "https" else 80):
            raise HTTPException(status_code=400, detail="Only standard HTTP and HTTPS ports are allowed.")

        address = _public_addresses(host, port)[0]
        if parsed.scheme == "https":
            connection = _PinnedHTTPSConnection(host, port, address)
        else:
            connection = _PinnedHTTPConnection(host, port, address)
        path = urlunsplit(("", "", parsed.path or "/", parsed.query, ""))
        host_header = f"[{host}]" if ":" in host else host
        try:
            connection.request(
                "GET",
                path,
                headers={
                    "Host": host_header,
                    "User-Agent": "LocalRAG/1.0",
                    "Accept": "text/html, application/xhtml+xml",
                    "Accept-Encoding": "identity",
                    "Connection": "close",
                },
            )
            response = connection.getresponse()
            if 300 <= response.status < 400:
                location = response.getheader("Location")
                if not location or redirect_count == MAX_WEB_REDIRECTS:
                    raise HTTPException(status_code=400, detail="Web page redirected too many times.")
                current_url = urljoin(current_url, location)
                continue
            if response.status != 200:
                raise HTTPException(
                    status_code=400,
                    detail=f"Web page returned HTTP {response.status}.",
                )
            content_type = response.getheader("Content-Type", "")
            content_info = Message()
            content_info["content-type"] = content_type
            if content_info.get_content_type() not in {"text/html", "application/xhtml+xml"}:
                raise HTTPException(status_code=415, detail="The URL did not return an HTML web page.")
            if response.getheader("Content-Encoding", "identity").lower() not in {"", "identity"}:
                raise HTTPException(status_code=415, detail="Compressed web page responses are not supported.")
            content_length = response.getheader("Content-Length")
            if content_length:
                try:
                    if int(content_length) > MAX_WEB_PAGE_BYTES:
                        raise HTTPException(status_code=413, detail="Web page exceeds the 2 MB limit.")
                except ValueError:
                    raise HTTPException(status_code=400, detail="Web page returned an invalid content length.")
            content = response.read(MAX_WEB_PAGE_BYTES + 1)
            if len(content) > MAX_WEB_PAGE_BYTES:
                raise HTTPException(status_code=413, detail="Web page exceeds the 2 MB limit.")
            charset = content_info.get_content_charset() or "utf-8"
            try:
                html = content.decode(charset, errors="replace")
            except LookupError as exc:
                raise HTTPException(status_code=400, detail="Web page uses an unsupported text encoding.") from exc
            return current_url, html
        except (OSError, http.client.HTTPException, ssl.SSLError) as exc:
            raise HTTPException(status_code=502, detail=f"Could not fetch web page: {exc}") from exc
        finally:
            connection.close()
    raise HTTPException(status_code=400, detail="Web page redirected too many times.")


class _ReadableHTML(HTMLParser):
    IGNORED_TAGS = {"head", "script", "style", "noscript", "svg", "nav", "footer", "header", "aside", "form"}
    BLOCK_TAGS = {"address", "article", "blockquote", "br", "div", "h1", "h2", "h3", "h4", "li", "p", "section"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.ignored = []

    def handle_starttag(self, tag, attrs):
        if self.ignored:
            if tag in self.IGNORED_TAGS:
                self.ignored.append(tag)
            return
        if tag in self.IGNORED_TAGS:
            self.ignored.append(tag)
        elif tag in self.BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if self.ignored:
            if tag == self.ignored[-1]:
                self.ignored.pop()
            return
        if tag in self.BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.ignored:
            self.parts.append(data)


def search_chunks(question, limit=5):
    words = re.findall(r"[\w'-]+", question, flags=re.UNICODE)
    if not words:
        return []
    match_query = " OR ".join('"' + word.replace('"', '""') + '"' for word in words[:20])
    with closing(connect_db()) as db, db:
        return db.execute(
            """SELECT chunks_fts.file_name, chunks_fts.content
               FROM chunks_fts
               WHERE chunks_fts MATCH ?
               ORDER BY bm25(chunks_fts)
               LIMIT ?""",
            (match_query, limit),
        ).fetchall()


def generate_answer(question, context):
    base_url = setting("AI_BASE_URL", "http://localhost:11434/v1").rstrip("/")
    model = setting("AI_MODEL", "llama3.2")
    api_key = setting("AI_API_KEY")
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Answer the user's question using only the supplied document excerpts. "
                    "If the excerpts do not contain the answer, say that you could not find it "
                    "in the uploaded documents. Cite sources using their filenames."
                ),
            },
            {"role": "user", "content": f"Document excerpts:\n{context}\n\nQuestion: {question}"},
        ],
        "temperature": 0.2,
        "max_tokens": 1000,
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if (urlsplit(base_url).hostname or "").endswith("openrouter.ai"):
        headers["HTTP-Referer"] = "http://127.0.0.1:8000"
        headers["X-Title"] = "Local RAG"
    request = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            result = json.loads(response.read().decode("utf-8"))
        return result["choices"][0]["message"]["content"]
    except urllib.error.HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="replace")
        raise HTTPException(
            status_code=502,
            detail=f"AI service returned HTTP {exc.code}: {error_body[:500]}",
        ) from exc
    except urllib.error.URLError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Could not connect to the AI service at {base_url}: {exc.reason}",
        ) from exc
    except (KeyError, IndexError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=502, detail="AI service returned an unexpected response.") from exc


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


class WebPageRequest(BaseModel):
    url: str = Field(min_length=1, max_length=2048)


@app.on_event("startup")
def startup():
    initialize_db()


@app.get("/")
def home():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/documents")
def list_documents():
    with closing(connect_db()) as db, db:
        rows = db.execute(
            """SELECT documents.id, documents.name, documents.created_at,
                      COUNT(chunks.id) AS chunk_count
               FROM documents LEFT JOIN chunks ON chunks.document_id = documents.id
               GROUP BY documents.id ORDER BY documents.id DESC"""
        ).fetchall()
    return [dict(row) for row in rows]


@app.post("/api/documents")
def upload_documents(files: list[UploadFile] = File(...)):
    if not files:
        raise HTTPException(status_code=400, detail="Choose at least one file.")
    added = []
    with closing(connect_db()) as db, db:
        for upload in files:
            filename = Path(upload.filename or "").name
            if Path(filename).suffix.lower() not in ALLOWED_EXTENSIONS:
                raise HTTPException(status_code=400, detail=f"Unsupported file type: {filename}")
            content = upload.file.read(MAX_UPLOAD_BYTES + 1)
            if len(content) > MAX_UPLOAD_BYTES:
                raise HTTPException(status_code=413, detail=f"{filename} exceeds the 10 MB limit.")
            text = extract_text(filename, content)
            chunks = split_chunks(text)
            if not chunks:
                raise HTTPException(status_code=400, detail=f"No readable text found in {filename}.")
            added.append(save_document(db, filename, text))
    return {"documents": added}


@app.post("/api/webpages")
def add_webpage(request: WebPageRequest):
    final_url, html = fetch_web_page(request.url.strip())
    parser = _ReadableHTML()
    parser.feed(html)
    parser.close()
    text = "\n".join(parser.parts)
    parsed_url = urlsplit(final_url)
    name = f"Web: {parsed_url.netloc}{parsed_url.path or '/'}"[:500]
    with closing(connect_db()) as db, db:
        document = save_document(db, name, text)
    return {"document": document}


@app.delete("/api/documents/{document_id}")
def delete_document(document_id: int):
    with closing(connect_db()) as db, db:
        chunk_ids = [
            row["id"]
            for row in db.execute("SELECT id FROM chunks WHERE document_id = ?", (document_id,))
        ]
        if not chunk_ids:
            exists = db.execute("SELECT 1 FROM documents WHERE id = ?", (document_id,)).fetchone()
            if not exists:
                raise HTTPException(status_code=404, detail="Document not found.")
        db.executemany("DELETE FROM chunks_fts WHERE chunk_id = ?", [(chunk_id,) for chunk_id in chunk_ids])
        db.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))
        db.execute("DELETE FROM documents WHERE id = ?", (document_id,))
    return {"deleted": document_id}


@app.post("/api/ask")
def ask(request: AskRequest):
    results = search_chunks(request.question)
    if not results:
        raise HTTPException(
            status_code=404,
            detail="No matching document text found. Upload documents or try different wording.",
        )
    context = "\n\n".join(f"[{row['file_name']}]\n{row['content']}" for row in results)
    answer = generate_answer(request.question, context)
    sources = list(dict.fromkeys(row["file_name"] for row in results))
    return {"answer": answer, "sources": sources}
