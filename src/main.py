# app_gradio.py
import logging
import gradio as gr
import os
from starlette.middleware import Middleware
from uploads import PrivateUploads, owns_upload
from functools import partial
from dataclasses import asdict

from security_config import index_name, login_accounts, owner, secret

from storage import create_storage
from pypdf import PdfReader

from embeddings import get_embedding, get_embedding_dimension
from llm import rag_chat

from gmail_ingest import add_gmail_tab

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Constants
ACCOUNTS = login_accounts()
storage = create_storage(
    "elasticsearch",
    host=os.getenv("ES_URL") or f"http://{os.getenv('ES_HOST', 'elasticsearch')}:{os.getenv('ES_PORT', '9200')}",
    password=secret("ES_PASSWORD", os.getenv("ES_PASSWORD")),
    index_name=index_name(),
    embedding_dim=get_embedding_dimension()
)

def process_file(files, request: gr.Request):
    """Process uploaded files"""
    username = owner(request)
    if not files:
        return "Please upload files first."

    results = []
    for file in files:
        if not owns_upload(username, file.name):
            raise PermissionError("Upload this file while signed in")
        filename = os.path.basename(file.name)
        try:
            content = ""
            if filename.lower().endswith('.pdf'):
                # Use PyPDF to read PDF files
                reader = PdfReader(file)
                for page in reader.pages:
                    content += page.extract_text() + "\n"
            else:
                with open(file.name, "r", encoding="utf-8") as f:
                    content = f.read()

            result = storage.store_document(
                owner=username,
                content=content,
                filename=filename,
                get_embedding_fn=get_embedding,
            )
            results.append(f"✅ {filename}: {result}")
            logger.info(f"Processed {filename}: {result}")
            
        except Exception as e:
            error_msg = f"❌ Error processing {filename}: {str(e)}"
            results.append(error_msg)
            logger.error(error_msg)

    return "\n".join(results)

def store_email_document(email_doc: dict, username: str) -> str:
    """
    Adapts a Gmail email_doc into your storage format.
    Uses storage.store_document(get_embedding_fn=get_embedding).
    Returns a short status string for the UI log.
    """
    subject = email_doc.get("subject") or "(no subject)"
    from_field = email_doc.get("from") or ""
    dt = email_doc.get("date") or ""
    header_block = f"Subject: {subject}\nFrom: {from_field}\nDate: {dt}\n\n"
    body = email_doc.get("text") or ""
    content = header_block + body

    # Stable key to avoid duplication if re-ingested
    filename = f"gmail:{email_doc['id']}"

    res = storage.store_document(
        owner=username,
        content=content,
        filename=filename,
        get_embedding_fn=get_embedding,
    )
    return f"OK {subject[:80]} — {res}"

# Create Gradio interface
with gr.Blocks(delete_cache=(3600, 3600), analytics_enabled=False, title="Personal RAG Assistant") as app:
    gr.Markdown("# 📚 Personal RAG Assistant")
    gr.Markdown("Upload your documents and chat with them using AI!")
    
    with gr.Tab("Chat"):
        chatbot = gr.Chatbot(height=500)
        with gr.Row():
            msg = gr.Textbox(
                label="Type your question",
                placeholder="Ask anything about your documents...",
                scale=4
            )
            submit = gr.Button("Send", variant="primary")
        
        with gr.Row():
            clear = gr.Button("Clear Chat")
            num_chunks = gr.Slider(1, 5, value=3, label="Context chunks")
    
    with gr.Tab("Upload Documents"):
        file_output = gr.Textbox(label="Status", lines=10)
        with gr.Row():
            file_input = gr.File(
                label="Upload Documents", 
                file_types=[".txt", ".pdf"],
                file_count="multiple"  # Enable multiple file selection
            )
            upload_btn = gr.Button("Upload and Index")
    
    with gr.Tab("Document Search"):
        search_query = gr.Textbox(label="Search documents")
        search_results = gr.JSON(label="Search Results")
        search_btn = gr.Button("Search")
    
    # Event handlers
    def respond(message, chat_history, chunks, request: gr.Request):
        search = partial(storage.search_similar, owner=owner(request))
        history = []
        for entry in chat_history or []:
            content = entry["content"]
            if isinstance(content, list):
                content = " ".join(part.get("text", "") for part in content)
            if entry["role"] == "user":
                history.append([content, ""])
            elif entry["role"] == "assistant" and history:
                history[-1][1] = content
        messages = [*(chat_history or []), {"role": "user", "content": message}]
        for response in rag_chat(message, history, int(chunks), search, get_embedding):
            yield [*messages, {"role": "assistant", "content": response}], ""

    submit.click(respond, [msg, chatbot, num_chunks], [chatbot, msg])
    msg.submit(respond, [msg, chatbot, num_chunks], [chatbot, msg])
    clear.click(lambda: None, None, chatbot, queue=False)
    
    upload_btn.click(process_file, file_input, file_output)
    
    def search_docs(query, request: gr.Request):
        results = storage.search_similar(query, get_embedding, k=5, owner=owner(request))
        return [asdict(result) for result in results]

    search_btn.click(search_docs, search_query, search_results)

    app.unload(add_gmail_tab(store_email_fn=store_email_document, default_query="in:inbox newer_than:30d"))

def launch(**options):
    if not storage.initialize():
        raise SystemExit("Failed to initialize storage. Run index provisioning first.")
    return app.launch(
        auth=ACCOUNTS, server_name=os.getenv("GRADIO_SERVER_NAME", "127.0.0.1"),
        server_port=int(os.getenv("GRADIO_SERVER_PORT", "7860")), share=False,
        app_kwargs={"middleware": [Middleware(PrivateUploads)]},
        run_history=False, enable_monitoring=False, theme=gr.themes.Soft(), **options,
    )


if __name__ == "__main__":
    launch()
