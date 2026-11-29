"""Keep Gradio's temporary upload paths within the authenticated owner's directory."""
import hashlib
from pathlib import Path

from gradio.route_utils import upload_fn
from gradio.routes import file_upload_statuses
from gradio.utils import get_upload_folder
from starlette.exceptions import HTTPException
from starlette.formparsers import MultiPartException
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse, Response


def upload_directory(username):
    identifier = hashlib.sha256(username.encode()).hexdigest()
    return Path(get_upload_folder()).resolve() / "owners" / identifier


def owns_upload(username, path):
    return Path(path).resolve().is_relative_to(upload_directory(username))


class PrivateUploads(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        path = request.url.path
        if path.rstrip("/") == "/gradio_api/upload" and request.method == "POST":
            username = await request.app.get_current_user(request)
            if not username:
                return Response(status_code=401)
            blocks = request.app.get_blocks()
            try:
                files, _, _ = await upload_fn(
                    request, str(upload_directory(username)), blocks.max_file_size or float("inf"),
                    request.query_params.get("upload_id"), upload_progress=file_upload_statuses,
                )
            except MultiPartException as exc:
                return JSONResponse({"detail": exc.message}, status_code=400)
            except HTTPException as exc:
                return JSONResponse({"detail": exc.detail}, status_code=exc.status_code)
            blocks.upload_file_set.update(files)
            return JSONResponse(files)

        for prefix in ("/gradio_api/file=", "/gradio_api/file/"):
            if path.startswith(prefix):
                username = await request.app.get_current_user(request)
                if not username or not owns_upload(username, path[len(prefix):]):
                    return Response(status_code=404)
        return await call_next(request)
