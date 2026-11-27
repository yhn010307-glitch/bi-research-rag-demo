"""Small same-origin local HTTP application. Startup does not invoke the RAG."""
from __future__ import annotations

from urllib.parse import urlsplit

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .backend import DemoError, DemoService, FrozenRAGBackend
from .settings import WebSettings


class Question(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    question: str = Field(min_length=1, max_length=2000)

    @field_validator('question')
    @classmethod
    def nonempty(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError('empty question')
        return value


def create_app(settings: WebSettings | None = None, *, backend=None) -> FastAPI:
    settings = settings or WebSettings.from_env()
    app = FastAPI(title='BI Research · 本地文献问答', version='1.0', redoc_url=None)
    service = DemoService(backend if backend is not None else FrozenRAGBackend(settings))
    app.state.demo = service
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=['localhost', '127.0.0.1', 'testserver'])

    @app.middleware('http')
    async def local_boundary(request: Request, call_next):
        origin = request.headers.get('origin')
        if request.method == 'POST' and origin:
            parsed = urlsplit(origin)
            if parsed.scheme not in ('http', 'https') or parsed.netloc != request.headers.get('host'):
                return JSONResponse({'error': {'code': 'origin_rejected', 'message': '只接受本地页面发起的请求。'}}, status_code=403)
        if request.method == 'POST':
            try:
                if int(request.headers.get('content-length', '0')) > 16384:
                    return JSONResponse({'error': {'code': 'request_too_large', 'message': '问题过长。'}}, status_code=413)
            except ValueError:
                return JSONResponse({'error': {'code': 'invalid_request', 'message': '请求格式错误。'}}, status_code=400)
        response = await call_next(request)
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers['Referrer-Policy'] = 'no-referrer'
        policy = "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'self'; form-action 'self'"
        if request.url.path == '/docs':
            # FastAPI's optional Swagger page uses its official CDN bundle and
            # inline initialization. The actual question page stays self-only.
            policy = "default-src 'self'; script-src 'self' https://cdn.jsdelivr.net 'unsafe-inline'; style-src 'self' https://cdn.jsdelivr.net 'unsafe-inline'; img-src 'self' https://fastapi.tiangolo.com data:; connect-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'self'"
        response.headers['Content-Security-Policy'] = policy
        if request.url.path.startswith('/api/') or request.url.path == '/':
            response.headers['Cache-Control'] = 'no-store'
        return response

    @app.exception_handler(DemoError)
    async def known_error(_request, exc: DemoError):
        return JSONResponse({'error': {'code': exc.code, 'message': exc.message}}, status_code=exc.status_code)

    @app.exception_handler(RequestValidationError)
    async def invalid_question(_request, _exc):
        return JSONResponse({'error': {'code': 'invalid_request', 'message': '请输入1至2000个字符的问题，不接受额外参数。'}}, status_code=422)

    @app.get('/', include_in_schema=False)
    def home():
        return FileResponse(settings.assets_dir / 'index.html')

    @app.get('/api/health')
    def health():
        return {'status': 'ok', 'knowledge_base_loaded': bool(service.info()['loaded'])}

    @app.get('/api/info')
    def info():
        return service.info()

    @app.post('/api/load')
    def load():
        return service.run('load')

    @app.post('/api/ask')
    def ask(payload: Question):
        return service.run('ask', payload.question)

    @app.get('/api/documents/{token}', include_in_schema=False)
    def document(token: str):
        path = service.backend.document(token)
        return FileResponse(path, media_type='application/pdf', filename=path.name, content_disposition_type='inline')

    app.mount('/static', StaticFiles(directory=settings.assets_dir), name='static')
    return app
