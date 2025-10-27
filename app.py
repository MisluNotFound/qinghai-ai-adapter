import json
import time
import os
from typing import Dict, Any, Optional
from fastapi import FastAPI, HTTPException, Header, Request
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel, Field
import requests
import uvicorn
from contextlib import asynccontextmanager


class Message(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str
    messages: list[Message]
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    presence_penalty: Optional[float] = None
    stream: Optional[bool] = False
    max_tokens: Optional[int] = None
    n: Optional[int] = None
    stop: Optional[str | list[str]] = None
    frequency_penalty: Optional[float] = None
    user: Optional[str] = None


class OpenAIToCustomAdapter:
    def __init__(self, base_url: str, app_key: str, endpoint: str):
        self.base_url = base_url.rstrip('/')
        self.endpoint = f"{self.base_url}{endpoint}"
        self.app_key = app_key

    def _convert_request(self, openai_request: Dict[str, Any]) -> Dict[str, Any]:
        custom_request = {}

        # 必填参数
        custom_request['messages'] = openai_request['messages']
        custom_request['model'] = openai_request['model']

        # 可选参数映射
        if 'stream' in openai_request:
            custom_request['stream'] = openai_request['stream']

        if 'temperature' in openai_request:
            temp = openai_request['temperature']
            if temp <= 0:
                temp = 0.01
            elif temp > 1.0:
                temp = 1.0
            custom_request['temperature'] = temp

        if 'top_p' in openai_request:
            custom_request['top_p'] = openai_request['top_p']

        if 'presence_penalty' in openai_request:
            custom_request['presence_penalty'] = openai_request['presence_penalty']

        custom_request['id'] = f"chatcmpl-{int(time.time() * 1000)}"

        return custom_request

    def _convert_sync_response(self, custom_response: Dict[str, Any], model: str) -> Dict[str, Any]:
        openai_response = {
            'id': custom_response.get('id', f"chatcmpl-{int(time.time() * 1000)}"),
            'object': 'chat.completion',
            'created': custom_response.get('created', int(time.time())),
            'model': model,
            'choices': custom_response.get('choices', []),
            'usage': custom_response.get('usage', {})
        }

        return openai_response

    def _convert_stream_chunk(self, custom_chunk: Dict[str, Any], model: str) -> Dict[str, Any]:
        openai_chunk = {
            'id': custom_chunk.get('id', f"chatcmpl-{int(time.time() * 1000)}"),
            'object': 'chat.completion.chunk',
            'created': custom_chunk.get('created', int(time.time())),
            'model': model,
            'choices': custom_chunk.get('choices', [])
        }

        return openai_chunk

    def chat_completion(self, openai_request: Dict[str, Any]) -> Dict[str, Any]:
        custom_request = self._convert_request(openai_request)
        custom_request['stream'] = False

        headers = {
            'Authorization': self.app_key,
            'Content-Type': 'application/json'
        }

        try:
            print(
                f"Requesting: {self.endpoint} with headers: {headers} and body: {custom_request}")
            response = requests.post(
                self.endpoint,
                headers=headers,
                json=custom_request,
                timeout=120
            )
            response.raise_for_status()
            custom_response = response.json()
            return self._convert_sync_response(custom_response, openai_request['model'])
        except requests.exceptions.RequestException as e:
            raise HTTPException(
                status_code=response.status_code, detail=f"Upstream API error: {str(e)}")

    def chat_completion_stream(self, openai_request: Dict[str, Any]):
        custom_request = self._convert_request(openai_request)
        custom_request['stream'] = True

        headers = {
            'Authorization': self.app_key,
            'Content-Type': 'application/json'
        }

        try:
            print(
                f"Requesting: {self.endpoint} with headers: {headers} and body: {custom_request}")
            response = requests.post(
                self.endpoint,
                headers=headers,
                json=custom_request,
                stream=True,
                timeout=120
            )
            response.raise_for_status()

            for line in response.iter_lines():
                if not line:
                    continue

                line = line.decode('utf-8')

                if line.startswith('data: '):
                    data = line[6:]

                    if data.strip() == '[DONE]':
                        yield 'data: [DONE]\n\n'
                        break

                    try:
                        custom_chunk = json.loads(data)
                        openai_chunk = self._convert_stream_chunk(
                            custom_chunk,
                            openai_request['model']
                        )
                        yield f"data: {json.dumps(openai_chunk)}\n\n"
                    except json.JSONDecodeError:
                        continue
                else:
                    try:
                        custom_chunk = json.loads(line)
                        openai_chunk = self._convert_stream_chunk(
                            custom_chunk,
                            openai_request['model']
                        )
                        yield f"data: {json.dumps(openai_chunk)}\n\n"
                    except json.JSONDecodeError:
                        continue

        except requests.exceptions.RequestException as e:
            error_chunk = {
                'error': {
                    'message': f"Upstream API error: {str(e)}",
                    'type': 'upstream_error'
                }
            }
            yield f"data: {json.dumps(error_chunk)}\n\n"


adapter: Optional[OpenAIToCustomAdapter] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global adapter
    target_url = os.getenv('TARGET_API_URL', '')
    app_key = os.getenv('TARGET_API_KEY', 'default-app-key')
    endpoint = os.getenv('TARGET_API_ENDPOINT', '/chat/completions/')
    adapter = OpenAIToCustomAdapter(target_url, app_key, endpoint)
    print(
        f"Adapter initialized with target: {target_url} and endpoint: {endpoint}")
    yield
    print("Shutting down adapter")


app = FastAPI(
    title="OpenAI API Adapter",
    description="Adapter to convert OpenAI API format to custom API",
    version="1.0.0",
    lifespan=lifespan
)


@app.get("/")
async def root():
    return {
        "message": "OpenAI API Adapter is running",
        "endpoints": {
            "chat_completions": "/v1/chat/completions"
        },
        "configuration": {
            "target_api_url": os.getenv('TARGET_API_URL', ''),
            "app_key": os.getenv('TARGET_API_KEY', ''),
            "endpoint": os.getenv('TARGET_API_ENDPOINT', '')
        }
    }


@app.get("/health")
async def health_check():
    return {"status": "healthy"}


@app.post("/v1/chat/completions")
async def chat_completions(
    request: ChatCompletionRequest,
    authorization: Optional[str] = Header(None)
):
    """
    OpenAI 兼容的聊天完成端点
    """
    if adapter is None:
        raise HTTPException(status_code=500, detail="Adapter not initialized")

    # 可选，验证 API 令牌
    # expected_token = os.getenv('API_TOKEN')
    # if expected_token and authorization:
    #     if not authorization.startswith('Bearer '):
    #         raise HTTPException(
    #             status_code=401, detail="Invalid authorization format")
    #     token = authorization[7:]
    #     if token != expected_token:
    #         raise HTTPException(status_code=401, detail="Invalid API token")

    openai_request = request.model_dump(exclude_none=True)

    if request.stream:
        return StreamingResponse(
            adapter.chat_completion_stream(openai_request),
            media_type="text/event-stream"
        )
    else:
        result = adapter.chat_completion(openai_request)
        return JSONResponse(content=result)


if __name__ == "__main__":
    port = int(os.getenv('PORT', 8000))
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=port,
        log_level="debug"
    )
