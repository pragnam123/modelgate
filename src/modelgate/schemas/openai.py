"""OpenAI-compatible request/response models.

Unknown fields are accepted and forwarded, so clients can switch base URL
without the gateway rejecting parameters it does not itself interpret.
"""

from __future__ import annotations

import time
import uuid
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Role = Literal["system", "developer", "user", "assistant", "tool", "function"]


class FunctionCall(BaseModel):
    model_config = ConfigDict(extra="allow")
    name: str
    arguments: str = ""


class ToolCall(BaseModel):
    model_config = ConfigDict(extra="allow")
    id: str
    type: Literal["function"] = "function"
    function: FunctionCall


class ToolCallDelta(BaseModel):
    model_config = ConfigDict(extra="allow")
    index: int = 0
    id: str | None = None
    type: Literal["function"] | None = None
    function: dict[str, Any] | None = None


class Message(BaseModel):
    model_config = ConfigDict(extra="allow")
    role: Role
    content: str | list[dict[str, Any]] | None = None
    name: str | None = None
    tool_calls: list[ToolCall] | None = None
    tool_call_id: str | None = None

    def text(self) -> str:
        """Flatten content to text for hashing, embedding and token estimation."""
        if self.content is None:
            return ""
        if isinstance(self.content, str):
            return self.content
        # Multipart content: keep the text parts, ignore images and audio.
        # Both {"type": "text", "text": ...} and bare {"text": ...} appear in
        # the wild, and either way the text field is what matters.
        parts = [
            part["text"]
            for part in self.content
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        ]
        return "\n".join(parts)


class FunctionDef(BaseModel):
    model_config = ConfigDict(extra="allow")
    name: str
    description: str | None = None
    parameters: dict[str, Any] | None = None


class Tool(BaseModel):
    model_config = ConfigDict(extra="allow")
    type: Literal["function"] = "function"
    function: FunctionDef


class StreamOptions(BaseModel):
    model_config = ConfigDict(extra="allow")
    include_usage: bool = False


class ModelGateOptions(BaseModel):
    """Gateway-specific hints, sent under `modelgate` in the request body."""

    model_config = ConfigDict(extra="allow")
    task: str | None = None
    max_cost_micros: int | None = None
    max_latency_ms: int | None = None
    semantic_cache: bool | None = None
    cache: bool | None = None
    fault: dict[str, Any] | None = None


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str
    messages: list[Message]
    stream: bool = False
    stream_options: StreamOptions | None = None
    temperature: float | None = None
    top_p: float | None = None
    n: int | None = None
    stop: str | list[str] | None = None
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    seed: int | None = None
    response_format: dict[str, Any] | None = None
    tools: list[Tool] | None = None
    tool_choice: str | dict[str, Any] | None = None
    parallel_tool_calls: bool | None = None
    user: str | None = None
    modelgate: ModelGateOptions | None = None

    # --- derived helpers ------------------------------------------------
    def system_text(self) -> str:
        return "\n".join(
            m.text() for m in self.messages if m.role in ("system", "developer")
        )

    def conversation_text(self) -> str:
        return "\n".join(
            f"{m.role}: {m.text()}"
            for m in self.messages
            if m.role not in ("system", "developer")
        )

    def all_text(self) -> str:
        return "\n".join(f"{m.role}: {m.text()}" for m in self.messages)

    @property
    def wants_tools(self) -> bool:
        return bool(self.tools) or any(m.tool_calls for m in self.messages)

    @property
    def wants_json(self) -> bool:
        rf = self.response_format or {}
        return rf.get("type") in ("json_object", "json_schema")

    @property
    def effective_max_tokens(self) -> int | None:
        return self.max_completion_tokens or self.max_tokens

    def provider_payload(self, model_name: str) -> dict[str, Any]:
        """Body to send upstream: the client's request with gateway keys removed."""
        data = self.model_dump(exclude_none=True, by_alias=True)
        data.pop("modelgate", None)
        data["model"] = model_name
        return data


class Usage(BaseModel):
    model_config = ConfigDict(extra="allow")
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ChoiceMessage(BaseModel):
    model_config = ConfigDict(extra="allow")
    role: Literal["assistant"] = "assistant"
    content: str | None = None
    tool_calls: list[ToolCall] | None = None
    refusal: str | None = None


class Choice(BaseModel):
    model_config = ConfigDict(extra="allow")
    index: int = 0
    message: ChoiceMessage
    finish_reason: str | None = "stop"
    logprobs: None = None


class ChatCompletionResponse(BaseModel):
    model_config = ConfigDict(extra="allow")
    id: str = Field(default_factory=lambda: f"chatcmpl-{uuid.uuid4().hex[:24]}")
    object: Literal["chat.completion"] = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: list[Choice]
    usage: Usage = Field(default_factory=Usage)
    system_fingerprint: str | None = None

    @property
    def has_tool_calls(self) -> bool:
        return any(c.message.tool_calls for c in self.choices)


class ChunkDelta(BaseModel):
    model_config = ConfigDict(extra="allow")
    role: Literal["assistant"] | None = None
    content: str | None = None
    tool_calls: list[ToolCallDelta] | None = None


class ChunkChoice(BaseModel):
    model_config = ConfigDict(extra="allow")
    index: int = 0
    delta: ChunkDelta = Field(default_factory=ChunkDelta)
    finish_reason: str | None = None


class ChatCompletionChunk(BaseModel):
    model_config = ConfigDict(extra="allow")
    id: str
    object: Literal["chat.completion.chunk"] = "chat.completion.chunk"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: list[ChunkChoice]
    usage: Usage | None = None


class ModelCard(BaseModel):
    id: str
    object: Literal["model"] = "model"
    created: int = Field(default_factory=lambda: int(time.time()))
    owned_by: str = "modelgate"


class ModelList(BaseModel):
    object: Literal["list"] = "list"
    data: list[ModelCard]


class ErrorBody(BaseModel):
    message: str
    type: str = "invalid_request_error"
    param: str | None = None
    code: str | None = None


class ErrorResponse(BaseModel):
    error: ErrorBody
