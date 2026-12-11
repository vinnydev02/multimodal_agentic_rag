
import asyncio
import json
import os
from threading import BoundedSemaphore
from typing import List, Optional, Type, Union

from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

load_dotenv()


CLIENT_FACTORIES = {
    "llama": lambda: ChatOpenAI(
        base_url=os.getenv("LLAMA_BASE_URL", "http://localhost:8080/v1"),
        api_key=os.getenv("LLAMA_API_KEY", "sk-no-key-required"),
        model=os.getenv("LLAMA_MODEL", "Qwen2.5-VL-3B-Instruct"),
        temperature=0,
        max_retries=5,
    ),
    "groq": lambda: ChatOpenAI(
        base_url=os.getenv(
            "GROQ_BASE_URL",
            "https://api.groq.com/openai/v1",
        ),
        api_key=os.getenv("GROQ_API_KEY"),
        model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
        temperature=0,
        max_retries=5,
        extra_body={"reasoning_format": "hidden"},
    ),
    "nvidia": lambda: ChatOpenAI(
        base_url=os.getenv(
            "NVIDIA_BASE_URL",
            "https://integrate.api.nvidia.com/v1",
        ),
        api_key=os.getenv("NVIDIA_API_KEY"),
        model=os.getenv(
            "NVIDIA_MODEL",
            "meta/llama-3.2-90b-vision-instruct",
        ),
        temperature=0,
        max_retries=5,
    ),
}


class LLMAgent:

    def __init__(
        self,
        client_name: str = "groq",
        max_concurrency: int = 1,
    ):
        if client_name not in CLIENT_FACTORIES:
            raise ValueError(
                f"Client '{client_name}' is not configured."
            )

        if max_concurrency < 1:
            raise ValueError("max_concurrency must be at least 1.")

        self.client_name = client_name
        self.client = CLIENT_FACTORIES[client_name]()

        # Separate concurrency limits for sync and async calls
        self.sync_semaphore = BoundedSemaphore(max_concurrency)
        self.async_semaphore = asyncio.Semaphore(max_concurrency)

    def _prepare_structured(
        self,
        messages: Union[str, List[BaseMessage], list],
        schema: Type[BaseModel],
    ):
        if self.client_name == "llama":
            return (
                self.client.with_structured_output(
                    schema,
                    method="json_schema",
                ),
                messages,
            )

        if self.client_name == "groq":
            structured_client = self.client.with_structured_output(
                schema,
                method="json_mode",
            )

            schema_instruction = SystemMessage(
                content=(
                    "Respond ONLY with valid JSON matching this schema:\n"
                    f"{json.dumps(schema.model_json_schema())}"
                )
            )

            if isinstance(messages, str):
                messages = [
                    schema_instruction,
                    ("user", messages),
                ]
            else:
                messages = [
                    schema_instruction,
                    *messages,
                ]

            return structured_client, messages

        # Default: NVIDIA / other compatible endpoints
        return (
            self.client.with_structured_output(
                schema,
                method="function_calling",
            ),
            messages,
        )

    def invoke(
        self,
        messages: Union[str, List[BaseMessage], list],
        schema: Optional[Type[BaseModel]] = None,
    ):
        """
        Synchronous LLM invocation.

        Limits concurrent synchronous requests
        using threading.BoundedSemaphore.
        """
        with self.sync_semaphore:

            if schema:
                structured_client, prepared_msgs = (
                    self._prepare_structured(messages, schema)
                )

                return structured_client.invoke(prepared_msgs)

            return self.client.invoke(messages)

    async def ainvoke(
        self,
        messages: Union[str, List[BaseMessage], list],
        schema: Optional[Type[BaseModel]] = None,
    ):
        """
        Asynchronous LLM invocation.

        Limits concurrent asynchronous requests
        using asyncio.Semaphore.
        """
        async with self.async_semaphore:

            if schema:
                structured_client, prepared_msgs = (
                    self._prepare_structured(messages, schema)
                )

                return await structured_client.ainvoke(prepared_msgs)

            return await self.client.ainvoke(messages)
