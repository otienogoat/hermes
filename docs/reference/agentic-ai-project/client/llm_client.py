import asyncio
import os
from openai import AsyncOpenAI,RateLimitError,APIConnectionError,APIError
from typing import Any,AsyncGenerator
from dotenv import load_dotenv

from client.response import TextDelta,TokenUsage,StreamEventType,StreamEvent

load_dotenv()

class LLMClient:
    def __init__(self) ->None:
        self._client:AsyncOpenAI|None=None
        self._max_retries:int=3

    def get_client(self) ->AsyncOpenAI:
        if self._client is None:
            api_key=os.environ.get("OPENROUTER_API_KEY")
            if not api_key:
                raise RuntimeError(
                    "OPENROUTER_API_KEY is not set. Add it to your .env file."
                )
            self._client=AsyncOpenAI(
                api_key=api_key,
                base_url="https://openrouter.ai/api/v1",
            )
        return self._client
    
    
    async def close(self)->None:
        """closing the connection established with the LLM"""
        if self._client:
            await self._client.close()
            self._client=None
    def _build_tools(self,tools:list[dict[str,Any]]):
        return[
            {
                'type':'function',
                'function':{
                    'name':tool['name'],
                    'description': tool.get('description',""),
                    'parameters':tool.get(
                        'parameters',
                        {
                            'type':'object','properties':{},
                        }
                        ), 

                    }
            }
            for tool in tools
        ]

    async def chat_completion(
            self,
            messages:list[dict[str,Any]],
            tools:list[dict[str,Any]] | None=None,
            stream:bool=True)->AsyncGenerator[StreamEvent,None]:
            if tools:
                kwargs['tools']=self._build_tools(tools)
                kwargs["tool_choice"]="auto"
            for attempt in range(self._max_retries+1):
                client=self.get_client()
                kwargs={
                        "model":"cohere/north-mini-code:free",
                        "messages":messages,
                        "stream":stream
                        }
                
                try:
                    if stream:
                        # Ask OpenRouter to include token usage in the final chunk.
                        kwargs["stream_options"]={"include_usage":True}
                        async for event in self._stream_response(client,kwargs):
                            yield event
                    else:
                        event=await self._non_stream_response(client,kwargs)
                        yield event
                    return
                except RateLimitError as e:
                    if attempt <self._max_retries:
                        #exponential backoff
                        wait_time=2**attempt
                        await asyncio.sleep(wait_time)
                    else:
                        yield StreamEvent(
                            type=StreamEventType.ERROR,
                            error=f"Rate limit exceeded:{e}"
                        )
                        return
                except APIConnectionError as e:
                    if attempt <self._max_retries:
                            #exponential backoff
                            wait_time=2**attempt
                            await asyncio.sleep(wait_time)
                    else:
                        yield StreamEvent(type=StreamEventType.ERROR,
                        error=f"Connection error:{e}")
                        return
                except APIError as e:
                    yield StreamEvent(
                        type=StreamEventType.ERROR,
                        error=f"API error:{e}"
                        )
                    return

    async def _stream_response(
            self,
            client:AsyncOpenAI,
            kwargs:dict[str,Any]) ->AsyncGenerator[StreamEvent,None]:
        try:
            response=await client.chat.completions.create(**kwargs)
        except Exception as exc:
            yield StreamEvent(type=StreamEventType.ERROR, error=_format_error(exc))
            return

        finish_reason:str|None=None
        usage:TokenUsage|None=None

        async for chunk in response:
            if getattr(chunk,"usage",None):
                usage=_to_token_usage(chunk.usage)
            if not chunk.choices:
                continue
            choice=chunk.choices[0]
            delta=choice.delta

            if choice.finish_reason:
                finish_reason=choice.finish_reason

            if delta.content:
                yield StreamEvent(
                    type=StreamEventType.TEXT_DELTA,
                    text_delta=TextDelta(delta.content),
                )
        yield StreamEvent(
            type=StreamEventType.MESSAGE_COMPLETE,
            finish_reason=finish_reason,
            usage=usage
        )


    async def _non_stream_response(
            self,
            client:AsyncOpenAI,
            kwargs:dict[str,Any]) ->StreamEvent:
        try:
            response=await client.chat.completions.create(**kwargs)
        except Exception as exc:
            return StreamEvent(type=StreamEventType.ERROR, error=_format_error(exc))

        choice=response.choices[0]
        message=choice.message

        text_delta=None
        if message.content:
            text_delta=TextDelta(content=message.content)

        usage=None
        if response.usage:
            usage=_to_token_usage(response.usage)
        return StreamEvent(
            type=StreamEventType.MESSAGE_COMPLETE,
            text_delta=text_delta,
            finish_reason=choice.finish_reason,
            usage=usage
        )
def _format_error(exc:Exception) ->str:
    return f"{type(exc).__name__}: {exc}"

def _to_token_usage(usage:Any) ->TokenUsage:
    """Convert an OpenAI usage object to TokenUsage without assuming
    that optional fields such as prompt_tokens_details are present."""
    details=getattr(usage,"prompt_tokens_details",None)
    return TokenUsage(
        prompt_tokens=getattr(usage,"prompt_tokens",0) or 0,
        completion_tokens=getattr(usage,"completion_tokens",0) or 0,
        total_tokens=getattr(usage,"total_tokens",0) or 0,
        cached_tokens=getattr(details,"cached_tokens",0) or 0,
    )