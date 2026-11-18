
from agent.agent import Agent
from agent.events import AgentEventType
import asyncio
import sys

import click

from ui.tui import TUI,get_console

# Windows consoles default to cp1252, which crashes on non-latin output.
# Reconfigure both streams so printing model text can never raise
# UnicodeEncodeError again.

console=get_console()
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

class CLI:
    def __init__(self):
        self.agent:Agent|None=None
        self.tui=TUI()
    async def run_single(self,message:str)->str|None:
        async with Agent() as agent:
            self.agent=agent
            return await self._process_message(message)
    async def _process_message(self,message:str)-> str |None:
        if not self.agent:
            return None


        assistant_streaming=False

        response:str|None=None
        async for event in self.agent.run(message):
            if event.type==AgentEventType.TEXT_DELTA:
                content=event.data.get("content","")
                if not assistant_streaming:
                    self.tui.begin_assistant()
                    assistant_streaming=True
                self.tui.stream_assistant_delta(content)
            elif event.type==AgentEventType.TEXT_COMPLETE:
                response=event.data.get("content")
                if assistant_streaming:
                    self.tui.end_assistant()
                    assistant_streaming=False
            elif event.type==AgentEventType.AGENT_ERROR:
                if assistant_streaming:
                    self.tui.end_assistant()
                    assistant_streaming=False
                self.tui.print_error(
                    event.data.get("error","Unknown error occurred.")
                )
        if assistant_streaming:
            self.tui.end_assistant()
        return response


@click.command()
@click.argument("prompt",required=False)
def main(
    prompt:str|None,
):
    cli=CLI()
    if prompt:
        try:
            result=asyncio.run(cli.run_single(prompt))
        except KeyboardInterrupt:
            cli.tui.console.print()
            sys.exit(130)
        except Exception as exc:
            # Surface failures (missing API key, network, bad response …)
            # as a red error line instead of a raw traceback.
            cli.tui.print_error(f"{type(exc).__name__}: {exc}")
            sys.exit(1)
        if result is None:
            sys.exit(1)
    else:
        console.print("Usage: python main.py \"your prompt here\"", style="dim")


if __name__=="__main__":
    main()
