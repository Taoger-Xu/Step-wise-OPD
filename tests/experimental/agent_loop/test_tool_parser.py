import asyncio
import json

from verl.experimental.agent_loop.tool_parser import HermesToolParser


class _Tokenizer:
    def __init__(self, text: str):
        self.text = text

    def decode(self, _response_ids: list[int]) -> str:
        return self.text


def test_hermes_parser_accepts_newlines_in_code_arguments():
    code = "print(1)\nprint(2)"
    text = '<tool_call>{"name":"code_interpreter","arguments":{"code":"print(1)\nprint(2)"}}</tool_call>'
    parser = HermesToolParser(_Tokenizer(text))

    content, calls = asyncio.run(parser.extract_tool_calls([]))

    assert content == ""
    assert len(calls) == 1
    assert calls[0].name == "code_interpreter"
    assert json.loads(calls[0].arguments) == {"code": code}


def test_hermes_parser_repairs_unescaped_backslashes_in_code():
    text = r"""<tool_call>{"name":"code_interpreter","arguments":{"code":"print('\d')"}}""" + "</tool_call>"
    parser = HermesToolParser(_Tokenizer(text))

    _, calls = asyncio.run(parser.extract_tool_calls([]))

    assert len(calls) == 1
    assert json.loads(calls[0].arguments) == {"code": r"print('\d')"}


def test_hermes_parser_repairs_unescaped_quotes_in_code():
    code = 'print("hello")'
    text = '<tool_call>{"name":"code_interpreter","arguments":{"code":"print("hello")"}}</tool_call>'
    parser = HermesToolParser(_Tokenizer(text))

    _, calls = asyncio.run(parser.extract_tool_calls([]))

    assert len(calls) == 1
    assert json.loads(calls[0].arguments) == {"code": code}
