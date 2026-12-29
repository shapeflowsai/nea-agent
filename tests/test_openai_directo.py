"""OpenAI directo: sin los campos de OpenRouter, que rechaza con 400.

El OpenAI simulado de aqui hace lo que hizo el de verdad (29-dic-2026): 400
"Unrecognized request argument supplied" ante cualquier campo que no conoce.
La otra mitad prueba que la excepcion no se le escapa a nadie mas.
"""
from __future__ import annotations

import json

import httpx
import pytest
import respx

from app.llm import OpenAiLlm, _es_openai_directo
from app.main import _llm_del_arranque, create_app
from tests.conftest import despachar, make_ctx, make_settings, mock_crm_basics

pytestmark = pytest.mark.anyio

OPENAI = "https://api.openai.com/v1/chat/completions"
CONOCIDOS = {"model", "messages", "tools", "tool_choice"}
HOLA = [{"role": "user", "content": "hola"}]


def _openai_estricto(request: httpx.Request) -> httpx.Response:
    for campo in json.loads(request.content):
        if campo not in CONOCIDOS:
            return httpx.Response(
                400,
                json={
                    "error": {
                        "message": f"Unrecognized request argument supplied: {campo}",
                        "type": "invalid_request_error",
                        "param": None,
                        "code": None,
                    }
                },
            )
    return httpx.Response(
        200,
        json={
            "choices": [
                {"message": {"role": "assistant", "content": "¡Hola! ¿En qué te ayudo?"}}
            ]
        },
    )


@pytest.mark.parametrize("base_url", ["", "https://api.openai.com/v1"])
@respx.mock
async def test_contesta_a_la_primera_con_los_ajustes_por_defecto(base_url: str) -> None:
    ruta = respx.post(OPENAI).mock(side_effect=_openai_estricto)
    llm = _llm_del_arranque(
        make_settings(
            llm_api_key="sk-x",
            llm_base_url=base_url,
            llm_reasoning_effort="minimal",
            llm_provider_sort="throughput",
        ),
        None,
    )
    reply = await llm.complete(HOLA)

    assert reply.content == "¡Hola! ¿En qué te ayudo?"
    assert ruta.call_count == 1


@respx.mock
async def test_el_audio_por_chat_tampoco_lo_lleva() -> None:
    respx.post(OPENAI).mock(side_effect=_openai_estricto)
    llm = OpenAiLlm(
        "k", "m", transcribe_model="oye", base_url="https://api.openai.com/v1"
    )
    assert await llm.transcribe(b"\x00", "audio/ogg")


@pytest.mark.parametrize(
    "base_url",
    [
        "https://openrouter.ai/api/v1",
        "https://crm.test/api/bot/llm",
        "https://crm.test/api.openai.com/v1",
        "https://api.openai.com.otro.test/v1",
        "https://noapi.openai.com/v1",
    ],
)
@respx.mock
async def test_fuera_de_openai_el_candado_sigue(base_url: str) -> None:
    # Ni quejandose de `provider` se quita el candado.
    ruta = respx.post(f"{base_url}/chat/completions").mock(
        return_value=httpx.Response(
            200, json={"choices": [{"message": {"content": "ok"}}]}
        )
    )
    llm = OpenAiLlm("k", "m", transcribe_model="oye", base_url=base_url)
    llm._quiza_por_los_extras(Exception("Unrecognized argument: provider"))
    await llm.complete(HOLA)
    await llm.transcribe(b"\x00", "audio/ogg")

    assert ruta.call_count == 2
    for c in ruta.calls:
        assert json.loads(c.request.content)["provider"] == {"data_collection": "deny"}


def test_hosts() -> None:
    assert _es_openai_directo("eu.api.openai.com")
    assert not _es_openai_directo("openrouter.ai")


async def test_conversacion_completa_de_dos_turnos(respx_mock) -> None:
    """Despacho firmado -> OpenAI -> respuesta por el CRM, dos veces y sin handoff."""
    rutas = mock_crm_basics(respx_mock)
    openai = respx_mock.post(OPENAI).mock(side_effect=_openai_estricto)
    settings = make_settings(llm_api_key="sk-x", llm_model="gpt-4o")
    ctx = make_ctx(settings, llm=_llm_del_arranque(settings, None))
    transporte = httpx.ASGITransport(app=create_app(ctx=ctx))
    async with httpx.AsyncClient(transport=transporte, base_url="http://bot.test") as c:
        await despachar(c, ctx, esperar=True, text="hola", wamid="wamid.o1")
        await despachar(c, ctx, esperar=True, text="¿qué precio tiene?", wamid="wamid.o2")
    await ctx.crm.aclose()

    assert rutas["messages"].call_count == 2
    assert rutas["handoff"].call_count == 0
    segundo = json.loads(openai.calls.last.request.content)
    assert segundo["tools"]
    assert "hola" in [m.get("content") for m in segundo["messages"]]
