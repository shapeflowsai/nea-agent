"""El saludo del negocio sale una sola vez por persona, aunque vuelva días después."""
from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from app import turn
from app.llm import LlmReply
from app.profile import BusinessProfile, ProfileProvider
from app.prompt import build_system_prompt
from app.state import Conversation
from tests.conftest import CRM_URL, FakeLLM, despachar, mock_crm_basics

ENLACE = "https://nube.ejemplo.com/s/Video123"
SALUDO = f"¡Hola! te comparto este video {ENLACE}"


class ModeloQueSaluda(FakeLLM):
    """Se porta como el modelo real: si le enseñan el saludo y no ve en el
    historial que ya lo mandó, lo manda. Nunca con las mismas palabras: el
    repetido exacto ya lo frenaba `_respuesta_invalida`."""

    async def complete(self, messages, tools=None):
        await super().complete(messages, tools)
        n = len(self.calls)
        visto = any(m["role"] == "assistant" and ENLACE in str(m["content"]) for m in messages)
        if ENLACE in str(messages[0]["content"]) and not visto:
            return LlmReply(content=f"{SALUDO} ¿En qué te ayudo? ({n})")
        return LlmReply(content=f"Claro, te cuento del producto número {n}.")


def _perfil(ctx, respx_mock):
    ctx.profile = ProfileProvider(ctx.crm)
    respx_mock.get(f"{CRM_URL}/api/bot/profile").mock(
        return_value=httpx.Response(
            200, json={"profile": {"name": "Martillito", "greeting": SALUDO}, "kb": "Vendemos herramienta."}
        )
    )


def _textos(routes):
    return [json.loads(c.request.content)["text"] for c in routes["messages"].calls]


async def test_vuelve_tras_una_conversacion_larga_y_no_se_le_saluda_otra_vez(ctx, client, respx_mock):
    routes = mock_crm_basics(respx_mock)
    _perfil(ctx, respx_mock)
    ctx.llm = ModeloQueSaluda()
    # Más turnos de los que caben en la ventana: el saludo ya no se ve.
    turnos = ctx.settings.history_window
    for i in range(turnos):
        await despachar(client, ctx, text=f"pregunta {i}", wamid=f"wamid.s{i}")
        await asyncio.sleep(0.1)
    await despachar(client, ctx, text="hola", wamid="wamid.dias-despues")
    await asyncio.sleep(0.2)

    textos = _textos(routes)
    assert len(textos) == turnos + 1
    assert ENLACE in textos[0]
    assert not [t for t in textos[1:] if ENLACE in t]


async def test_si_el_modelo_lo_repite_se_pide_otra(ctx, client, respx_mock):
    routes = mock_crm_basics(respx_mock)
    _perfil(ctx, respx_mock)
    ctx.llm.replies = [LlmReply(content=f"{SALUDO} ¿Qué buscas?")]
    await despachar(client, ctx, text="hola", wamid="wamid.p1")
    await asyncio.sleep(0.2)
    ctx.llm.replies = [
        LlmReply(content=f"{SALUDO} ¿Seguimos?"),
        LlmReply(content=f"{SALUDO}\nTenemos martillos desde 100 pesos."),
    ]
    await despachar(client, ctx, text="¿y martillos?", wamid="wamid.p2")
    await asyncio.sleep(0.2)

    assert _textos(routes) == [f"{SALUDO} ¿Qué buscas?", "Tenemos martillos desde 100 pesos."]
    assert "saludo inicial" in ctx.llm.calls[-1]["messages"][-1]["content"]


@pytest.mark.parametrize("cloud", [False, True])
def test_el_prompt_solo_lleva_el_saludo_hasta_que_se_usa(cloud):
    def prompt(greeted: bool) -> str:
        return build_system_prompt(
            profile=BusinessProfile(greeting=SALUDO, cloud=cloud),
            context=None,
            conv=Conversation(id=1, wa_identity="x", greeted=greeted),
        )

    assert SALUDO in prompt(False) and "YA saludaste" not in prompt(False)
    assert SALUDO not in prompt(True) and "Primer mensaje:" not in prompt(True)
    assert "YA saludaste" in prompt(True)


def test_un_saludo_corto_no_bloquea_respuestas_normales():
    assert turn._motivo_saludo("¡Hola! Sí tenemos.", "¡Hola!") is None
    assert turn._sin_saludo("¡Hola! Sí tenemos.", "¡Hola!") == "¡Hola! Sí tenemos."
    assert turn._motivo_saludo(SALUDO, None) is None


async def test_un_primer_turno_en_silencio_no_gasta_el_saludo(ctx, client, respx_mock):
    routes = mock_crm_basics(respx_mock)
    _perfil(ctx, respx_mock)
    ctx.llm.replies = [LlmReply(content="")]
    await despachar(client, ctx, text="ok", wamid="wamid.c1")
    await asyncio.sleep(0.2)
    assert _textos(routes) == []
    assert next(iter(ctx.store.conversations.values())).greeted is False

    ctx.llm = ModeloQueSaluda()
    await despachar(client, ctx, text="¿tienen taladros?", wamid="wamid.c2")
    await asyncio.sleep(0.2)
    assert ENLACE in _textos(routes)[0]
