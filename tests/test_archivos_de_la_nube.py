"""El CRM convierte los enlaces de la nube del negocio en fotos y videos: Nea
los manda en vez de decir «no tengo la opción de enviar imágenes»."""
from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from app.candados import afirma_foto_enviada, dice_no_tener_foto, niega_archivos
from app.llm import LlmReply
from app.profile import BusinessProfile, ProfileProvider
from app.prompt import archivos_de_la_nube, build_system_prompt
from app.state import Conversation
from app.turn import ACUSE_TRASPASO
from tests.conftest import CRM_URL, despachar, mock_crm_basics

FOTO = "https://nube.ejemplo.com/s/Mono123"
KB = f"Foto del mono: {FOTO}"
# Copia literal de `notaParaElAgente` del CRM: el aviso del que depende todo.
NOTA = (
    "\n\nARCHIVOS QUE PUEDES MANDAR: los enlaces de nube.ejemplo.com de este "
    "conocimiento son fotos, videos o documentos. Para mandar uno, escribe su enlace completo"
)
NIEGA = "No tengo la opción de enviar imágenes en este chat. ¿Te ayudo con algo más?"


def _perfil(ctx, respx_mock, kb):
    ctx.profile = ProfileProvider(ctx.crm)
    respx_mock.get(f"{CRM_URL}/api/bot/profile").mock(
        return_value=httpx.Response(200, json={"profile": {"name": "Alex"}, "kb": kb})
    )


async def _turno(ctx, client, respx_mock, kb, *respuestas):
    routes = mock_crm_basics(respx_mock)
    _perfil(ctx, respx_mock, kb)
    ctx.llm.replies = [LlmReply(content=r) for r in respuestas]
    await despachar(client, ctx, text="me pasas la foto del monito?", wamid="wamid.f1")
    await asyncio.sleep(0.2)
    return [json.loads(c.request.content)["text"] for c in routes["messages"].calls]


async def test_si_lo_niega_se_corrige_y_sale_la_foto(ctx, client, respx_mock):
    buena = f"¡Claro! Aquí tienes la foto 🐵\n{FOTO}"
    assert await _turno(ctx, client, respx_mock, KB + NOTA, NIEGA, buena) == [buena]
    pedido = ctx.llm.calls[-1]["messages"][-1]["content"]
    assert "sí puedes" in pedido and "nube.ejemplo.com" in pedido


async def test_dar_la_foto_por_mandada_sin_enlace_tambien_se_corrige(ctx, client, respx_mock):
    buena = f"Aquí tienes la foto:\n{FOTO}"
    assert await _turno(ctx, client, respx_mock, KB + NOTA, "¡Aquí tienes la foto!", buena) == [buena]


async def test_si_insiste_en_una_foto_que_no_sale_pasa_a_una_persona(ctx, client, respx_mock):
    textos = await _turno(
        ctx, client, respx_mock, KB + NOTA, "¡Aquí tienes la foto!", "Te mando la foto del mono."
    )
    assert textos == [ACUSE_TRASPASO]


async def test_una_foto_que_no_existe_se_puede_decir(ctx, client, respx_mock):
    honesta = "De eso solo te puedo contar cómo es."
    assert await _turno(ctx, client, respx_mock, KB + NOTA, honesta) == [honesta]


async def test_sin_el_aviso_del_crm_nada_cambia(ctx, client, respx_mock):
    assert await _turno(ctx, client, respx_mock, KB, NIEGA) == [NIEGA]


async def test_un_enlace_a_fin_de_linea_del_conocimiento_no_es_inventado(ctx, client, respx_mock):
    kb = f"Foto del mono:\n{FOTO}\n\nHorario: 9 a 6"
    buena = f"Mira:\n{FOTO}"
    assert await _turno(ctx, client, respx_mock, kb, buena) == [buena]
    assert len(ctx.llm.calls) == 1


# Como lo tiene el dueño: pregunta y respuesta, con el enlace a fin de línea.
KB_REAL = f"P: foto del mono\nR: aqui tienes la foto del monito: {FOTO}"


@pytest.mark.parametrize("negativa", ["No tengo la foto del monito. ¿Qué buscas?", "Esa foto no la tengo."])
async def test_si_dice_que_no_la_tiene_se_le_ensena_la_lista(ctx, client, respx_mock, negativa):
    buena = f"¡Aquí tienes la foto del monito!\n{FOTO}"
    assert await _turno(ctx, client, respx_mock, KB_REAL + NOTA, negativa, buena) == [buena]
    assert FOTO in ctx.llm.calls[-1]["messages"][-1]["content"]


async def test_si_confirma_que_no_la_tiene_sale_igual(ctx, client, respx_mock):
    segunda = "No tengo fotos de elefantes, solo la del monito."
    assert await _turno(ctx, client, respx_mock, KB_REAL + NOTA, "No tengo esa foto.", segunda) == [segunda]


def test_la_lista_lleva_cada_archivo_con_su_descripcion():
    otra = FOTO.replace("Mono123", "Local9")
    kb = f"{KB_REAL}\n\nFoto del local: {otra}\nMenú: https://otro.com/s/x\n\nSin enlaces" + NOTA
    assert archivos_de_la_nube(BusinessProfile(kb_text=kb, instructions=f"Manda {FOTO}")) == [
        f'"P: foto del mono R: aqui tienes la foto del monito": {FOTO}',
        f'"Foto del local: Menú: https://otro.com/s/x": {otra}',
    ]
    dos = f"Mono: {FOTO}\nLocal: {otra}" + NOTA
    assert archivos_de_la_nube(BusinessProfile(kb_text=dos)) == [f'"Mono": {FOTO}', f'"Local": {otra}']
    assert archivos_de_la_nube(BusinessProfile(kb_text=KB_REAL)) == []


def test_no_tener_una_cita_no_es_no_tener_una_foto():
    assert not dice_no_tener_foto("No tengo horarios mañana. Mira la foto.")
    assert dice_no_tener_foto("No tengo la foto del mono.")


def test_el_prompt_lo_dice_fuera_del_conocimiento_y_solo_con_el_aviso():
    def prompt(kb):
        return build_system_prompt(
            profile=BusinessProfile(kb_text=kb),
            context=None,
            conv=Conversation(id=1, wa_identity="x", greeted=True),
        )

    contexto = prompt(KB + NOTA).split("CONTEXTO ACTUAL:")[1]
    assert "SÍ PUEDES MANDAR FOTOS" in contexto and "nube.ejemplo.com" in contexto
    assert "SÍ PUEDES MANDAR FOTOS" not in prompt(KB)


@pytest.mark.parametrize(
    "texto",
    [
        # Las dos que vio el dueño en su CRM de pruebas.
        NIEGA,
        "No puedo enviar fotos directamente, pero tengo un enlace donde puedes encontrar algunas imágenes.",
        "Lo siento, no puedo mandarte la foto por aquí.",
        "No puedo enviártela por este chat.",
        "Por ahora enviar imágenes no es posible.",
        "No tengo la capacidad de compartir videos.",
    ],
)
def test_negaciones(texto):
    assert niega_archivos(texto)


@pytest.mark.parametrize(
    "texto",
    [
        "No tengo foto de ese modelo.",
        "No puedo ver la imagen que mandaste, ¿me la cuentas?",
        "No puedo darte un descuento, pero mira la foto.",
        "¿Quieres que te mande la foto?",
        "No puedo pasar por alto ese dato.",
    ],
)
def test_no_son_negaciones(texto):
    assert not niega_archivos(texto)


@pytest.mark.parametrize(
    "texto",
    [
        "¿Te mando la foto?",
        "Te mando la foto en cuanto me digas cuál.",
        "La foto que te mandé es del local.",
        "Aquí tienes los precios.",
    ],
)
def test_no_dan_una_foto_por_mandada(texto):
    assert not afirma_foto_enviada(texto)
