"""Módulo de leitura e validação de QR Code e chaves de NFC-e.

Utiliza OpenCV (`cv2.QRCodeDetector`) e Pillow para decodificar imagens sem
depender de bibliotecas nativas externas como `zbar`, com foco em performance,
proteção contra imagens maliciosas e validação Módulo 11 da chave NFC-e.
"""

from __future__ import annotations

from functools import lru_cache
from io import BytesIO
import re
import time
from typing import Literal
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel


# Limites defensivos contra decompression bombs e uploads excessivos
_MAX_IMAGE_BYTES = 20 * 1024 * 1024  # 20 MB
_MAX_IMAGE_PIXELS = 40_000_000       # ~40 MP
_DEFAULT_MAX_SECONDS = 2.5

_DOMINIOS_SEFAZ_CONHECIDOS = (
    "sefaz",
    "fazenda",
    "svrs",
    "nfce",
    "dfe-portal",
    "gov.br",
    "sefin",
    "sefa",
    "sef.",
)


class QRReadResult(BaseModel):
    """Resultado estruturado da leitura de QR Code ou entrada textual."""

    sucesso: bool
    conteudo: str = ""
    tipo: Literal["url", "chave_acesso", "desconhecido", "vazio"] = "vazio"
    chave_acesso: str = ""
    chave_valida_mod11: bool | None = None
    url_aparenta_sefaz: bool = False
    mensagem: str = ""


def calcular_dv_mod11(chave_43: str) -> int:
    """Calcula o dígito verificador Módulo 11 padrão SEFAZ para os 43 primeiros dígitos."""
    soma = 0
    peso = 2
    for digito in reversed(chave_43):
        soma += int(digito) * peso
        peso = 2 if peso == 9 else peso + 1
    resto = soma % 11
    return 0 if resto in (0, 1) else 11 - resto


def validar_chave_acesso_mod11(chave: str) -> bool:
    """Valida se a chave de 44 dígitos possui dígito verificador Módulo 11 válido."""
    digitos = re.sub(r"\D", "", chave or "")
    if len(digitos) != 44:
        return False
    return calcular_dv_mod11(digitos[:43]) == int(digitos[43])


def _url_aparenta_ser_sefaz(url: str, chave_acesso: str) -> bool:
    """Verifica heuristicamente se a URL corresponde a uma consulta pública NFC-e/SEFAZ."""
    parsed = urlparse(url)
    host = (parsed.netloc or "").lower()
    path_query = f"{parsed.path}?{parsed.query}".lower()

    if any(marcador in host for marcador in _DOMINIOS_SEFAZ_CONHECIDOS):
        return True
    if chave_acesso and ("nfce" in path_query or "chnfe=" in path_query or "p=" in path_query):
        return True
    return False


def extrair_chave_acesso(texto: str) -> str:
    """Extrai a chave de acesso numérica de 44 dígitos de uma URL ou texto."""
    if not texto:
        return ""

    if texto.lower().startswith(("http://", "https://")):
        parsed = urlparse(texto)
        params = parse_qs(parsed.query)
        for param_name in ("p", "chNFe", "chnfe", "chave"):
            valores = params.get(param_name)
            if valores:
                match = re.search(r"(\d{44})", valores[0])
                if match:
                    return match.group(1)

    match_direto = re.search(r"(\d{44})", texto)
    if match_direto:
        return match_direto.group(1)

    apenas_digitos = re.sub(r"\D", "", texto)
    if len(apenas_digitos) == 44:
        return apenas_digitos

    return ""


@lru_cache(maxsize=1)
def _obter_detectores() -> tuple[object, ...]:
    """Instancia os detectores OpenCV uma única vez e reutiliza entre requisições."""
    detectores: list[object] = [cv2.QRCodeDetector()]
    aruco_cls = getattr(cv2, "QRCodeDetectorAruco", None)
    if aruco_cls is not None:
        try:
            detectores.append(aruco_cls())
        except Exception:
            pass
    return tuple(detectores)


def _decodificar_unico(
    detectores: tuple[object, ...],
    img: np.ndarray,
    usar_multi: bool = False,
) -> str:
    """Tenta decodificar uma única variação de imagem sem lançar exceções OpenCV."""
    for detector in detectores:
        try:
            texto, _, _ = detector.detectAndDecode(img)
            if texto and texto.strip():
                return texto.strip()
        except cv2.error:
            pass

        if usar_multi:
            try:
                ok, textos, _, _ = detector.detectAndDecodeMulti(img)
                if ok and textos:
                    for item in textos:
                        if item and item.strip():
                            return item.strip()
            except cv2.error:
                pass
    return ""


def _gerar_variacoes_rapidas(img_bgr: np.ndarray) -> list[np.ndarray]:
    """Variações leves para leitura rápida de fotos bem enquadradas."""
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    variacoes: list[np.ndarray] = [img_bgr, gray]

    if max(h, w) > 1600:
        fator = 1200.0 / max(h, w)
        variacoes.append(cv2.resize(gray, None, fx=fator, fy=fator, interpolation=cv2.INTER_AREA))
    elif min(h, w) < 600:
        variacoes.append(cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC))

    return variacoes


def _gerar_variacoes_avancadas(img_bgr: np.ndarray) -> list[np.ndarray]:
    """Variações para fotos com baixo contraste, compressão, QR pequeno ou cores invertidas."""
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # Reduz imagens enormes antes de filtros pesados para preservar performance
    if max(h, w) > 1600:
        fator = 1200.0 / max(h, w)
        gray = cv2.resize(gray, None, fx=fator, fy=fator, interpolation=cv2.INTER_AREA)

    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    gray_clahe = clahe.apply(gray)

    blur = cv2.GaussianBlur(gray_clahe, (0, 0), sigmaX=1.2)
    sharpened = cv2.addWeighted(gray_clahe, 1.6, blur, -0.6, 0)
    _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    adapt = cv2.adaptiveThreshold(
        gray_clahe, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 10
    )
    invertido = cv2.bitwise_not(gray_clahe)

    candidatos = [gray_clahe, sharpened, otsu, adapt, invertido]

    # Faz upscale em recortes pequenos (comum quando o QR da NFC-e ocupa poucos pixels)
    if min(gray.shape[:2]) < 700:
        candidatos.append(
            cv2.resize(sharpened, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        )

    return candidatos


def _gerar_regioes_cupom(img_bgr: np.ndarray) -> list[np.ndarray]:
    """Gera recortes estratégicos onde o QR Code costuma aparecer em cupons fiscais."""
    h, w = img_bgr.shape[:2]
    if h < 200 or w < 200:
        return []

    regioes = [
        img_bgr[int(h * 0.50) :, :],                                  # Metade inferior
        img_bgr[int(h * 0.60) :, int(w * 0.10) : int(w * 0.90)],      # Rodapé centralizado
        img_bgr[int(h * 0.20) : int(h * 0.80), int(w * 0.10) : int(w * 0.90)],  # Centro
        img_bgr[: int(h * 0.50), :],                                  # Metade superior
    ]
    if w > h:
        regioes.append(img_bgr[:, int(w * 0.50) :])
    return regioes


def _tentar_decodificar_matriz(
    img_bgr: np.ndarray,
    max_segundos: float = _DEFAULT_MAX_SECONDS,
) -> str:
    """Executa pipeline escalonado (rápido -> recortes -> avançado) com limite de tempo."""
    inicio = time.monotonic()
    detectores = _obter_detectores()

    # Fase 1: imagem inteira com variações leves
    for idx, variacao in enumerate(_gerar_variacoes_rapidas(img_bgr)):
        texto = _decodificar_unico(detectores, variacao, usar_multi=(idx == 1))
        if texto:
            return texto
        if (time.monotonic() - inicio) > max_segundos:
            return ""

    # Fase 2: variações avançadas (CLAHE, nitidez, Otsu, adaptativo, invertido) na imagem inteira
    for variacao in _gerar_variacoes_avancadas(img_bgr):
        if (time.monotonic() - inicio) > max_segundos:
            return ""
        texto = _decodificar_unico(detectores, variacao, usar_multi=False)
        if texto:
            return texto

    # Fase 3: recortes estratégicos (rodapé / centro / metades) com upscale automático
    for regiao in _gerar_regioes_cupom(img_bgr):
        for variacao in _gerar_variacoes_rapidas(regiao) + _gerar_variacoes_avancadas(regiao):
            if (time.monotonic() - inicio) > max_segundos:
                return ""
            texto = _decodificar_unico(detectores, variacao, usar_multi=False)
            if texto:
                return texto

    return ""


def processar_entrada_texto(texto: str) -> QRReadResult:
    """Valida e classifica uma URL ou chave de acesso digitada/colada pelo usuário."""
    limpo = (texto or "").strip()
    if not limpo:
        return QRReadResult(
            sucesso=False,
            tipo="vazio",
            mensagem="Nenhuma URL ou chave de acesso foi informada.",
        )

    chave = extrair_chave_acesso(limpo)
    chave_valida = validar_chave_acesso_mod11(chave) if chave else None

    if limpo.lower().startswith(("http://", "https://")):
        aparenta_sefaz = _url_aparenta_ser_sefaz(limpo, chave)
        if aparenta_sefaz:
            msg = "URL da NFC-e identificada com sucesso."
            if chave and chave_valida is False:
                msg += " Aviso: o dígito verificador da chave (Módulo 11) não conferiu."
        else:
            msg = (
                "URL identificada, porém o domínio não aparenta ser de consulta pública "
                "da SEFAZ/NFC-e. Verifique se o link corresponde a um cupom fiscal."
            )
        return QRReadResult(
            sucesso=True,
            conteudo=limpo,
            tipo="url",
            chave_acesso=chave,
            chave_valida_mod11=chave_valida,
            url_aparenta_sefaz=aparenta_sefaz,
            mensagem=msg,
        )

    if chave:
        if chave_valida:
            return QRReadResult(
                sucesso=True,
                conteudo=chave,
                tipo="chave_acesso",
                chave_acesso=chave,
                chave_valida_mod11=True,
                url_aparenta_sefaz=True,
                mensagem="Chave de acesso de 44 dígitos válida (dígito verificador Módulo 11 conferido).",
            )
        return QRReadResult(
            sucesso=False,
            conteudo=chave,
            tipo="chave_acesso",
            chave_acesso=chave,
            chave_valida_mod11=False,
            url_aparenta_sefaz=False,
            mensagem=(
                "Foram encontrados 44 dígitos, mas o dígito verificador (Módulo 11) é inválido. "
                "Verifique se algum número da chave foi digitado incorretamente."
            ),
        )

    return QRReadResult(
        sucesso=False,
        conteudo=limpo,
        tipo="desconhecido",
        mensagem=(
            "O texto informado não parece ser uma URL válida (http/https) "
            "nem uma chave de acesso NFC-e com 44 dígitos."
        ),
    )


def decodificar_qr_imagem(
    image_bytes: bytes,
    max_segundos: float = _DEFAULT_MAX_SECONDS,
) -> QRReadResult:
    """Decodifica um QR Code a partir dos bytes de uma imagem (PNG, JPG, WEBP)."""
    if not image_bytes:
        return QRReadResult(
            sucesso=False,
            tipo="vazio",
            mensagem="Arquivo de imagem vazio.",
        )

    if len(image_bytes) > _MAX_IMAGE_BYTES:
        return QRReadResult(
            sucesso=False,
            tipo="desconhecido",
            mensagem="A imagem excede o limite máximo permitido (20 MB).",
        )

    anterior_max_pixels = Image.MAX_IMAGE_PIXELS
    try:
        Image.MAX_IMAGE_PIXELS = _MAX_IMAGE_PIXELS
        with Image.open(BytesIO(image_bytes)) as img_aberta:
            if (img_aberta.width * img_aberta.height) > _MAX_IMAGE_PIXELS:
                return QRReadResult(
                    sucesso=False,
                    tipo="desconhecido",
                    mensagem="A resolução da imagem excede o limite suportado para processamento seguro.",
                )
            pil_img = ImageOps.exif_transpose(img_aberta).convert("RGB")
    except Image.DecompressionBombError:
        return QRReadResult(
            sucesso=False,
            tipo="desconhecido",
            mensagem="A imagem foi rejeitada por exceder o limite seguro de resolução.",
        )
    except (UnidentifiedImageError, OSError):
        return QRReadResult(
            sucesso=False,
            tipo="desconhecido",
            mensagem="Não foi possível abrir o arquivo enviado. Envie uma imagem válida (PNG, JPG ou WEBP).",
        )
    finally:
        Image.MAX_IMAGE_PIXELS = anterior_max_pixels

    img_rgb = np.array(pil_img)
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

    conteudo = _tentar_decodificar_matriz(img_bgr, max_segundos=max_segundos)

    if not conteudo:
        return QRReadResult(
            sucesso=False,
            tipo="desconhecido",
            mensagem=(
                "Nenhum QR Code pôde ser decodificado na imagem. "
                "Tente enviar um recorte mais próximo e nítido do QR Code ou cole a URL da nota."
            ),
        )

    resultado = processar_entrada_texto(conteudo)
    if not resultado.sucesso and resultado.tipo == "desconhecido":
        return QRReadResult(
            sucesso=True,
            conteudo=conteudo,
            tipo="desconhecido",
            chave_acesso=extrair_chave_acesso(conteudo),
            mensagem="QR Code lido, porém o conteúdo não segue o padrão de URL ou chave da SEFAZ.",
        )

    return resultado
