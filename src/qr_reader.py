"""Módulo de leitura e validação de QR Code e chaves de NFC-e.

Utiliza exclusivamente OpenCV (`cv2.QRCodeDetector`) e Pillow para decodificar
imagens sem depender de bibliotecas nativas externas como `zbar`.
"""

from __future__ import annotations

from io import BytesIO
import re
from typing import Literal
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel


class QRReadResult(BaseModel):
    """Resultado estruturado da leitura de QR Code ou entrada textual."""

    sucesso: bool
    conteudo: str = ""
    tipo: Literal["url", "chave_acesso", "desconhecido", "vazio"] = "vazio"
    chave_acesso: str = ""
    mensagem: str = ""


def extrair_chave_acesso(texto: str) -> str:
    """Extrai a chave de acesso numérica de 44 dígitos de uma URL ou texto."""
    if not texto:
        return ""

    # Tenta extrair de parâmetros comuns de URLs SEFAZ (`p=...` ou `chNFe=...`)
    if texto.lower().startswith(("http://", "https://")):
        parsed = urlparse(texto)
        params = parse_qs(parsed.query)
        for param_name in ("p", "chNFe", "chnfe", "chave"):
            valores = params.get(param_name)
            if valores:
                match = re.search(r"(\d{44})", valores[0])
                if match:
                    return match.group(1)

    # Busca sequência contínua de 44 dígitos ou dígitos separados por espaços/pontuação
    match_direto = re.search(r"(\d{44})", texto)
    if match_direto:
        return match_direto.group(1)

    apenas_digitos = re.sub(r"\D", "", texto)
    if len(apenas_digitos) == 44:
        return apenas_digitos

    return ""


def _criar_detectores() -> list[object]:
    """Instancia os detectores de QR Code disponíveis no OpenCV."""
    detectores: list[object] = []
    aruco_cls = getattr(cv2, "QRCodeDetectorAruco", None)
    if aruco_cls is not None:
        try:
            detectores.append(aruco_cls())
        except Exception:
            pass
    detectores.append(cv2.QRCodeDetector())
    return detectores


def _executar_detectores(detectores: list[object], img: np.ndarray) -> str:
    """Tenta decodificar uma única imagem usando todos os detectores configurados."""
    for detector in detectores:
        try:
            texto, _, _ = detector.detectAndDecode(img)
            if texto and texto.strip():
                return texto.strip()
        except cv2.error:
            pass

        try:
            ok, textos, _, _ = detector.detectAndDecodeMulti(img)
            if ok and textos:
                for item in textos:
                    if item and item.strip():
                        return item.strip()
        except cv2.error:
            pass
    return ""


def _gerar_variacoes_imagem(img_bgr: np.ndarray) -> list[np.ndarray]:
    """Gera variações de contraste, escala e binarização para fotos reais de cupom."""
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # Normaliza dimensões muito grandes (comuns em câmeras modernas) ou muito pequenas
    variacoes_base: list[np.ndarray] = [img_bgr, gray]
    if max(h, w) > 1600:
        fator = 1200.0 / max(h, w)
        variacoes_base.append(
            cv2.resize(gray, None, fx=fator, fy=fator, interpolation=cv2.INTER_AREA)
        )
    elif max(h, w) < 900:
        variacoes_base.append(
            cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        )

    # Melhora contraste local (útil para papel térmico com iluminação irregular)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    gray_clahe = clahe.apply(gray)

    # Nitidez leve para compensar compressão JPEG (ex.: imagens vindas do WhatsApp)
    blur = cv2.GaussianBlur(gray_clahe, (0, 0), sigmaX=1.2)
    sharpened = cv2.addWeighted(gray_clahe, 1.6, blur, -0.6, 0)

    # Binarização Otsu e adaptativa
    _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    adapt_31 = cv2.adaptiveThreshold(
        gray_clahe, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 10
    )
    adapt_51 = cv2.adaptiveThreshold(
        gray_clahe, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 51, 12
    )

    return variacoes_base + [gray_clahe, sharpened, otsu, adapt_31, adapt_51]


def _gerar_regioes_interesse(img_bgr: np.ndarray) -> list[np.ndarray]:
    """Gera recortes estratégicos onde o QR Code costuma ficar em cupons fiscais."""
    h, w = img_bgr.shape[:2]
    regioes: list[np.ndarray] = [img_bgr]

    if h >= 200 and w >= 200:
        # Em cupons verticais, o QR Code quase sempre fica na metade ou terço inferior
        regioes.extend(
            [
                img_bgr[h // 2 :, :],
                img_bgr[int(h * 0.55) :, :],
                img_bgr[: h // 2, :],
                img_bgr[int(h * 0.2) : int(h * 0.8), int(w * 0.1) : int(w * 0.9)],
            ]
        )
        if w > h:
            regioes.extend([img_bgr[:, w // 2 :], img_bgr[:, : w // 2]])

    return regioes


def _tentar_decodificar_matriz(img_bgr: np.ndarray) -> str:
    """Executa múltiplas estratégias de recorte e pré-processamento para ler o QR Code."""
    detectores = _criar_detectores()

    # Primeiro tenta imagem inteira (rápido quando o QR já está bem enquadrado)
    for variacao in _gerar_variacoes_imagem(img_bgr):
        texto = _executar_detectores(detectores, variacao)
        if texto:
            return texto

    # Se falhar, testa recortes automáticos do cupom (rodapé, centro, metades)
    for regiao in _gerar_regioes_interesse(img_bgr)[1:]:
        for variacao in _gerar_variacoes_imagem(regiao):
            texto = _executar_detectores(detectores, variacao)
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

    if limpo.lower().startswith(("http://", "https://")):
        return QRReadResult(
            sucesso=True,
            conteudo=limpo,
            tipo="url",
            chave_acesso=chave,
            mensagem="URL da NFC-e identificada com sucesso.",
        )

    if chave:
        return QRReadResult(
            sucesso=True,
            conteudo=chave,
            tipo="chave_acesso",
            chave_acesso=chave,
            mensagem="Chave de acesso de 44 dígitos identificada com sucesso.",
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


def decodificar_qr_imagem(image_bytes: bytes) -> QRReadResult:
    """Decodifica um QR Code a partir dos bytes de uma imagem (PNG, JPG, WEBP)."""
    if not image_bytes:
        return QRReadResult(
            sucesso=False,
            tipo="vazio",
            mensagem="Arquivo de imagem vazio.",
        )

    try:
        pil_img = ImageOps.exif_transpose(Image.open(BytesIO(image_bytes))).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        return QRReadResult(
            sucesso=False,
            tipo="desconhecido",
            mensagem=f"Não foi possível abrir a imagem enviada: {exc}",
        )

    img_rgb = np.array(pil_img)
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

    conteudo = _tentar_decodificar_matriz(img_bgr)

    if not conteudo:
        return QRReadResult(
            sucesso=False,
            tipo="desconhecido",
            mensagem=(
                "Nenhum QR Code pôde ser decodificado na imagem. "
                "Tente enviar uma foto mais nítida/enquadrada ou cole a URL da nota."
            ),
        )

    resultado = processar_entrada_texto(conteudo)
    if not resultado.sucesso:
        # Retorna o conteúdo bruto lido caso o QR não seja uma URL padrão
        return QRReadResult(
            sucesso=True,
            conteudo=conteudo,
            tipo="desconhecido",
            chave_acesso=extrair_chave_acesso(conteudo),
            mensagem="QR Code lido, porém o conteúdo não segue o padrão de URL da SEFAZ.",
        )

    return resultado
