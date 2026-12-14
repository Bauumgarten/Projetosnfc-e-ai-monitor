"""Módulo de obtenção e parsing de NFC-e (SEFAZ HTML, XML, URL e JSON de exemplo).

Realiza requisições HTTP com tratamento explícito de timeout, bloqueios e CAPTCHAs,
além de fornecer fallback offline confiável via upload de HTML/XML ou notas de exemplo.
"""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import re
from typing import Literal
import xml.etree.ElementTree as ET

from bs4 import BeautifulSoup
from pydantic import BaseModel, Field
import requests


# Diretório padrão das notas de exemplo relativo à raiz do projeto
SAMPLE_DIR = Path(__file__).resolve().parent.parent / "data" / "sample_nfce"

# Mapeamento simplificado de código IBGE da UF (2 primeiros dígitos da chave) para sigla
_CODIGO_UF_MAP: dict[str, str] = {
    "11": "RO", "12": "AC", "13": "AM", "14": "RR", "15": "PA", "16": "AP", "17": "TO",
    "21": "MA", "22": "PI", "23": "CE", "24": "RN", "25": "PB", "26": "PE", "27": "AL",
    "28": "SE", "29": "BA", "31": "MG", "32": "ES", "33": "RJ", "35": "SP", "41": "PR",
    "42": "SC", "43": "RS", "50": "MS", "51": "MT", "52": "GO", "53": "DF",
}

_HEADERS_PADRAO = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "pt-BR,pt;q=0.9,en-US;q=0.8,en;q=0.7",
}

_MARCADORES_CAPTCHA = (
    "recaptcha",
    "hcaptcha",
    "g-recaptcha",
    "cf-turnstile",
    "just a moment",
    "verify you are human",
    "não sou um robô",
    "nao sou um robo",
    "digite os caracteres",
    "código da imagem",
    "codigo da imagem",
)


class ItemNFCe(BaseModel):
    """Representa um item extraído de uma NFC-e."""

    descricao: str
    quantidade: float = Field(ge=0.0)
    unidade: str = "UN"
    valor_unitario: float = Field(ge=0.0)
    valor_total: float = Field(ge=0.0)


class NotaFiscalData(BaseModel):
    """Representa os dados estruturados de uma nota fiscal de consumidor eletrônica."""

    chave_acesso: str = ""
    estabelecimento: str
    cnpj: str = ""
    data_emissao: str
    uf: str = "RS"
    valor_total: float = Field(ge=0.0)
    itens: list[ItemNFCe]
    fonte: str = "sefaz"
    url_origem: str = ""


class NFCeFetchError(Exception):
    """Erro estruturado ao consultar ou interpretar uma NFC-e."""

    def __init__(
        self,
        motivo: Literal[
            "timeout",
            "bloqueio_captcha",
            "erro_http",
            "formato_invalido",
            "chave_invalida",
        ],
        mensagem: str,
    ) -> None:
        super().__init__(mensagem)
        self.motivo = motivo
        self.mensagem = mensagem


def _parse_brl_float(texto: str) -> float:
    """Converte string numérica no padrão brasileiro (ex.: '1.234,56') para float."""
    if not texto:
        return 0.0
    limpo = re.sub(r"[^\d,.-]", "", texto.strip())
    if not limpo:
        return 0.0

    if "," in limpo and "." in limpo:
        # Formato 1.234,56 -> remove separador de milhar e troca vírgula por ponto
        if limpo.rfind(",") > limpo.rfind("."):
            limpo = limpo.replace(".", "").replace(",", ".")
        else:
            limpo = limpo.replace(",", "")
    elif "," in limpo:
        limpo = limpo.replace(",", ".")

    try:
        return float(limpo)
    except ValueError:
        return 0.0


def _normalizar_data_emissao(texto_data: str) -> str:
    """Normaliza datas extraídas (DD/MM/YYYY ou ISO) para 'YYYY-MM-DD HH:MM:SS'."""
    bruto = (texto_data or "").strip()
    if not bruto:
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Tenta formatos brasileiros comuns
    formatos = (
        "%d/%m/%Y %H:%M:%S",
        "%d/%m/%Y %H:%M",
        "%d/%m/%Y",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d",
    )
    for fmt in formatos:
        try:
            dt = datetime.strptime(bruto[:19], fmt)
            return dt.strftime("%Y-%m-%d %H:%M:%S")
        except ValueError:
            continue

    # Tenta ISO 8601 com timezone (comum no XML da NFC-e: 2026-11-18T17:42:10-03:00)
    try:
        dt = datetime.fromisoformat(bruto.replace("Z", "+00:00"))
        return dt.strftime("%Y-%m-%d %H:%M:%S")
    except ValueError:
        return bruto


def construir_url_por_chave(chave_acesso: str, uf_padrao: str = "RS") -> tuple[str, str]:
    """Constrói URL pública de consulta a partir de uma chave de 44 dígitos."""
    digitos = re.sub(r"\D", "", chave_acesso or "")
    if len(digitos) != 44:
        raise NFCeFetchError(
            "chave_invalida",
            "A chave de acesso deve conter exatamente 44 dígitos numéricos.",
        )

    uf = _CODIGO_UF_MAP.get(digitos[:2], uf_padrao.upper())
    if uf == "RS":
        url = f"https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx?chNFe={digitos}"
    elif uf == "SP":
        url = f"https://www.nfce.fazenda.sp.gov.br/NFCeConsultaPublica/Paginas/ConsultaPublica.aspx?chNFe={digitos}"
    else:
        url = f"https://dfe-portal.svrs.rs.gov.br/Dfe/QrCodeNFce?chNFe={digitos}"
    return url, uf


def _contem_captcha_ou_bloqueio(html_lower: str) -> bool:
    """Detecta sinais de CAPTCHA ou barreira anti-bot no HTML retornado."""
    return any(marcador in html_lower for marcador in _MARCADORES_CAPTCHA)


def _limpar_texto(texto: str) -> str:
    """Compacta espaços múltiplos e quebras de linha em uma string."""
    return re.sub(r"\s+", " ", (texto or "")).strip()


def parsear_html_nfce(
    html_content: str,
    url_origem: str = "",
    fonte: str = "html",
) -> NotaFiscalData:
    """Extrai dados e itens de uma página HTML de consulta NFC-e da SEFAZ."""
    if not html_content or not html_content.strip():
        raise NFCeFetchError("formato_invalido", "O conteúdo HTML está vazio.")

    soup = BeautifulSoup(html_content, "html.parser")
    texto_completo = soup.get_text(" ", strip=True)
    html_lower = html_content.lower()

    # Extrai chave de acesso de 44 dígitos se presente no documento
    chave_match = re.search(r"(\d{4}(?:\s*\d{4}){10}|\d{44})", texto_completo)
    chave_acesso = re.sub(r"\D", "", chave_match.group(1)) if chave_match else ""
    uf = _CODIGO_UF_MAP.get(chave_acesso[:2], "RS") if len(chave_acesso) == 44 else "RS"

    # Extrai estabelecimento
    estabelecimento = ""
    for seletor in ("#u20", ".txtTopo", ".NFCo_Estab", "div.txtCenter b", "h1", "h2"):
        el = soup.select_one(seletor)
        if el:
            cand = _limpar_texto(el.get_text())
            if cand and "nfce" not in cand.lower() and len(cand) >= 3:
                estabelecimento = cand
                break
    if not estabelecimento:
        estabelecimento = "Estabelecimento não identificado"

    # Extrai CNPJ
    cnpj_match = re.search(r"CNPJ\s*:?\s*(\d{2}\.\d{3}\.\d{3}/\d{4}-\d{2}|\d{14})", texto_completo, re.I)
    cnpj = cnpj_match.group(1) if cnpj_match else ""

    # Extrai data de emissão
    data_match = re.search(
        r"(?:Emiss[ãa]o|Data)\s*:?\s*(\d{2}/\d{2}/\d{4}(?:\s+\d{2}:\d{2}(?::\d{2})?)?)",
        texto_completo,
        re.I,
    )
    data_emissao = _normalizar_data_emissao(data_match.group(1) if data_match else "")

    # Extrai itens - Layout padrão SVRS / SEFAZ-RS (`#tabResult tr`)
    itens: list[ItemNFCe] = []
    linhas_svrs = soup.select("#tabResult tr") or soup.select("table#tabResult tbody tr")

    for row in linhas_svrs:
        desc_el = row.select_one(".txtTit, .txtTit2")
        if not desc_el:
            continue
        descricao = _limpar_texto(desc_el.get_text())
        if not descricao:
            continue

        qtd_el = row.select_one(".Rqtd")
        un_el = row.select_one(".RUN")
        vunit_el = row.select_one(".RvlUnit")
        vtotal_el = row.select_one(".valor")

        qtd_txt = qtd_el.get_text() if qtd_el else ""
        un_txt = un_el.get_text() if un_el else ""
        vunit_txt = vunit_el.get_text() if vunit_el else ""
        vtotal_txt = vtotal_el.get_text() if vtotal_el else ""

        quantidade = _parse_brl_float(re.sub(r"(?i)qtde\.?\s*:?", "", qtd_txt))
        unidade_match = re.search(r"UN\s*:?\s*([A-Za-z0-9]+)", un_txt, re.I)
        unidade = unidade_match.group(1).upper() if unidade_match else "UN"
        valor_unitario = _parse_brl_float(re.sub(r"(?i)vl\.?\s*unit\.?\s*:?", "", vunit_txt))
        valor_total = _parse_brl_float(vtotal_txt)

        if quantidade <= 0:
            quantidade = 1.0
        if valor_total <= 0 and valor_unitario > 0:
            valor_total = round(quantidade * valor_unitario, 2)
        if valor_unitario <= 0 and valor_total > 0:
            valor_unitario = round(valor_total / quantidade, 2)

        itens.append(
            ItemNFCe(
                descricao=descricao,
                quantidade=round(quantidade, 3),
                unidade=unidade,
                valor_unitario=round(valor_unitario, 2),
                valor_total=round(valor_total, 2),
            )
        )

    # Fallback genérico para tabelas HTML de outros portais estaduais
    if not itens:
        for row in soup.select("table tr"):
            cols = [_limpar_texto(td.get_text()) for td in row.select("td")]
            if len(cols) >= 4:
                # Tenta localizar descrição textual e valores numéricos na linha
                descricao = cols[0]
                if len(descricao) < 3 or any(
                    cab in descricao.lower() for cab in ("descrição", "produto", "código", "item")
                ):
                    continue
                numeros = [_parse_brl_float(c) for c in cols[1:] if re.search(r"\d", c)]
                if len(numeros) >= 2:
                    qtd = numeros[0] if numeros[0] > 0 else 1.0
                    v_total = numeros[-1]
                    v_unit = numeros[-2] if len(numeros) >= 3 else round(v_total / qtd, 2)
                    if v_total > 0:
                        itens.append(
                            ItemNFCe(
                                descricao=descricao,
                                quantidade=round(qtd, 3),
                                unidade="UN",
                                valor_unitario=round(v_unit, 2),
                                valor_total=round(v_total, 2),
                            )
                        )

    if not itens:
        if _contem_captcha_ou_bloqueio(html_lower):
            raise NFCeFetchError(
                "bloqueio_captcha",
                (
                    "O portal da SEFAZ exibiu um desafio de CAPTCHA ou verificação anti-bot, "
                    "impedindo a leitura automática dos itens."
                ),
            )
        raise NFCeFetchError(
            "formato_invalido",
            (
                "Não foi possível localizar itens de compra no HTML recebido. "
                "O portal pode exigir navegação interativa ou ter layout diferente."
            ),
        )

    # Extrai valor total da nota ou soma dos itens
    valor_total = 0.0
    total_el = soup.select_one(".totalNumb.txtMax")
    if total_el:
        valor_total = _parse_brl_float(total_el.get_text())
    if valor_total <= 0:
        total_match = re.search(
            r"(?:Valor\s+(?:a\s+pagar|total)\s*R?\$?\s*:?)\s*([\d.,]+)",
            texto_completo,
            re.I,
        )
        if total_match:
            valor_total = _parse_brl_float(total_match.group(1))
    if valor_total <= 0:
        valor_total = round(sum(item.valor_total for item in itens), 2)

    return NotaFiscalData(
        chave_acesso=chave_acesso,
        estabelecimento=estabelecimento,
        cnpj=cnpj,
        data_emissao=data_emissao,
        uf=uf,
        valor_total=round(valor_total, 2),
        itens=itens,
        fonte=fonte,
        url_origem=url_origem,
    )


def _localname(tag: str) -> str:
    """Remove o namespace XML de uma tag."""
    return tag.split("}", 1)[-1] if "}" in tag else tag


def _find_child_text(parent: ET.Element | None, child_name: str) -> str:
    """Busca o texto de um filho direto ignorando namespace XML."""
    if parent is None:
        return ""
    for child in parent:
        if _localname(child.tag) == child_name and child.text:
            return child.text.strip()
    return ""


def _find_descendant(root: ET.Element, target_name: str) -> ET.Element | None:
    """Busca o primeiro descendente pelo nome local da tag."""
    for elem in root.iter():
        if _localname(elem.tag) == target_name:
            return elem
    return None


def parsear_xml_nfce(xml_content: str, fonte: str = "xml") -> NotaFiscalData:
    """Extrai dados e itens de um arquivo XML padrão NF-e / NFC-e."""
    if not xml_content or not xml_content.strip():
        raise NFCeFetchError("formato_invalido", "O conteúdo XML está vazio.")

    try:
        root = ET.fromstring(xml_content.strip())
    except ET.ParseError as exc:
        raise NFCeFetchError("formato_invalido", f"XML inválido: {exc}") from exc

    inf_nfe = _find_descendant(root, "infNFe")
    if inf_nfe is None:
        raise NFCeFetchError(
            "formato_invalido",
            "Estrutura <infNFe> não encontrada no XML enviado.",
        )

    chave_raw = inf_nfe.attrib.get("Id", "")
    chave_acesso = re.sub(r"\D", "", chave_raw)
    uf = _CODIGO_UF_MAP.get(chave_acesso[:2], "RS") if len(chave_acesso) == 44 else "RS"

    emit = _find_descendant(inf_nfe, "emit")
    estabelecimento = _find_child_text(emit, "xNome") or "Estabelecimento não identificado"
    cnpj = _find_child_text(emit, "CNPJ")

    ide = _find_descendant(inf_nfe, "ide")
    dh_emi = _find_child_text(ide, "dhEmi") or _find_child_text(ide, "dEmi")
    data_emissao = _normalizar_data_emissao(dh_emi)

    itens: list[ItemNFCe] = []
    for elem in inf_nfe:
        if _localname(elem.tag) != "det":
            continue
        prod = _find_descendant(elem, "prod")
        if prod is None:
            continue
        descricao = _find_child_text(prod, "xProd")
        if not descricao:
            continue

        quantidade = float(_find_child_text(prod, "qCom") or 1.0)
        unidade = (_find_child_text(prod, "uCom") or "UN").upper()
        valor_unitario = float(_find_child_text(prod, "vUnCom") or 0.0)
        valor_total = float(_find_child_text(prod, "vProd") or 0.0)

        if valor_total <= 0 and valor_unitario > 0:
            valor_total = round(quantidade * valor_unitario, 2)

        itens.append(
            ItemNFCe(
                descricao=descricao,
                quantidade=round(quantidade, 3),
                unidade=unidade,
                valor_unitario=round(valor_unitario, 2),
                valor_total=round(valor_total, 2),
            )
        )

    if not itens:
        raise NFCeFetchError(
            "formato_invalido",
            "Nenhum item (<det><prod>) foi encontrado no XML informado.",
        )

    icms_tot = _find_descendant(inf_nfe, "ICMSTot")
    v_nf_str = _find_child_text(icms_tot, "vNF")
    valor_total = float(v_nf_str) if v_nf_str else round(sum(i.valor_total for i in itens), 2)

    return NotaFiscalData(
        chave_acesso=chave_acesso,
        estabelecimento=estabelecimento,
        cnpj=cnpj,
        data_emissao=data_emissao,
        uf=uf,
        valor_total=round(valor_total, 2),
        itens=itens,
        fonte=fonte,
    )


def buscar_e_parsear_nfce(
    entrada: str,
    uf_padrao: str = "RS",
    timeout: int = 12,
) -> NotaFiscalData:
    """Consulta a NFC-e via URL ou chave de acesso e retorna os dados estruturados."""
    limpo = (entrada or "").strip()
    if not limpo:
        raise NFCeFetchError("chave_invalida", "Nenhuma URL ou chave de acesso informada.")

    if limpo.lower().startswith(("http://", "https://")):
        url = limpo
    else:
        url, _ = construir_url_por_chave(limpo, uf_padrao=uf_padrao)

    try:
        resp = requests.get(url, headers=_HEADERS_PADRAO, timeout=timeout)
    except requests.Timeout as exc:
        raise NFCeFetchError(
            "timeout",
            f"O portal da SEFAZ demorou mais de {timeout}s para responder.",
        ) from exc
    except requests.RequestException as exc:
        raise NFCeFetchError(
            "erro_http",
            f"Não foi possível conectar ao portal da SEFAZ: {exc}",
        ) from exc

    if resp.status_code in (403, 429):
        raise NFCeFetchError(
            "bloqueio_captcha",
            (
                f"Acesso bloqueado pelo portal da SEFAZ (HTTP {resp.status_code}). "
                "Proteções anti-bot ou limite de requisições estão ativos."
            ),
        )

    if resp.status_code >= 400:
        raise NFCeFetchError(
            "erro_http",
            f"O portal da SEFAZ retornou erro HTTP {resp.status_code}.",
        )

    resp.encoding = resp.encoding or "utf-8"
    return parsear_html_nfce(resp.text, url_origem=url, fonte="sefaz")


def carregar_notas_exemplo(caminho: Path | str | None = None) -> list[NotaFiscalData]:
    """Carrega notas fiscais de exemplo para execução offline e testes."""
    alvo = Path(caminho) if caminho else SAMPLE_DIR / "exemplo_nota_rs.json"
    if not alvo.exists():
        raise FileNotFoundError(f"Arquivo de exemplo não encontrado: {alvo}")

    conteudo = json.loads(alvo.read_text(encoding="utf-8"))
    if isinstance(conteudo, dict):
        conteudo = [conteudo]

    return [NotaFiscalData.model_validate(item) for item in conteudo]
