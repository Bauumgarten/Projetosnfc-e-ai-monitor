"""Camada de análise semântica (IA com Pydantic + fallback heurístico local).

Implementa categorização estrita de itens e geração de diagnósticos financeiros e
nutricionais sob regras rígidas anti-alucinação, zero matemática no LLM e tom neutro.
"""

from __future__ import annotations

import json
import os
import re
from typing import TYPE_CHECKING, Any, Literal
import unicodedata

from openai import OpenAI
from pydantic import BaseModel, Field

from src.nfce_parser import ItemNFCe, NotaFiscalData

if TYPE_CHECKING:
    from src.metrics import MetricasCompra


CategoriaItem = Literal[
    "Hortifrúti",
    "Mercearia Básica",
    "Proteínas",
    "Laticínios",
    "Bebidas",
    "Ultraprocessados/Snacks",
    "Limpeza/Higiene",
    "Outros",
]

PerfilNutricional = Literal[
    "In natura / Minimamente processado",
    "Processado",
    "Ultraprocessado",
    "Não alimentício",
]

ClassificacaoFinanceira = Literal["Essencial", "Não essencial / Supérfluo"]
NivelConfianca = Literal["alta", "media", "baixa"]
SinalNutricionalEspecifico = Literal[
    "Açúcar adicionado",
    "Sódio elevado",
    "Açúcar e sódio elevados",
    "Sem alerta evidente",
    "Não aplicável",
]


class ItemCategorizadoLLM(BaseModel):
    """Schema Pydantic estrito retornado pelo classificador (sem matemática)."""

    descricao_original: str = Field(
        description="String exata da descrição conforme aparece na nota fiscal."
    )
    nome_normalizado: str = Field(
        description="Tradução clara e legível da abreviação do cupom fiscal."
    )
    categoria: CategoriaItem
    perfil_nutricional: PerfilNutricional
    classificacao_financeira: ClassificacaoFinanceira
    sinal_acucar_sodio: SinalNutricionalEspecifico = Field(
        default="Não aplicável",
        description=(
            "Sinal conservador de açúcar adicionado ou sódio elevado quando evidente no nome "
            "do item; caso contrário 'Sem alerta evidente' ou 'Não aplicável'."
        ),
    )
    confianca: NivelConfianca
    evidencia: str = Field(
        description="Justificativa curta baseada exclusivamente no texto do item."
    )


class LoteCategorizacaoLLM(BaseModel):
    """Envelope estruturado para categorização em lote."""

    itens: list[ItemCategorizadoLLM]


class ItemAnalisado(ItemCategorizadoLLM):
    """Item categorizado acrescido dos valores numéricos exatos da nota fiscal."""

    quantidade: float
    unidade: str
    valor_unitario: float
    valor_total: float


class DiagnosticoLLM(BaseModel):
    """Schema Pydantic para o diagnóstico textual neutro baseado em métricas prontas."""

    resumo_geral: str = Field(
        description="Síntese objetiva da compra usando apenas os números já fornecidos."
    )
    observacoes_financeiras: list[str] = Field(
        description="Observações factuais e neutras sobre essencialidade e categorias."
    )
    observacoes_nutricionais: list[str] = Field(
        description="Observações factuais e neutras sobre o equilíbrio NOVA da compra."
    )
    sugestoes_praticas: list[str] = Field(
        description="Sugestões opcionais, práticas e sem julgamentos morais."
    )


class DiagnosticoCompra(DiagnosticoLLM):
    """Diagnóstico completo acompanhado de metadados de execução."""

    modo_analise: Literal["llm", "heuristico_fallback"]
    modelo_utilizado: str
    aviso_modo: str = ""
    itens_baixa_confianca: list[str] = Field(default_factory=list)


_SYSTEM_PROMPT_CATEGORIZACAO = """Você é um especialista em classificação de itens de supermercado (classificação NOVA do Guia Alimentar Brasileiro e orçamento doméstico).

REGRAS OBRIGATÓRIAS:
1. Baseie-se EXCLUSIVAMENTE no texto da descrição original de cada item fornecido. Nunca invente marca, sabor, peso ou ingrediente que não esteja explícito na sigla.
2. Preserve `descricao_original` exatamente idêntica à string de entrada.
3. Se a abreviação do cupom for ambígua, genérica ou insuficiente para identificar o produto com segurança (ex.: "ITEM PROMO CX 01", "DIVERSOS", códigos sem nome claro), marque obrigatoriamente `confianca="baixa"` e explique na `evidencia` que a descrição é ambígua, em vez de adivinhar.
4. Use apenas as categorias permitidas: "Hortifrúti", "Mercearia Básica", "Proteínas", "Laticínios", "Bebidas", "Ultraprocessados/Snacks", "Limpeza/Higiene", "Outros".
5. Use apenas os perfis nutricionais permitidos: "In natura / Minimamente processado", "Processado", "Ultraprocessado", "Não alimentício".
6. Use apenas as classificações financeiras permitidas: "Essencial", "Não essencial / Supérfluo".
7. Para `sinal_acucar_sodio`, use "Açúcar adicionado", "Sódio elevado" ou "Açúcar e sódio elevados" APENAS quando o tipo do produto tornar isso evidente (ex.: refrigerantes/biscoitos recheados para açúcar; salgadinhos/embutidos/temperos prontos para sódio). Para alimentos in natura ou minimamente processados sem adição, use "Sem alerta evidente". Para itens não alimentícios ou ambíguos (`confianca="baixa"`), use "Não aplicável".
8. Não faça cálculos matemáticos nem estime valores.
9. Mantenha `evidencia` curta, objetiva e estritamente ancorada nos termos da descrição.
"""

_SYSTEM_PROMPT_DIAGNOSTICO = """Você é um assistente de organização financeira doméstica e educação nutricional.

REGRAS OBRIGATÓRIAS:
1. ZERO MATEMÁTICA: Todos os totais, percentuais e índices já foram calculados de forma determinística e estão no JSON de entrada. NÃO recalcule, NÃO arredonde de forma diferente e NÃO invente números que não estejam explicitamente fornecidos.
2. PROIBIÇÃO DE ALUCINAÇÃO: Cite apenas os itens, categorias e valores presentes no payload recebido. Se houver itens com `confianca="baixa"`, reconheça explicitamente a incerteza sem assumir o que seriam.
3. TOM NEUTRO, EMPÁTICO E SEM VIÉS: É estritamente proibido usar julgamentos morais, culpa ou adjetivos pejorativos (ex.: nunca diga "alimentação ruim", "lixo", "desperdício", "falta de controle").
4. FOCO PRÁTICO: Apresente fatos objetivos baseados nos indicadores fornecidos e ofereça até 3 sugestões práticas e opcionais de substituição ou equilíbrio (ex.: trocar gradualmente parte de bebidas açucaradas ou snacks por frutas ou opções minimamente processadas, caso aplicável aos itens da nota).
"""


def _normalizar_texto_busca(texto: str) -> str:
    """Remove acentos e padroniza caixa alta para casamento heurístico."""
    sem_acento = "".join(
        ch for ch in unicodedata.normalize("NFKD", texto or "") if not unicodedata.combining(ch)
    )
    return re.sub(r"\s+", " ", sem_acento.upper()).strip()


def _expandir_abreviacoes_comuns(desc: str) -> str:
    """Traduz abreviações comuns de cupom fiscal para forma mais legível."""
    substituicoes: list[tuple[str, str]] = [
        (r"\bBISC\b", "Biscoito"),
        (r"\bRECH\b", "Recheado"),
        (r"\bCHOC\b", "Chocolate"),
        (r"\bREFRIG\b", "Refrigerante"),
        (r"\bRESF\b", "Resfriado"),
        (r"\bDET\b", "Detergente"),
        (r"\bLIQ\b", "Líquido"),
        (r"\bPAPEL HIG\b", "Papel Higiênico"),
        (r"\bFD\b", "Fardo"),
        (r"\bIOGURTE NAT\b", "Iogurte Natural"),
        (r"\bDESN\b", "Desnatado"),
        (r"\bQUEIJO MUSS\b", "Queijo Mussarela"),
        (r"\bFAT\b", "Fatiado"),
        (r"\bMACARRAO ESPAG\b", "Macarrão Espaguete"),
        (r"\bSALGAD\b", "Salgadinho"),
        (r"\bQJ\b", "Queijo"),
        (r"\bTORR MOIDO\b", "Torrado e Moído"),
        (r"\bTP1\b|\bT1\b", "Tipo 1"),
        (r"\bGDE\b", "Grande"),
        (r"\bBOV\b", "Bovino"),
        (r"\bLAV\b", "Lavado"),
        (r"\bINTEG\b", "Integral"),
    ]
    resultado = desc
    for padrao, troca in substituicoes:
        resultado = re.sub(padrao, troca, resultado, flags=re.IGNORECASE)
    return resultado.title()


# Regras heurísticas ordenadas por especificidade (mais específicas primeiro)
_REGRAS_HEURISTICAS: list[
    tuple[
        tuple[str, ...],
        CategoriaItem,
        PerfilNutricional,
        ClassificacaoFinanceira,
        SinalNutricionalEspecifico,
        NivelConfianca,
        str,
    ]
] = [
    # Limpeza e Higiene
    (
        (
            "DETERGENTE", "DET ", "SABAO", "AMACIANTE", "AGUA SANIT", "DESINFET",
            "PAPEL HIG", "PAPEL TOALHA", "PASTA DENT", "CREME DENT", "ESCOVA DENT",
            "SHAMPOO", "CONDICIONADOR", "SABONETE", "DESODORANTE", "ESPONJA",
            "SACO LIXO", "ALCOOL 70", "LIMPADOR", "ALVEJANTE",
        ),
        "Limpeza/Higiene",
        "Não alimentício",
        "Essencial",
        "Não aplicável",
        "alta",
        "Termo indica item de limpeza doméstica ou higiene pessoal.",
    ),
    # Ultraprocessados salgados / embutidos (sódio elevado)
    (
        (
            "SALGAD", "CHIPS", "MIOJO", "INSTANTAN", "NUGGETS",
            "LASANHA CONG", "PIZZA CONG", "TEMPERO PRONTO",
            "SAZON", "SALSICHA", "MORTADELA", "PRESUNTO", "APRESUNTADO", "HAMBURGUER",
        ),
        "Ultraprocessados/Snacks",
        "Ultraprocessado",
        "Não essencial / Supérfluo",
        "Sódio elevado",
        "alta",
        "Descrição aponta ultraprocessado salgado, embutido ou tempero pronto.",
    ),
    # Ultraprocessados doces / biscoitos (açúcar adicionado)
    (
        (
            "BISC", "BOLACHA", "CHOCOLATE", "BOMBOM", "SORVETE",
            "BALA ", "CHICLETE", "WAFER", "ACHOCOLAT", "PETIT SUISSE",
        ),
        "Ultraprocessados/Snacks",
        "Ultraprocessado",
        "Não essencial / Supérfluo",
        "Açúcar adicionado",
        "alta",
        "Descrição aponta alimento doce ou biscoito formulado industrialmente.",
    ),
    # Bebidas ultraprocessadas ou alcoólicas
    (
        (
            "REFRIG", "REFRIGERANTE", "COLA ", "GUARANA", "ENERGETICO", "NECTAR",
            "REFRESCO", "SUCO PO", "TANG ", "CHA PRONTO",
        ),
        "Bebidas",
        "Ultraprocessado",
        "Não essencial / Supérfluo",
        "Açúcar adicionado",
        "alta",
        "Descrição indica bebida adoçada ou formulada industrialmente.",
    ),
    (
        ("CERVEJA", "VINHO", "WHISKY", "VODKA", "ESPUMANTE", "CHOPP"),
        "Bebidas",
        "Processado",
        "Não essencial / Supérfluo",
        "Não aplicável",
        "alta",
        "Descrição indica bebida alcoólica.",
    ),
    (
        ("AGUA MINERAL", "AGUA S/ GAS", "AGUA C/ GAS", "AGUA SEM GAS", "AGUA COM GAS"),
        "Bebidas",
        "In natura / Minimamente processado",
        "Essencial",
        "Sem alerta evidente",
        "alta",
        "Descrição indica água envasada para consumo.",
    ),
    (
        ("SUCO INTEGRAL", "SUCO NAT", "AGUA DE COCO"),
        "Bebidas",
        "In natura / Minimamente processado",
        "Essencial",
        "Sem alerta evidente",
        "media",
        "Descrição indica bebida à base de fruta sem indicação de aditivos.",
    ),
    # Mercearia Básica Processada (antes de Hortifrúti para evitar colisão com 'TOMATE')
    (
        ("EXTRATO TOMATE", "PAO FRANCES", "PAO FORMA", "MOLHO TOMATE", "ATUM LATA", "SARDINHA"),
        "Mercearia Básica",
        "Processado",
        "Essencial",
        "Sódio elevado",
        "media",
        "Item culinário processado ou panificado básico com adição de sal.",
    ),
    # Hortifrúti
    (
        (
            "BANANA", "MACA ", "LARANJA", "LIMAO", "TOMATE", "CEBOLA", "ALHO",
            "BATATA", "CENOURA", "ALFACE", "BROCOLIS", "MAMAO", "MELANCIA", "UVA ",
            "ABACATE", "COUVE", "PIMENTAO", "ABOBRINHA", "MANDIOCA", "MORANGO",
            "PERA ", "MANGA ", "MELAO", "ABACAXI", "PEPINO", "BETERRABA", "CHEIRO VERDE",
            "RUCULA", "ESPINAFRE", "REPOLHO",
        ),
        "Hortifrúti",
        "In natura / Minimamente processado",
        "Essencial",
        "Sem alerta evidente",
        "alta",
        "Termo corresponde a fruta, legume ou verdura fresca.",
    ),
    # Proteínas in natura / minimamente processadas
    (
        (
            "FRANGO", "PEITO ", "COXA ", "SOBRECOXA", "CARNE", "PATINHO", "ACEM",
            "ALCATRA", "PICANHA", "COXAO", "COSTELA", "BIFE", "MOIDA", "SUINO",
            "BISTECA", "LOMBO", "PEIXE", "TILAPIA", "SALMAO", "FILE ", "OVO", "OVOS",
        ),
        "Proteínas",
        "In natura / Minimamente processado",
        "Essencial",
        "Sem alerta evidente",
        "alta",
        "Descrição identifica corte de carne, ave, peixe ou ovos.",
    ),
    # Laticínios
    (
        ("LEITE CONDENSADO", "CREME DE LEITE", "DOCE DE LEITE"),
        "Laticínios",
        "Ultraprocessado",
        "Não essencial / Supérfluo",
        "Açúcar adicionado",
        "alta",
        "Derivado lácteo açucarado ou formulado para sobremesa.",
    ),
    (
        ("IOGURTE NAT", "LEITE UHT", "LEITE INT", "LEITE DESN", "LEITE SEMI", "LEITE "),
        "Laticínios",
        "In natura / Minimamente processado",
        "Essencial",
        "Sem alerta evidente",
        "alta",
        "Descrição indica leite fluido ou iogurte natural sem saborização explícita.",
    ),
    (
        ("QUEIJO", "MUSS", "REQUEIJAO", "MANTEIGA", "RICOTA", "COTTAGE", "IOGURTE"),
        "Laticínios",
        "Processado",
        "Essencial",
        "Sódio elevado",
        "media",
        "Derivado lácteo tradicional (queijo/requeijão/manteiga com adição de sal).",
    ),
    # Mercearia Básica
    (
        ("ACUCAR",),
        "Mercearia Básica",
        "Processado",
        "Essencial",
        "Açúcar adicionado",
        "alta",
        "Ingrediente culinário de açúcar refinado/cristal.",
    ),
    (
        (
            "ARROZ", "FEIJAO", "MACARRAO", "MASSA ", "FARINHA", "TRIGO",
            "SAL ", "OLEO ", "AZEITE", "CAFE", "AVEIA", "LENTILHA", "GRAO DE BICO",
            "FUBA", "POLENTA", "TAPIOCA", "MILHO PIPOCA", "CHA ",
        ),
        "Mercearia Básica",
        "In natura / Minimamente processado",
        "Essencial",
        "Sem alerta evidente",
        "alta",
        "Item básico de despensa minimamente processado ou ingrediente culinário.",
    ),
]


def _categorizar_item_heuristico(item: ItemNFCe) -> ItemAnalisado:
    """Classifica um único item usando regras determinísticas conservadoras."""
    norm = _normalizar_texto_busca(item.descricao)
    nome_normalizado = _expandir_abreviacoes_comuns(item.descricao)

    for palavras, categoria, perfil, fin, sinal, conf, evidencia in _REGRAS_HEURISTICAS:
        if any(p in norm for p in palavras):
            return ItemAnalisado(
                descricao_original=item.descricao,
                nome_normalizado=nome_normalizado,
                categoria=categoria,
                perfil_nutricional=perfil,
                classificacao_financeira=fin,
                sinal_acucar_sodio=sinal,
                confianca=conf,
                evidencia=f"{evidencia} (Base: '{item.descricao}')",
                quantidade=item.quantidade,
                unidade=item.unidade,
                valor_unitario=item.valor_unitario,
                valor_total=item.valor_total,
            )

    # Fallback conservador para abreviações ou códigos ambíguos
    return ItemAnalisado(
        descricao_original=item.descricao,
        nome_normalizado=nome_normalizado,
        categoria="Outros",
        perfil_nutricional="Não alimentício",
        classificacao_financeira="Não essencial / Supérfluo",
        sinal_acucar_sodio="Não aplicável",
        confianca="baixa",
        evidencia=(
            f"Descrição '{item.descricao}' ambígua ou sem correspondência inequívoca; "
            "marcada com baixa confiança para evitar suposições."
        ),
        quantidade=item.quantidade,
        unidade=item.unidade,
        valor_unitario=item.valor_unitario,
        valor_total=item.valor_total,
    )


def _criar_cliente_openai(api_key: str, model: str) -> OpenAI:
    """Instancia cliente compatível com OpenAI (ou Gemini via endpoint compatível)."""
    base_url = os.getenv("LLM_BASE_URL", "").strip()
    if not base_url and model.lower().startswith("gemini"):
        base_url = "https://generativelanguage.googleapis.com/v1beta/openai/"

    if base_url:
        return OpenAI(api_key=api_key, base_url=base_url)
    return OpenAI(api_key=api_key)


def _resolver_config_llm(
    api_key: str | None = None,
    model: str | None = None,
) -> tuple[str, str]:
    """Resolve credencial e modelo a partir dos parâmetros ou variáveis de ambiente."""
    chave = (api_key if api_key is not None else os.getenv("LLM_API_KEY", "")).strip()
    modelo = (model if model is not None else os.getenv("LLM_MODEL", "")).strip() or "gpt-4o-mini"
    return chave, modelo


def _reconciliar_itens_llm(
    itens_originais: list[ItemNFCe],
    itens_llm: list[ItemCategorizadoLLM],
) -> list[ItemAnalisado]:
    """Garante correspondência 1:1 com a nota e acopla valores numéricos exatos."""
    mapa_por_desc: dict[str, ItemCategorizadoLLM] = {}
    for cat in itens_llm:
        chave = cat.descricao_original.strip().upper()
        if chave not in mapa_por_desc:
            mapa_por_desc[chave] = cat

    resultado: list[ItemAnalisado] = []
    for idx, orig in enumerate(itens_originais):
        chave = orig.descricao.strip().upper()
        encontrado = mapa_por_desc.get(chave)
        if encontrado is None and idx < len(itens_llm):
            # Fallback posicional mantendo a descrição exata da nota
            encontrado = itens_llm[idx]

        if encontrado is None:
            resultado.append(_categorizar_item_heuristico(orig))
            continue

        resultado.append(
            ItemAnalisado(
                descricao_original=orig.descricao,
                nome_normalizado=encontrado.nome_normalizado.strip() or orig.descricao.title(),
                categoria=encontrado.categoria,
                perfil_nutricional=encontrado.perfil_nutricional,
                classificacao_financeira=encontrado.classificacao_financeira,
                sinal_acucar_sodio=encontrado.sinal_acucar_sodio,
                confianca=encontrado.confianca,
                evidencia=encontrado.evidencia.strip() or f"Classificação baseada em '{orig.descricao}'.",
                quantidade=orig.quantidade,
                unidade=orig.unidade,
                valor_unitario=orig.valor_unitario,
                valor_total=orig.valor_total,
            )
        )
    return resultado


def categorizar_itens(
    itens: list[ItemNFCe],
    api_key: str | None = None,
    model: str | None = None,
) -> tuple[list[ItemAnalisado], Literal["llm", "heuristico_fallback"], str, str]:
    """Categoriza os itens usando LLM (Pydantic estrito) ou fallback heurístico.

    Retorna: (itens_analisados, modo_utilizado, modelo_utilizado, aviso)
    """
    if not itens:
        return [], "heuristico_fallback", "heuristico-local-v1", ""

    chave, modelo = _resolver_config_llm(api_key, model)
    if not chave:
        analisados = [_categorizar_item_heuristico(item) for item in itens]
        return (
            analisados,
            "heuristico_fallback",
            "heuristico-local-v1",
            "Nenhuma LLM_API_KEY configurada. Análise realizada pelo motor heurístico offline.",
        )

    payload_itens = [
        {"indice": i, "descricao_original": item.descricao, "unidade": item.unidade}
        for i, item in enumerate(itens)
    ]
    user_prompt = (
        "Classifique cada item abaixo preservando exatamente `descricao_original`.\n"
        f"Itens:\n{json.dumps(payload_itens, ensure_ascii=False, indent=2)}"
    )

    try:
        client = _criar_cliente_openai(chave, modelo)
        try:
            completion = client.beta.chat.completions.parse(
                model=modelo,
                temperature=0.0,
                messages=[
                    {"role": "system", "content": _SYSTEM_PROMPT_CATEGORIZACAO},
                    {"role": "user", "content": user_prompt},
                ],
                response_format=LoteCategorizacaoLLM,
            )
            parsed = completion.choices[0].message.parsed
            if parsed is None:
                raise ValueError("Resposta estruturada vazia do provedor LLM.")
        except Exception:
            # Segunda tentativa usando JSON mode padrão + validação Pydantic explícita
            schema_json = json.dumps(LoteCategorizacaoLLM.model_json_schema(), ensure_ascii=False)
            completion = client.chat.completions.create(
                model=modelo,
                temperature=0.0,
                response_format={"type": "json_object"},
                messages=[
                    {
                        "role": "system",
                        "content": (
                            f"{_SYSTEM_PROMPT_CATEGORIZACAO}\n\n"
                            f"Responda EXCLUSIVAMENTE um JSON válido aderente ao schema:\n{schema_json}"
                        ),
                    },
                    {"role": "user", "content": user_prompt},
                ],
            )
            raw_json = completion.choices[0].message.content or "{}"
            parsed = LoteCategorizacaoLLM.model_validate_json(raw_json)

        analisados = _reconciliar_itens_llm(itens, parsed.itens)
        return analisados, "llm", modelo, ""
    except Exception as exc:
        analisados = [_categorizar_item_heuristico(item) for item in itens]
        return (
            analisados,
            "heuristico_fallback",
            "heuristico-local-v1",
            f"Falha ao consultar LLM ({exc}). Contingência heurística local aplicada.",
        )


def _gerar_diagnostico_heuristico(
    nota: NotaFiscalData,
    itens_analisados: list[ItemAnalisado],
    metricas_dict: dict[str, Any],
    aviso: str,
) -> DiagnosticoCompra:
    """Gera diagnóstico factual, neutro e sem matemática no texto usando métricas prontas."""
    valor_total = float(metricas_dict.get("valor_total_itens", nota.valor_total))
    idx_essencial = float(metricas_dict.get("indice_essencialidade", 0.0))
    pct_nao_essencial = float(metricas_dict.get("pct_nao_essencial", 0.0))
    pct_in_natura = float(metricas_dict.get("pct_in_natura_alimentos", 0.0))
    pct_proc = float(metricas_dict.get("pct_processado_alimentos", 0.0))
    pct_ultra = float(metricas_dict.get("pct_ultraprocessado_alimentos", 0.0))
    categorias = metricas_dict.get("gastos_por_categoria", [])

    top_cat_txt = ""
    if categorias:
        top = categorias[0]
        top_cat_txt = (
            f" A categoria com maior participação financeira foi {top['categoria']} "
            f"(R$ {top['valor_total']:.2f}, equivalente a {top['percentual']:.1f}% do total)."
        )

    resumo = (
        f"Compra registrada em {nota.estabelecimento} ({nota.data_emissao[:10]}), "
        f"totalizando R$ {valor_total:.2f} distribuídos em {len(itens_analisados)} itens.{top_cat_txt}"
    )

    obs_fin = [
        (
            f"Índice de essencialidade financeira de {idx_essencial:.1f}% "
            f"(R$ {float(metricas_dict.get('valor_essencial', 0.0)):.2f} em itens essenciais "
            f"e {pct_nao_essencial:.1f}% em itens não essenciais / supérfluos)."
        )
    ]
    if len(categorias) >= 2:
        seg = categorias[1]
        obs_fin.append(
            f"A segunda maior categoria foi {seg['categoria']}, com R$ {seg['valor_total']:.2f} ({seg['percentual']:.1f}%)."
        )

    obs_nutri = []
    valor_alimentos = float(metricas_dict.get("valor_total_alimentos", 0.0))
    idx_saude = float(metricas_dict.get("indice_saudabilidade_nutricional", 0.0))
    qtd_acucar = int(metricas_dict.get("qtd_alerta_acucar", 0))
    qtd_sodio = int(metricas_dict.get("qtd_alerta_sodio", 0))
    valor_acucar_sodio = float(metricas_dict.get("valor_alerta_acucar_sodio", 0.0))

    if valor_alimentos > 0:
        obs_nutri.append(
            f"Índice de saudabilidade nutricional (base NOVA) de {idx_saude:.1f}% sobre os alimentos "
            f"(R$ {valor_alimentos:.2f}): {pct_in_natura:.1f}% in natura/minimamente processados, "
            f"{pct_proc:.1f}% processados e {pct_ultra:.1f}% ultraprocessados."
        )
        if qtd_acucar > 0 or qtd_sodio > 0:
            obs_nutri.append(
                f"Sinais de atenção nutricional (quando aplicável): {qtd_acucar} item(ns) com "
                f"açúcar adicionado provável e {qtd_sodio} item(ns) com sódio elevado provável "
                f"(somando R$ {valor_acucar_sodio:.2f})."
            )
        else:
            obs_nutri.append(
                "Não foram identificados itens alimentícios com sinal evidente de açúcar adicionado ou sódio elevado."
            )
    else:
        obs_nutri.append("Esta nota fiscal não apresentou itens alimentícios identificados com segurança.")

    itens_baixa = [
        f"{item.descricao_original} (R$ {item.valor_total:.2f})"
        for item in itens_analisados
        if item.confianca == "baixa"
    ]
    if itens_baixa:
        obs_nutri.append(
            f"Há {len(itens_baixa)} item(ns) com descrição abreviada/ambígua classificado(s) com baixa confiança."
        )

    sugestoes: list[str] = []
    ultras = [i for i in itens_analisados if i.perfil_nutricional == "Ultraprocessado"]
    if ultras and pct_ultra > 15.0:
        exemplos = ", ".join(i.nome_normalizado for i in ultras[:2])
        sugestoes.append(
            f"Caso deseje ampliar ainda mais a parcela in natura em compras futuras, considere "
            f"alternar parte de itens como {exemplos} com frutas da estação, castanhas ou preparações caseiras simples."
        )
    if pct_nao_essencial > 25.0:
        sugestoes.append(
            "Para planejar o orçamento do próximo mês, você pode definir um teto específico para a categoria de itens não essenciais antes de ir ao mercado."
        )
    if itens_baixa:
        sugestoes.append(
            "Revise os itens marcados com baixa confiança para confirmar se correspondem a alimentos ou produtos de bazar/limpeza."
        )
    if not sugestoes:
        sugestoes.append(
            "A composição atual apresenta predominância de itens essenciais e minimamente processados; acompanhar o histórico ajudará a observar variações de preço."
        )

    return DiagnosticoCompra(
        resumo_geral=resumo,
        observacoes_financeiras=obs_fin,
        observacoes_nutricionais=obs_nutri,
        sugestoes_praticas=sugestoes,
        modo_analise="heuristico_fallback",
        modelo_utilizado="heuristico-local-v1",
        aviso_modo=aviso,
        itens_baixa_confianca=itens_baixa,
    )


def gerar_diagnostico(
    nota: NotaFiscalData,
    itens_analisados: list[ItemAnalisado],
    metricas: MetricasCompra | dict[str, Any],
    modo_categorizacao: Literal["llm", "heuristico_fallback"] = "heuristico_fallback",
    aviso_anterior: str = "",
    api_key: str | None = None,
    model: str | None = None,
) -> DiagnosticoCompra:
    """Redige diagnóstico financeiro e nutricional a partir das métricas calculadas em Python."""
    metricas_dict = metricas.model_dump() if isinstance(metricas, BaseModel) else dict(metricas)
    itens_baixa = [
        f"{item.descricao_original} (R$ {item.valor_total:.2f})"
        for item in itens_analisados
        if item.confianca == "baixa"
    ]

    chave, modelo = _resolver_config_llm(api_key, model)
    if not chave or modo_categorizacao == "heuristico_fallback":
        return _gerar_diagnostico_heuristico(nota, itens_analisados, metricas_dict, aviso_anterior)

    payload_diagnostico = {
        "estabelecimento": nota.estabelecimento,
        "data_emissao": nota.data_emissao,
        "metricas_consolidadas": metricas_dict,
        "itens_classificados": [
            {
                "nome": item.nome_normalizado,
                "categoria": item.categoria,
                "perfil_nutricional": item.perfil_nutricional,
                "classificacao_financeira": item.classificacao_financeira,
                "sinal_acucar_sodio": item.sinal_acucar_sodio,
                "valor_total": item.valor_total,
                "confianca": item.confianca,
            }
            for item in itens_analisados
        ],
    }

    user_prompt = (
        "Com base EXCLUSIVAMENTE nos números consolidados e itens abaixo (sem refazer contas), "
        "elabore um diagnóstico objetivo, neutro e prático.\n"
        f"{json.dumps(payload_diagnostico, ensure_ascii=False, indent=2)}"
    )

    try:
        client = _criar_cliente_openai(chave, modelo)
        try:
            completion = client.beta.chat.completions.parse(
                model=modelo,
                temperature=0.2,
                messages=[
                    {"role": "system", "content": _SYSTEM_PROMPT_DIAGNOSTICO},
                    {"role": "user", "content": user_prompt},
                ],
                response_format=DiagnosticoLLM,
            )
            parsed = completion.choices[0].message.parsed
            if parsed is None:
                raise ValueError("Diagnóstico estruturado vazio do provedor LLM.")
        except Exception:
            schema_json = json.dumps(DiagnosticoLLM.model_json_schema(), ensure_ascii=False)
            completion = client.chat.completions.create(
                model=modelo,
                temperature=0.2,
                response_format={"type": "json_object"},
                messages=[
                    {
                        "role": "system",
                        "content": (
                            f"{_SYSTEM_PROMPT_DIAGNOSTICO}\n\n"
                            f"Responda EXCLUSIVAMENTE um JSON válido aderente ao schema:\n{schema_json}"
                        ),
                    },
                    {"role": "user", "content": user_prompt},
                ],
            )
            raw_json = completion.choices[0].message.content or "{}"
            parsed = DiagnosticoLLM.model_validate_json(raw_json)

        return DiagnosticoCompra(
            resumo_geral=parsed.resumo_geral,
            observacoes_financeiras=parsed.observacoes_financeiras,
            observacoes_nutricionais=parsed.observacoes_nutricionais,
            sugestoes_praticas=parsed.sugestoes_praticas,
            modo_analise="llm",
            modelo_utilizado=modelo,
            aviso_modo=aviso_anterior,
            itens_baixa_confianca=itens_baixa,
        )
    except Exception as exc:
        aviso = (
            f"{aviso_anterior} | Falha na redação via LLM ({exc}); usado diagnóstico local."
        ).strip(" |")
        return _gerar_diagnostico_heuristico(nota, itens_analisados, metricas_dict, aviso)
