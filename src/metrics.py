"""Módulo de cálculos 100% determinísticos e persistência em SQLite.

Todos os totais, percentuais, índices financeiros, proporções nutricionais e
comparativos históricos são computados em Python puro neste módulo.
"""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
from pathlib import Path
import sqlite3
from typing import Any

from pydantic import BaseModel

from src.analyzer import DiagnosticoCompra, ItemAnalisado
from src.nfce_parser import NotaFiscalData


DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "compras.db"


class CategoriaMetrica(BaseModel):
    """Totais financeiros e participação percentual de uma categoria."""

    categoria: str
    valor_total: float
    percentual: float
    qtd_itens: int


class PerfilNutricionalMetrica(BaseModel):
    """Totais e participação percentual por perfil nutricional NOVA."""

    perfil: str
    valor_total: float
    percentual: float
    qtd_itens: int


class MetricasCompra(BaseModel):
    """Conjunto completo de métricas determinísticas de uma compra."""

    estabelecimento: str
    data_emissao: str
    qtd_itens: int
    valor_total_nota: float
    valor_total_itens: float
    diferenca_nota_itens: float
    gastos_por_categoria: list[CategoriaMetrica]
    valor_essencial: float
    valor_nao_essencial: float
    indice_essencialidade: float
    pct_nao_essencial: float
    distribuicao_nutricional_geral: list[PerfilNutricionalMetrica]
    distribuicao_nutricional_alimentos: list[PerfilNutricionalMetrica]
    valor_total_alimentos: float
    pct_in_natura_alimentos: float
    pct_processado_alimentos: float
    pct_ultraprocessado_alimentos: float
    pct_in_natura_geral: float
    pct_processado_geral: float
    pct_ultraprocessado_geral: float
    pct_nao_alimenticio_geral: float
    indice_saudabilidade_nutricional: float
    qtd_alerta_acucar: int
    qtd_alerta_sodio: int
    valor_alerta_acucar_sodio: float
    qtd_itens_baixa_confianca: int


class ComparativoHistorico(BaseModel):
    """Comparativo determinístico entre a compra atual e o histórico salvo."""

    total_compras: int
    gasto_total_acumulado: float
    ticket_medio: float
    essencialidade_media: float
    media_ultraprocessado_alimentos: float
    delta_valor_vs_media: float | None = None
    delta_essencialidade_vs_media: float | None = None
    serie_historica: list[dict[str, Any]]


def _percentual(parte: float, todo: float) -> float:
    """Calcula percentual seguro com duas casas decimais."""
    if todo <= 0:
        return 0.0
    return round((parte / todo) * 100.0, 2)


def calcular_metricas_compra(
    nota: NotaFiscalData,
    itens_analisados: list[ItemAnalisado],
) -> MetricasCompra:
    """Calcula de forma determinística todos os indicadores da compra atual."""
    valor_total_itens = round(sum(item.valor_total for item in itens_analisados), 2)
    valor_total_nota = round(nota.valor_total if nota.valor_total > 0 else valor_total_itens, 2)
    diferenca = round(valor_total_nota - valor_total_itens, 2)

    # 1. Distribuição por categoria
    mapa_cat: dict[str, dict[str, Any]] = {}
    for item in itens_analisados:
        bucket = mapa_cat.setdefault(item.categoria, {"valor": 0.0, "qtd": 0})
        bucket["valor"] += item.valor_total
        bucket["qtd"] += 1

    gastos_por_categoria = [
        CategoriaMetrica(
            categoria=cat,
            valor_total=round(dados["valor"], 2),
            percentual=_percentual(dados["valor"], valor_total_itens),
            qtd_itens=dados["qtd"],
        )
        for cat, dados in sorted(mapa_cat.items(), key=lambda par: par[1]["valor"], reverse=True)
    ]

    # 2. Essencialidade financeira
    valor_essencial = round(
        sum(i.valor_total for i in itens_analisados if i.classificacao_financeira == "Essencial"),
        2,
    )
    valor_nao_essencial = round(
        sum(
            i.valor_total
            for i in itens_analisados
            if i.classificacao_financeira == "Não essencial / Supérfluo"
        ),
        2,
    )
    indice_essencialidade = _percentual(valor_essencial, valor_total_itens)
    pct_nao_essencial = _percentual(valor_nao_essencial, valor_total_itens)

    # 3. Proporção nutricional (geral e apenas alimentos)
    perfis_ordem = [
        "In natura / Minimamente processado",
        "Processado",
        "Ultraprocessado",
        "Não alimentício",
    ]
    mapa_nutri: dict[str, dict[str, Any]] = {p: {"valor": 0.0, "qtd": 0} for p in perfis_ordem}
    for item in itens_analisados:
        bucket = mapa_nutri.setdefault(item.perfil_nutricional, {"valor": 0.0, "qtd": 0})
        bucket["valor"] += item.valor_total
        bucket["qtd"] += 1

    distribuicao_geral = [
        PerfilNutricionalMetrica(
            perfil=p,
            valor_total=round(mapa_nutri[p]["valor"], 2),
            percentual=_percentual(mapa_nutri[p]["valor"], valor_total_itens),
            qtd_itens=mapa_nutri[p]["qtd"],
        )
        for p in perfis_ordem
        if mapa_nutri[p]["qtd"] > 0
    ]

    perfis_alimentos = perfis_ordem[:3]
    valor_total_alimentos = round(
        sum(mapa_nutri[p]["valor"] for p in perfis_alimentos),
        2,
    )
    distribuicao_alimentos = [
        PerfilNutricionalMetrica(
            perfil=p,
            valor_total=round(mapa_nutri[p]["valor"], 2),
            percentual=_percentual(mapa_nutri[p]["valor"], valor_total_alimentos),
            qtd_itens=mapa_nutri[p]["qtd"],
        )
        for p in perfis_alimentos
        if mapa_nutri[p]["qtd"] > 0
    ]

    qtd_baixa = sum(1 for item in itens_analisados if item.confianca == "baixa")

    pct_in_natura_alimentos = _percentual(
        mapa_nutri["In natura / Minimamente processado"]["valor"], valor_total_alimentos
    )
    pct_processado_alimentos = _percentual(
        mapa_nutri["Processado"]["valor"], valor_total_alimentos
    )
    pct_ultraprocessado_alimentos = _percentual(
        mapa_nutri["Ultraprocessado"]["valor"], valor_total_alimentos
    )

    # Índice determinístico de saudabilidade nutricional (0-100) sobre o gasto alimentar:
    # 100% in natura = 100, processado = peso 0.5, ultraprocessado = peso 0.0
    indice_saudabilidade_nutricional = (
        round(min(100.0, pct_in_natura_alimentos + 0.5 * pct_processado_alimentos), 2)
        if valor_total_alimentos > 0
        else 0.0
    )

    qtd_alerta_acucar = sum(
        1
        for item in itens_analisados
        if item.sinal_acucar_sodio in ("Açúcar adicionado", "Açúcar e sódio elevados")
    )
    qtd_alerta_sodio = sum(
        1
        for item in itens_analisados
        if item.sinal_acucar_sodio in ("Sódio elevado", "Açúcar e sódio elevados")
    )
    valor_alerta_acucar_sodio = round(
        sum(
            item.valor_total
            for item in itens_analisados
            if item.sinal_acucar_sodio
            in ("Açúcar adicionado", "Sódio elevado", "Açúcar e sódio elevados")
        ),
        2,
    )

    return MetricasCompra(
        estabelecimento=nota.estabelecimento,
        data_emissao=nota.data_emissao,
        qtd_itens=len(itens_analisados),
        valor_total_nota=valor_total_nota,
        valor_total_itens=valor_total_itens,
        diferenca_nota_itens=diferenca,
        gastos_por_categoria=gastos_por_categoria,
        valor_essencial=valor_essencial,
        valor_nao_essencial=valor_nao_essencial,
        indice_essencialidade=indice_essencialidade,
        pct_nao_essencial=pct_nao_essencial,
        distribuicao_nutricional_geral=distribuicao_geral,
        distribuicao_nutricional_alimentos=distribuicao_alimentos,
        valor_total_alimentos=valor_total_alimentos,
        pct_in_natura_alimentos=pct_in_natura_alimentos,
        pct_processado_alimentos=pct_processado_alimentos,
        pct_ultraprocessado_alimentos=pct_ultraprocessado_alimentos,
        pct_in_natura_geral=_percentual(
            mapa_nutri["In natura / Minimamente processado"]["valor"], valor_total_itens
        ),
        pct_processado_geral=_percentual(mapa_nutri["Processado"]["valor"], valor_total_itens),
        pct_ultraprocessado_geral=_percentual(
            mapa_nutri["Ultraprocessado"]["valor"], valor_total_itens
        ),
        pct_nao_alimenticio_geral=_percentual(
            mapa_nutri["Não alimentício"]["valor"], valor_total_itens
        ),
        indice_saudabilidade_nutricional=indice_saudabilidade_nutricional,
        qtd_alerta_acucar=qtd_alerta_acucar,
        qtd_alerta_sodio=qtd_alerta_sodio,
        valor_alerta_acucar_sodio=valor_alerta_acucar_sodio,
        qtd_itens_baixa_confianca=qtd_baixa,
    )


def _conectar_sqlite(db_path: Path | None = None) -> sqlite3.Connection:
    """Abre conexão SQLite garantindo existência do diretório e foreign keys."""
    caminho = Path(db_path) if db_path else DEFAULT_DB_PATH
    caminho.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(caminho)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def inicializar_banco(db_path: Path | None = None) -> Path:
    """Cria as tabelas do banco SQLite caso ainda não existam."""
    caminho = Path(db_path) if db_path else DEFAULT_DB_PATH
    with _conectar_sqlite(caminho) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS compras (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chave_acesso TEXT,
                hash_assinatura TEXT NOT NULL UNIQUE,
                estabelecimento TEXT NOT NULL,
                cnpj TEXT,
                data_emissao TEXT NOT NULL,
                uf TEXT,
                fonte TEXT,
                valor_total REAL NOT NULL,
                qtd_itens INTEGER NOT NULL,
                indice_essencialidade REAL NOT NULL,
                pct_essencial REAL NOT NULL,
                pct_nao_essencial REAL NOT NULL,
                pct_in_natura REAL NOT NULL,
                pct_processado REAL NOT NULL,
                pct_ultraprocessado REAL NOT NULL,
                pct_nao_alimenticio REAL NOT NULL,
                indice_saudabilidade REAL NOT NULL DEFAULT 0.0,
                modo_analise TEXT NOT NULL,
                resumo_diagnostico TEXT,
                diagnostico_json TEXT,
                criado_em TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS itens_compra (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                compra_id INTEGER NOT NULL,
                descricao_original TEXT NOT NULL,
                nome_normalizado TEXT NOT NULL,
                quantidade REAL NOT NULL,
                unidade TEXT,
                valor_unitario REAL NOT NULL,
                valor_total REAL NOT NULL,
                categoria TEXT NOT NULL,
                perfil_nutricional TEXT NOT NULL,
                classificacao_financeira TEXT NOT NULL,
                sinal_acucar_sodio TEXT NOT NULL DEFAULT 'Não aplicável',
                confianca TEXT NOT NULL,
                evidencia TEXT NOT NULL,
                FOREIGN KEY (compra_id) REFERENCES compras(id) ON DELETE CASCADE
            );
            """
        )
        # Migração segura caso exista um banco compras.db criado antes destas colunas
        cols_compras = {r["name"] for r in conn.execute("PRAGMA table_info(compras)").fetchall()}
        if "indice_saudabilidade" not in cols_compras:
            conn.execute(
                "ALTER TABLE compras ADD COLUMN indice_saudabilidade REAL NOT NULL DEFAULT 0.0"
            )
        cols_itens = {r["name"] for r in conn.execute("PRAGMA table_info(itens_compra)").fetchall()}
        if "sinal_acucar_sodio" not in cols_itens:
            conn.execute(
                "ALTER TABLE itens_compra ADD COLUMN sinal_acucar_sodio TEXT NOT NULL DEFAULT 'Não aplicável'"
            )
    return caminho


def _gerar_hash_assinatura(nota: NotaFiscalData) -> str:
    """Gera identificador determinístico para evitar duplicação da mesma nota."""
    if nota.chave_acesso and len(nota.chave_acesso) == 44:
        base = f"chave:{nota.chave_acesso}"
    else:
        itens_assinatura = "|".join(
            f"{i.descricao}:{i.quantidade}:{i.valor_total}" for i in nota.itens
        )
        base = f"{nota.estabelecimento}|{nota.data_emissao}|{nota.valor_total}|{itens_assinatura}"
    return hashlib.sha256(base.encode("utf-8")).hexdigest()


def salvar_compra(
    nota: NotaFiscalData,
    itens_analisados: list[ItemAnalisado],
    metricas: MetricasCompra,
    diagnostico: DiagnosticoCompra | None = None,
    db_path: Path | None = None,
) -> tuple[int, bool]:
    """Persiste uma compra e seus itens no SQLite.

    Retorna `(compra_id, inserida_nova)`. Se a nota já existir (mesmo hash),
    atualiza a classificação e retorna `(compra_id, False)`.
    """
    caminho = inicializar_banco(db_path)
    assinatura = _gerar_hash_assinatura(nota)
    agora = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    modo = diagnostico.modo_analise if diagnostico else "heuristico_fallback"
    resumo = diagnostico.resumo_geral if diagnostico else ""
    diag_json = diagnostico.model_dump_json() if diagnostico else "{}"

    with _conectar_sqlite(caminho) as conn:
        existente = conn.execute(
            "SELECT id FROM compras WHERE hash_assinatura = ?",
            (assinatura,),
        ).fetchone()

        if existente:
            compra_id = int(existente["id"])
            conn.execute(
                """
                UPDATE compras SET
                    valor_total = ?,
                    qtd_itens = ?,
                    indice_essencialidade = ?,
                    pct_essencial = ?,
                    pct_nao_essencial = ?,
                    pct_in_natura = ?,
                    pct_processado = ?,
                    pct_ultraprocessado = ?,
                    pct_nao_alimenticio = ?,
                    indice_saudabilidade = ?,
                    modo_analise = ?,
                    resumo_diagnostico = ?,
                    diagnostico_json = ?
                WHERE id = ?
                """,
                (
                    metricas.valor_total_itens,
                    metricas.qtd_itens,
                    metricas.indice_essencialidade,
                    metricas.indice_essencialidade,
                    metricas.pct_nao_essencial,
                    metricas.pct_in_natura_alimentos,
                    metricas.pct_processado_alimentos,
                    metricas.pct_ultraprocessado_alimentos,
                    metricas.pct_nao_alimenticio_geral,
                    metricas.indice_saudabilidade_nutricional,
                    modo,
                    resumo,
                    diag_json,
                    compra_id,
                ),
            )
            conn.execute("DELETE FROM itens_compra WHERE compra_id = ?", (compra_id,))
            inserida_nova = False
        else:
            cursor = conn.execute(
                """
                INSERT INTO compras (
                    chave_acesso, hash_assinatura, estabelecimento, cnpj, data_emissao,
                    uf, fonte, valor_total, qtd_itens, indice_essencialidade,
                    pct_essencial, pct_nao_essencial, pct_in_natura, pct_processado,
                    pct_ultraprocessado, pct_nao_alimenticio, indice_saudabilidade, modo_analise,
                    resumo_diagnostico, diagnostico_json, criado_em
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    nota.chave_acesso,
                    assinatura,
                    nota.estabelecimento,
                    nota.cnpj,
                    nota.data_emissao,
                    nota.uf,
                    nota.fonte,
                    metricas.valor_total_itens,
                    metricas.qtd_itens,
                    metricas.indice_essencialidade,
                    metricas.indice_essencialidade,
                    metricas.pct_nao_essencial,
                    metricas.pct_in_natura_alimentos,
                    metricas.pct_processado_alimentos,
                    metricas.pct_ultraprocessado_alimentos,
                    metricas.pct_nao_alimenticio_geral,
                    metricas.indice_saudabilidade_nutricional,
                    modo,
                    resumo,
                    diag_json,
                    agora,
                ),
            )
            compra_id = int(cursor.lastrowid)
            inserida_nova = True

        conn.executemany(
            """
            INSERT INTO itens_compra (
                compra_id, descricao_original, nome_normalizado, quantidade,
                unidade, valor_unitario, valor_total, categoria,
                perfil_nutricional, classificacao_financeira, sinal_acucar_sodio,
                confianca, evidencia
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    compra_id,
                    item.descricao_original,
                    item.nome_normalizado,
                    item.quantidade,
                    item.unidade,
                    item.valor_unitario,
                    item.valor_total,
                    item.categoria,
                    item.perfil_nutricional,
                    item.classificacao_financeira,
                    item.sinal_acucar_sodio,
                    item.confianca,
                    item.evidencia,
                )
                for item in itens_analisados
            ],
        )

    return compra_id, inserida_nova


def listar_compras(db_path: Path | None = None) -> list[dict[str, Any]]:
    """Lista todas as compras persistidas ordenadas da mais recente para a mais antiga."""
    caminho = inicializar_banco(db_path)
    with _conectar_sqlite(caminho) as conn:
        rows = conn.execute(
            """
            SELECT id, chave_acesso, estabelecimento, cnpj, data_emissao, uf, fonte,
                   valor_total, qtd_itens, indice_essencialidade, pct_nao_essencial,
                   pct_in_natura, pct_processado, pct_ultraprocessado,
                   pct_nao_alimenticio, indice_saudabilidade, modo_analise, resumo_diagnostico, criado_em
            FROM compras
            ORDER BY data_emissao DESC, id DESC
            """
        ).fetchall()
    return [dict(r) for r in rows]


def obter_compra_detalhada(
    compra_id: int,
    db_path: Path | None = None,
) -> tuple[NotaFiscalData, list[ItemAnalisado], MetricasCompra, DiagnosticoCompra | None] | None:
    """Reconstrói nota, itens, métricas e diagnóstico a partir de um registro salvo."""
    caminho = inicializar_banco(db_path)
    with _conectar_sqlite(caminho) as conn:
        compra_row = conn.execute("SELECT * FROM compras WHERE id = ?", (compra_id,)).fetchone()
        if not compra_row:
            return None
        itens_rows = conn.execute(
            "SELECT * FROM itens_compra WHERE compra_id = ? ORDER BY id ASC",
            (compra_id,),
        ).fetchall()

    compra = dict(compra_row)
    itens_analisados = [
        ItemAnalisado(
            descricao_original=r["descricao_original"],
            nome_normalizado=r["nome_normalizado"],
            categoria=r["categoria"],
            perfil_nutricional=r["perfil_nutricional"],
            classificacao_financeira=r["classificacao_financeira"],
            sinal_acucar_sodio=r["sinal_acucar_sodio"] if "sinal_acucar_sodio" in r.keys() else "Não aplicável",
            confianca=r["confianca"],
            evidencia=r["evidencia"],
            quantidade=float(r["quantidade"]),
            unidade=r["unidade"] or "UN",
            valor_unitario=float(r["valor_unitario"]),
            valor_total=float(r["valor_total"]),
        )
        for r in itens_rows
    ]

    nota = NotaFiscalData(
        chave_acesso=compra["chave_acesso"] or "",
        estabelecimento=compra["estabelecimento"],
        cnpj=compra["cnpj"] or "",
        data_emissao=compra["data_emissao"],
        uf=compra["uf"] or "RS",
        valor_total=float(compra["valor_total"]),
        fonte=compra["fonte"] or "historico",
        itens=[],
    )
    metricas = calcular_metricas_compra(nota, itens_analisados)

    diagnostico: DiagnosticoCompra | None = None
    if compra.get("diagnostico_json"):
        try:
            diag_data = json.loads(compra["diagnostico_json"])
            if diag_data:
                diagnostico = DiagnosticoCompra.model_validate(diag_data)
        except Exception:
            diagnostico = None

    return nota, itens_analisados, metricas, diagnostico


def excluir_compra(compra_id: int, db_path: Path | None = None) -> bool:
    """Remove uma compra do banco de dados local."""
    caminho = inicializar_banco(db_path)
    with _conectar_sqlite(caminho) as conn:
        cur = conn.execute("DELETE FROM compras WHERE id = ?", (compra_id,))
        return cur.rowcount > 0


def calcular_comparativo_historico(
    metricas_atuais: MetricasCompra | None = None,
    db_path: Path | None = None,
) -> ComparativoHistorico:
    """Calcula estatísticas agregadas e série temporal cronológica das compras."""
    compras = listar_compras(db_path)
    if not compras:
        return ComparativoHistorico(
            total_compras=0,
            gasto_total_acumulado=0.0,
            ticket_medio=0.0,
            essencialidade_media=0.0,
            media_ultraprocessado_alimentos=0.0,
            serie_historica=[],
        )

    total_compras = len(compras)
    gasto_acumulado = round(sum(float(c["valor_total"]) for c in compras), 2)
    ticket_medio = round(gasto_acumulado / total_compras, 2)
    essencialidade_media = round(
        sum(float(c["indice_essencialidade"]) for c in compras) / total_compras, 2
    )
    media_ultra = round(
        sum(float(c["pct_ultraprocessado"]) for c in compras) / total_compras, 2
    )

    delta_valor = None
    delta_essencialidade = None
    if metricas_atuais is not None:
        delta_valor = round(metricas_atuais.valor_total_itens - ticket_medio, 2)
        delta_essencialidade = round(
            metricas_atuais.indice_essencialidade - essencialidade_media, 2
        )

    # Ordena cronologicamente (mais antiga -> mais recente) para gráficos temporais
    serie_cronologica = sorted(compras, key=lambda c: (c["data_emissao"], c["id"]))

    return ComparativoHistorico(
        total_compras=total_compras,
        gasto_total_acumulado=gasto_acumulado,
        ticket_medio=ticket_medio,
        essencialidade_media=essencialidade_media,
        media_ultraprocessado_alimentos=media_ultra,
        delta_valor_vs_media=delta_valor,
        delta_essencialidade_vs_media=delta_essencialidade,
        serie_historica=serie_cronologica,
    )
