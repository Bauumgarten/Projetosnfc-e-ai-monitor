"""Módulo de visualizações interativas com Plotly.

Gera gráficos responsivos para distribuição de gastos por categoria,
equilíbrio nutricional da compra e evolução histórica ao longo do tempo.
"""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go

from src.metrics import MetricasCompra


_CORES_CATEGORIAS: dict[str, str] = {
    "Hortifrúti": "#2A9D8F",
    "Proteínas": "#457B9D",
    "Mercearia Básica": "#52796F",
    "Laticínios": "#84A98C",
    "Bebidas": "#E9C46A",
    "Ultraprocessados/Snacks": "#E76F51",
    "Limpeza/Higiene": "#6D597A",
    "Outros": "#8D99AE",
}

_CORES_NUTRICIONAIS: dict[str, str] = {
    "In natura / Minimamente processado": "#2A9D8F",
    "Processado": "#E9C46A",
    "Ultraprocessado": "#E76F51",
    "Não alimentício": "#8D99AE",
}


def _aplicar_layout_base(fig: go.Figure, titulo: str, altura: int = 380) -> go.Figure:
    """Aplica estilo limpo, legível e responsivo aos gráficos Plotly."""
    fig.update_layout(
        title={"text": titulo, "x": 0.02, "font": {"size": 16}},
        height=altura,
        margin={"l": 16, "r": 24, "t": 52, "b": 24},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": -0.22,
            "xanchor": "center",
            "x": 0.5,
        },
        font={"size": 12},
    )
    return fig


def grafico_gastos_categoria(metricas: MetricasCompra) -> go.Figure:
    """Gráfico de barras horizontais com gastos (R$) e percentual por categoria."""
    if not metricas.gastos_por_categoria:
        fig = go.Figure()
        fig.add_annotation(
            text="Sem itens categorizados para exibir.",
            showarrow=False,
            font={"size": 14},
        )
        return _aplicar_layout_base(fig, "Distribuição de Gastos por Categoria")

    # Ordena do menor para o maior no eixo Y para o maior aparecer no topo
    dados = list(reversed(metricas.gastos_por_categoria))
    categorias = [d.categoria for d in dados]
    valores = [d.valor_total for d in dados]
    percentuais = [d.percentual for d in dados]
    cores = [_CORES_CATEGORIAS.get(cat, "#8D99AE") for cat in categorias]
    textos = [f"R$ {v:.2f} ({p:.1f}%)" for v, p in zip(valores, percentuais)]

    fig = go.Figure(
        data=[
            go.Bar(
                x=valores,
                y=categorias,
                orientation="h",
                marker={"color": cores, "cornerradius": 6},
                text=textos,
                textposition="auto",
                customdata=percentuais,
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    "Valor: R$ %{x:.2f}<br>"
                    "Participação: %{customdata:.1f}%<extra></extra>"
                ),
            )
        ]
    )
    fig.update_xaxes(title_text="Valor gasto (R$)", gridcolor="rgba(128,128,128,0.18)")
    fig.update_yaxes(title_text="")
    return _aplicar_layout_base(fig, "Distribuição de Gastos por Categoria")


def grafico_equilibrio_nutricional(metricas: MetricasCompra) -> go.Figure:
    """Gráfico de rosca (donut) com equilíbrio nutricional NOVA dos alimentos."""
    dados = metricas.distribuicao_nutricional_alimentos
    if not dados:
        fig = go.Figure()
        fig.add_annotation(
            text="Nenhum item alimentício identificado nesta nota.",
            showarrow=False,
            font={"size": 14},
        )
        return _aplicar_layout_base(fig, "Equilíbrio Nutricional (Alimentos)")

    labels = [d.perfil for d in dados]
    valores = [d.valor_total for d in dados]
    cores = [_CORES_NUTRICIONAIS.get(lbl, "#8D99AE") for lbl in labels]

    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=valores,
                hole=0.52,
                marker={"colors": cores, "line": {"color": "#FFFFFF", "width": 2}},
                textinfo="percent",
                hovertemplate=(
                    "<b>%{label}</b><br>"
                    "Valor: R$ %{value:.2f}<br>"
                    "Participação: %{percent}<extra></extra>"
                ),
            )
        ]
    )
    fig.add_annotation(
        text=f"Alimentos<br><b>R$ {metricas.valor_total_alimentos:.2f}</b>",
        showarrow=False,
        font={"size": 13},
    )
    return _aplicar_layout_base(fig, "Equilíbrio Nutricional dos Alimentos (NOVA)")


def grafico_evolucao_gastos(serie_historica: list[dict[str, Any]]) -> go.Figure:
    """Gráfico temporal de valor total gasto por compra ao longo do tempo."""
    if not serie_historica:
        fig = go.Figure()
        fig.add_annotation(
            text="Nenhuma compra salva no histórico ainda.",
            showarrow=False,
            font={"size": 14},
        )
        return _aplicar_layout_base(fig, "Evolução dos Gastos ao Longo do Tempo")

    datas = [f"{item['data_emissao'][:10]} (#{item['id']})" for item in serie_historica]
    valores = [float(item["valor_total"]) for item in serie_historica]
    locais = [item["estabelecimento"] for item in serie_historica]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=datas,
            y=valores,
            name="Valor da compra (R$)",
            marker={"color": "#457B9D", "cornerradius": 6},
            customdata=locais,
            hovertemplate=(
                "<b>%{customdata}</b><br>"
                "Data: %{x}<br>"
                "Total: R$ %{y:.2f}<extra></extra>"
            ),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=datas,
            y=valores,
            name="Tendência",
            mode="lines+markers",
            line={"color": "#1D3557", "width": 2},
            marker={"size": 7},
            hoverinfo="skip",
        )
    )
    fig.update_xaxes(title_text="Data da compra")
    fig.update_yaxes(title_text="Valor total (R$)", gridcolor="rgba(128,128,128,0.18)")
    return _aplicar_layout_base(fig, "Evolução dos Gastos ao Longo do Tempo")


def grafico_evolucao_indicadores(serie_historica: list[dict[str, Any]]) -> go.Figure:
    """Gráfico temporal comparando Essencialidade Financeira (%) e Ultraprocessados (%)."""
    if not serie_historica:
        fig = go.Figure()
        fig.add_annotation(
            text="Sem dados históricos para comparar indicadores.",
            showarrow=False,
            font={"size": 14},
        )
        return _aplicar_layout_base(fig, "Evolução: Essencialidade vs. Ultraprocessados")

    datas = [f"{item['data_emissao'][:10]} (#{item['id']})" for item in serie_historica]
    essencial = [float(item["indice_essencialidade"]) for item in serie_historica]
    in_natura = [float(item["pct_in_natura"]) for item in serie_historica]
    ultra = [float(item["pct_ultraprocessado"]) for item in serie_historica]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=datas,
            y=essencial,
            name="% Essencialidade Financeira",
            mode="lines+markers",
            line={"color": "#457B9D", "width": 3},
            hovertemplate="Data: %{x}<br>Essencialidade: %{y:.1f}%<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=datas,
            y=in_natura,
            name="% In Natura (Alimentos)",
            mode="lines+markers",
            line={"color": "#2A9D8F", "width": 3},
            hovertemplate="Data: %{x}<br>In Natura: %{y:.1f}%<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=datas,
            y=ultra,
            name="% Ultraprocessados (Alimentos)",
            mode="lines+markers",
            line={"color": "#E76F51", "width": 3, "dash": "dot"},
            hovertemplate="Data: %{x}<br>Ultraprocessados: %{y:.1f}%<extra></extra>",
        )
    )
    fig.update_xaxes(title_text="Data da compra")
    fig.update_yaxes(
        title_text="Participação (%)",
        range=[0, 105],
        gridcolor="rgba(128,128,128,0.18)",
    )
    return _aplicar_layout_base(fig, "Evolução dos Indicadores Financeiros e Nutricionais")
