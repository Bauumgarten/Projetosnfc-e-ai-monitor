"""Interface web interativa em Streamlit para monitoramento de compras via NFC-e."""

from __future__ import annotations

import os
from typing import Any

from dotenv import load_dotenv
import pandas as pd
import streamlit as st

from src.analyzer import DiagnosticoCompra, ItemAnalisado, categorizar_itens, gerar_diagnostico
from src.charts import (
    grafico_equilibrio_nutricional,
    grafico_evolucao_gastos,
    grafico_evolucao_indicadores,
    grafico_gastos_categoria,
)
from src.metrics import (
    MetricasCompra,
    calcular_comparativo_historico,
    calcular_metricas_compra,
    excluir_compra,
    inicializar_banco,
    listar_compras,
    obter_compra_detalhada,
    salvar_compra,
)
from src.nfce_parser import (
    NFCeFetchError,
    NotaFiscalData,
    buscar_e_parsear_nfce,
    carregar_notas_exemplo,
    parsear_html_nfce,
    parsear_xml_nfce,
)
from src.qr_reader import decodificar_qr_imagem, processar_entrada_texto


# Carrega variáveis de ambiente do arquivo .env (se existir)
load_dotenv()

st.set_page_config(
    page_title="Monitor NFC-e • Compras & Nutrição",
    page_icon="🛒",
    layout="wide",
)


def _obter_credenciais_sessao() -> tuple[str, str]:
    """Obtém LLM_API_KEY e LLM_MODEL priorizando override da barra lateral."""
    api_key = st.session_state.get("sidebar_api_key", "").strip() or os.getenv("LLM_API_KEY", "").strip()
    model = st.session_state.get("sidebar_model", "").strip() or os.getenv("LLM_MODEL", "").strip() or "gpt-4o-mini"
    return api_key, model


def _processar_e_salvar_nota(nota: NotaFiscalData) -> None:
    """Executa o pipeline completo: categorização -> métricas determinísticas -> diagnóstico -> SQLite."""
    api_key, model = _obter_credenciais_sessao()
    itens_analisados, modo_cat, modelo_usado, aviso_cat = categorizar_itens(
        nota.itens,
        api_key=api_key,
        model=model,
    )
    metricas = calcular_metricas_compra(nota, itens_analisados)
    diagnostico = gerar_diagnostico(
        nota=nota,
        itens_analisados=itens_analisados,
        metricas=metricas,
        modo_categorizacao=modo_cat,
        aviso_anterior=aviso_cat,
        api_key=api_key,
        model=model,
    )
    compra_id, inserida_nova = salvar_compra(
        nota=nota,
        itens_analisados=itens_analisados,
        metricas=metricas,
        diagnostico=diagnostico,
    )

    st.session_state["compra_atual"] = {
        "compra_id": compra_id,
        "inserida_nova": inserida_nova,
        "nota": nota,
        "itens": itens_analisados,
        "metricas": metricas,
        "diagnostico": diagnostico,
        "modelo_usado": modelo_usado,
    }
    st.session_state["erro_sefaz"] = None
    st.session_state["flash_sucesso"] = (
        f"Nota de {nota.estabelecimento} ({len(nota.itens)} itens, R$ {metricas.valor_total_itens:.2f}) "
        "analisada e salva! Acesse a aba 'Análise da Compra Atual'."
    )


def _carregar_exemplos_no_sistema(indice: int | None = None) -> None:
    """Carrega uma nota de exemplo específica ou todas as notas disponíveis."""
    notas = carregar_notas_exemplo()
    if indice is not None:
        _processar_e_salvar_nota(notas[indice])
    else:
        for nota in notas:
            _processar_e_salvar_nota(nota)


def _decodificar_bytes_texto(conteudo: bytes) -> str:
    """Decodifica arquivos HTML/XML tentando UTF-8 e fallback para Latin-1."""
    try:
        return conteudo.decode("utf-8")
    except UnicodeDecodeError:
        return conteudo.decode("latin-1", errors="replace")


def _render_sidebar() -> None:
    """Renderiza configurações de IA e resumo do banco na barra lateral."""
    with st.sidebar:
        st.header("Configuração & Status")

        env_key = os.getenv("LLM_API_KEY", "").strip()
        env_model = os.getenv("LLM_MODEL", "").strip() or "gpt-4o-mini"
        if "sidebar_model" not in st.session_state:
            st.session_state["sidebar_model"] = env_model

        st.text_input(
            "LLM_API_KEY (opcional na sessão)",
            type="password",
            key="sidebar_api_key",
            placeholder="Usa .env por padrão" if env_key else "Vazio = modo heurístico offline",
            help="Se não informada aqui ou no .env, o sistema usa o analisador heurístico local.",
        )
        st.text_input(
            "LLM_MODEL",
            key="sidebar_model",
            help="Ex.: gpt-4o-mini ou gemini-2.5-flash",
        )

        api_key, model = _obter_credenciais_sessao()
        if api_key:
            st.success(f"Modo IA ativo (`{model}`)")
        else:
            st.info("Modo Heurístico Local ativo (sem `LLM_API_KEY`)")

        st.divider()
        compras_salvas = listar_compras()
        st.metric("Notas salvas no histórico", len(compras_salvas))

        if st.button("Importar 2 notas de exemplo", use_container_width=True):
            with st.spinner("Processando notas de exemplo..."):
                _carregar_exemplos_no_sistema(indice=None)
            st.success("Notas de exemplo processadas e salvas! Veja as abas de Análise e Histórico.")
            st.rerun()


def _render_aba_nova_nota() -> None:
    """Renderiza a aba de captura e importação de NFC-e."""
    st.subheader("Importar ou Consultar NFC-e")
    st.caption(
        "Leia o QR Code do cupom fiscal, informe a URL/chave de 44 dígitos, "
        "envie o HTML/XML salvo ou teste com as notas de exemplo offline."
    )

    col_esq, col_dir = st.columns([3, 2], gap="large")

    with col_esq:
        metodo = st.radio(
            "Escolha o método de entrada:",
            options=[
                "1. Imagem com QR Code",
                "2. Colar URL ou Chave de Acesso (44 dígitos)",
                "3. Upload de arquivo HTML ou XML da NFC-e",
            ],
            horizontal=False,
        )

        if metodo.startswith("1."):
            img_file = st.file_uploader(
                "Envie a foto ou captura de tela do QR Code",
                type=["png", "jpg", "jpeg", "webp"],
            )
            if img_file is not None:
                qr_res = decodificar_qr_imagem(img_file.getvalue())
                if qr_res.sucesso:
                    st.success(qr_res.mensagem)
                    st.code(qr_res.conteudo, language=None)
                    if st.button("Consultar SEFAZ e Analisar Nota", type="primary"):
                        try:
                            with st.spinner("Consultando portal da SEFAZ e analisando itens..."):
                                nota = buscar_e_parsear_nfce(qr_res.conteudo)
                                _processar_e_salvar_nota(nota)
                            st.rerun()
                        except NFCeFetchError as exc:
                            st.session_state["erro_sefaz"] = (exc.motivo, exc.mensagem)
                else:
                    st.warning(qr_res.mensagem)

        elif metodo.startswith("2."):
            entrada_txt = st.text_input(
                "Cole a URL do QR Code ou a Chave de Acesso (44 dígitos)",
                placeholder="https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx?p=... ou 4326...",
            )
            uf_padrao = st.selectbox("UF padrão (quando informar apenas a chave)", ["RS", "SP", "PR", "SC", "MG", "RJ", "DF"], index=0)
            if st.button("Consultar e Analisar Nota", type="primary"):
                qr_res = processar_entrada_texto(entrada_txt)
                if not qr_res.sucesso:
                    st.warning(qr_res.mensagem)
                else:
                    try:
                        with st.spinner("Consultando portal da SEFAZ e analisando itens..."):
                            nota = buscar_e_parsear_nfce(qr_res.conteudo, uf_padrao=uf_padrao)
                            _processar_e_salvar_nota(nota)
                        st.rerun()
                    except NFCeFetchError as exc:
                        st.session_state["erro_sefaz"] = (exc.motivo, exc.mensagem)

        else:
            doc_file = st.file_uploader(
                "Envie o arquivo HTML (página salva da SEFAZ) ou XML da NFC-e",
                type=["html", "htm", "xml"],
            )
            if doc_file is not None and st.button("Processar Arquivo e Analisar", type="primary"):
                try:
                    texto = _decodificar_bytes_texto(doc_file.getvalue())
                    with st.spinner("Extraindo itens e gerando diagnóstico..."):
                        if doc_file.name.lower().endswith(".xml"):
                            nota = parsear_xml_nfce(texto)
                        else:
                            nota = parsear_html_nfce(texto, fonte="html")
                        _processar_e_salvar_nota(nota)
                    st.rerun()
                except NFCeFetchError as exc:
                    st.error(exc.mensagem)

        # Exibição amigável de erro/bloqueio da SEFAZ com botão de fallback de 1 clique
        erro_sefaz = st.session_state.get("erro_sefaz")
        if erro_sefaz:
            motivo, msg = erro_sefaz
            st.warning(
                f"**Não foi possível obter a nota diretamente da SEFAZ ({motivo}):** {msg}\n\n"
                "Portais estaduais frequentemente exigem CAPTCHA ou sessão de navegador. "
                "Você pode salvar a página da nota em HTML pelo navegador e enviá-la na opção 3, "
                "ou carregar uma nota de exemplo abaixo com 1 clique."
            )
            if st.button("Carregar Nota de Exemplo #1 agora (1 clique)", key="btn_fallback_erro"):
                with st.spinner("Carregando nota de exemplo..."):
                    _carregar_exemplos_no_sistema(indice=0)
                st.rerun()

    with col_dir:
        st.markdown("#### Modo Demonstração / Fallback Offline")
        st.write(
            "Teste todo o fluxo imediatamente sem depender de internet ou da disponibilidade da SEFAZ "
            "usando as notas fiscais realistas de `data/sample_nfce/exemplo_nota_rs.json`."
        )
        try:
            exemplos = carregar_notas_exemplo()
            for idx, ex in enumerate(exemplos):
                with st.container(border=True):
                    st.markdown(f"**Nota Exemplo #{idx + 1}: {ex.estabelecimento}**")
                    st.caption(
                        f"Data: {ex.data_emissao} • {len(ex.itens)} itens • Total: R$ {ex.valor_total:.2f}"
                    )
                    if st.button(f"Analisar Exemplo #{idx + 1}", key=f"btn_ex_{idx}", use_container_width=True):
                        with st.spinner("Analisando nota de exemplo..."):
                            _carregar_exemplos_no_sistema(indice=idx)
                        st.rerun()
        except FileNotFoundError as exc:
            st.error(str(exc))


def _render_aba_analise_atual() -> None:
    """Renderiza a aba com KPIs, gráficos Plotly, diagnóstico e tabela de itens."""
    dados: dict[str, Any] | None = st.session_state.get("compra_atual")
    if not dados:
        st.info("Nenhuma compra selecionada no momento.")
        if st.button("Carregar Nota Exemplo #1 para visualizar", type="primary"):
            _carregar_exemplos_no_sistema(indice=0)
            st.rerun()
        return

    nota: NotaFiscalData = dados["nota"]
    itens: list[ItemAnalisado] = dados["itens"]
    metricas: MetricasCompra = dados["metricas"]
    diag: DiagnosticoCompra = dados["diagnostico"]

    comparativo = calcular_comparativo_historico(metricas_atuais=metricas)

    st.subheader(nota.estabelecimento)
    badge_modo = "IA Estruturada (LLM)" if diag.modo_analise == "llm" else "Heurística Offline (Fallback)"
    st.caption(
        f"Data: {nota.data_emissao} • UF: {nota.uf} • CNPJ: {nota.cnpj or 'N/D'} • "
        f"Fonte: `{nota.fonte}` • Motor: **{badge_modo}** (`{diag.modelo_utilizado}`)"
    )

    if diag.aviso_modo:
        st.info(diag.aviso_modo)

    # Indicadores-chave calculados deterministicamente em src/metrics.py
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    delta_val = (
        f"R$ {comparativo.delta_valor_vs_media:+.2f} vs média"
        if comparativo.total_compras >= 2 and comparativo.delta_valor_vs_media is not None
        else None
    )
    delta_ess = (
        f"{comparativo.delta_essencialidade_vs_media:+.1f}% vs média"
        if comparativo.total_compras >= 2 and comparativo.delta_essencialidade_vs_media is not None
        else None
    )

    c1.metric("Total da Compra", f"R$ {metricas.valor_total_itens:.2f}", delta=delta_val)
    c2.metric("Itens na Nota", f"{metricas.qtd_itens}")
    c3.metric("Essencialidade Financeira", f"{metricas.indice_essencialidade:.1f}%", delta=delta_ess)
    c4.metric("Saudabilidade (NOVA)", f"{metricas.indice_saudabilidade_nutricional:.1f}%")
    c5.metric("In Natura (Alimentos)", f"{metricas.pct_in_natura_alimentos:.1f}%")
    c6.metric("Ultraprocessados", f"{metricas.pct_ultraprocessado_alimentos:.1f}%")

    # Gráficos Plotly
    g1, g2 = st.columns(2)
    with g1:
        st.plotly_chart(grafico_gastos_categoria(metricas), use_container_width=True)
    with g2:
        st.plotly_chart(grafico_equilibrio_nutricional(metricas), use_container_width=True)

    # Diagnóstico Neutro e Sem Viés
    st.markdown("### Diagnóstico Financeiro e Nutricional")
    st.write(diag.resumo_geral)

    d1, d2 = st.columns(2)
    with d1:
        with st.container(border=True):
            st.markdown("**Indicadores Financeiros**")
            for obs in diag.observacoes_financeiras:
                st.markdown(f"- {obs}")
    with d2:
        with st.container(border=True):
            st.markdown("**Perfil Nutricional (Classificação NOVA & Sinais)**")
            for obs in diag.observacoes_nutricionais:
                st.markdown(f"- {obs}")
            if metricas.qtd_alerta_acucar > 0 or metricas.qtd_alerta_sodio > 0:
                st.caption(
                    f"Sinais evidentes: {metricas.qtd_alerta_acucar} item(ns) com açúcar adicionado "
                    f"e {metricas.qtd_alerta_sodio} com sódio elevado "
                    f"(R$ {metricas.valor_alerta_acucar_sodio:.2f})."
                )

    with st.container(border=True):
        st.markdown("**Sugestões Práticas e Opcionais**")
        for sug in diag.sugestoes_praticas:
            st.markdown(f"- {sug}")

    if diag.itens_baixa_confianca:
        st.warning(
            "**Itens com descrição ambígua (confiança baixa):** "
            + ", ".join(diag.itens_baixa_confianca)
        )

    # Tabela detalhada com filtros
    st.markdown("### Itens Categorizados")
    f1, f2, f3 = st.columns(3)
    cats_disp = sorted({i.categoria for i in itens})
    perfis_disp = sorted({i.perfil_nutricional for i in itens})
    confs_disp = ["alta", "media", "baixa"]

    sel_cats = f1.multiselect("Filtrar por categoria", cats_disp, default=cats_disp)
    sel_perfis = f2.multiselect("Filtrar por perfil nutricional", perfis_disp, default=perfis_disp)
    sel_confs = f3.multiselect("Filtrar por confiança", confs_disp, default=confs_disp)

    itens_filtrados = [
        {
            "Descrição Original": i.descricao_original,
            "Nome Normalizado": i.nome_normalizado,
            "Qtd": i.quantidade,
            "Un": i.unidade,
            "Total (R$)": i.valor_total,
            "Categoria": i.categoria,
            "Perfil Nutricional": i.perfil_nutricional,
            "Açúcar / Sódio": i.sinal_acucar_sodio,
            "Financeiro": i.classificacao_financeira,
            "Confiança": i.confianca,
            "Evidência": i.evidencia,
        }
        for i in itens
        if i.categoria in sel_cats
        and i.perfil_nutricional in sel_perfis
        and i.confianca in sel_confs
    ]
    df_itens = pd.DataFrame(itens_filtrados)
    st.dataframe(
        df_itens,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Total (R$)": st.column_config.NumberColumn(format="R$ %.2f"),
            "Qtd": st.column_config.NumberColumn(format="%.3f"),
        },
    )


def _render_aba_historico() -> None:
    """Renderiza a aba de histórico persistido em SQLite e evolução temporal."""
    st.subheader("Histórico & Evolução de Gastos")
    comparativo = calcular_comparativo_historico()

    if comparativo.total_compras == 0:
        st.info("Nenhuma compra foi registrada no banco SQLite ainda.")
        if st.button("Popular histórico com as 2 notas de exemplo", type="primary"):
            with st.spinner("Importando notas de exemplo..."):
                _carregar_exemplos_no_sistema(indice=None)
            st.rerun()
        return

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Compras Registradas", comparativo.total_compras)
    k2.metric("Gasto Acumulado", f"R$ {comparativo.gasto_total_acumulado:.2f}")
    k3.metric("Ticket Médio", f"R$ {comparativo.ticket_medio:.2f}")
    k4.metric("Essencialidade Média", f"{comparativo.essencialidade_media:.1f}%")
    k5.metric("Média Ultraprocessados", f"{comparativo.media_ultraprocessado_alimentos:.1f}%")

    g1, g2 = st.columns(2)
    with g1:
        st.plotly_chart(
            grafico_evolucao_gastos(comparativo.serie_historica),
            use_container_width=True,
        )
    with g2:
        st.plotly_chart(
            grafico_evolucao_indicadores(comparativo.serie_historica),
            use_container_width=True,
        )

    st.markdown("### Compras Salvas")
    compras = listar_compras()
    df_hist = pd.DataFrame(
        [
            {
                "ID": c["id"],
                "Data": c["data_emissao"],
                "Estabelecimento": c["estabelecimento"],
                "Itens": c["qtd_itens"],
                "Total (R$)": c["valor_total"],
                "Essencial (%)": c["indice_essencialidade"],
                "In Natura (%)": c["pct_in_natura"],
                "Ultraprocessado (%)": c["pct_ultraprocessado"],
                "Modo": c["modo_analise"],
            }
            for c in compras
        ]
    )
    st.dataframe(
        df_hist,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Total (R$)": st.column_config.NumberColumn(format="R$ %.2f"),
            "Essencial (%)": st.column_config.NumberColumn(format="%.1f%%"),
            "In Natura (%)": st.column_config.NumberColumn(format="%.1f%%"),
            "Ultraprocessado (%)": st.column_config.NumberColumn(format="%.1f%%"),
        },
    )

    opcoes_id = {
        c["id"]: f"#{c['id']} • {c['data_emissao'][:10]} • {c['estabelecimento']} (R$ {c['valor_total']:.2f})"
        for c in compras
    }
    id_sel = st.selectbox(
        "Selecione uma compra para inspecionar ou remover:",
        options=list(opcoes_id.keys()),
        format_func=lambda cid: opcoes_id[cid],
    )

    b1, b2, _ = st.columns([1, 1, 3])
    if b1.button("Visualizar na Análise Atual", type="primary", use_container_width=True):
        detalhe = obter_compra_detalhada(id_sel)
        if detalhe:
            nota, itens, metricas, diag = detalhe
            if diag is None:
                diag = gerar_diagnostico(nota, itens, metricas)
            st.session_state["compra_atual"] = {
                "compra_id": id_sel,
                "inserida_nova": False,
                "nota": nota,
                "itens": itens,
                "metricas": metricas,
                "diagnostico": diag,
                "modelo_usado": diag.modelo_utilizado,
            }
            st.success("Compra carregada! Abra a aba 'Análise da Compra Atual'.")
    if b2.button("Excluir do Histórico", use_container_width=True):
        if excluir_compra(id_sel):
            st.success(f"Compra #{id_sel} removida do histórico.")
            st.rerun()


def main() -> None:
    """Ponto de entrada da aplicação Streamlit."""
    inicializar_banco()
    st.title("Monitor de Compras NFC-e • Finanças & Nutrição")

    _render_sidebar()

    flash = st.session_state.pop("flash_sucesso", None)
    if flash:
        st.success(flash)

    tab_nova, tab_atual, tab_hist = st.tabs(
        [
            "Nova Nota Fiscal",
            "Análise da Compra Atual",
            "Histórico & Evolução de Gastos",
        ]
    )

    with tab_nova:
        _render_aba_nova_nota()
    with tab_atual:
        _render_aba_analise_atual()
    with tab_hist:
        _render_aba_historico()


if __name__ == "__main__":
    main()
