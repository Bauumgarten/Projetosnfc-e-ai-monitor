# Monitor de Compras NFC-e (SEFAZ) — Diagnóstico Financeiro e Nutricional

Aplicação modular em Python + Streamlit para ler cupons fiscais eletrônicos (NFC-e) a partir de QR Code, URL, chave de acesso ou arquivos HTML/XML, categorizar os itens adquiridos e gerar diagnósticos financeiros e nutricionais baseados na classificação NOVA, com controle estrito contra alucinações e viés.

---

## Visão Geral e Arquitetura

O projeto separa claramente **ingestão/parsing**, **classificação semântica (IA)**, **cálculo matemático determinístico** e **visualização**:

```text
nfce-monitor/
├── app.py                              # Interface web interativa em Streamlit (3 abas)
├── requirements.txt                    # Dependências Python
├── .env.example                        # Modelo de configuração (LLM_API_KEY e LLM_MODEL)
├── .gitignore                          # Exclusões de ambiente, cache e bancos locais
├── README.md                           # Documentação do projeto
├── data/
│   ├── compras.db                      # Criado automaticamente em tempo de execução (SQLite)
│   └── sample_nfce/
│       └── exemplo_nota_rs.json        # 2 notas realistas com datas distintas (fallback offline)
└── src/
    ├── __init__.py
    ├── qr_reader.py                    # Leitura de QR Code via OpenCV (sem DLLs externas como zbar)
    ├── nfce_parser.py                  # Consulta SEFAZ (com tratamento de CAPTCHA/timeout), HTML/XML e JSON exemplo
    ├── analyzer.py                     # Categorização Pydantic estrita + fallback heurístico local
    ├── metrics.py                      # Cálculos 100% determinísticos e persistência SQLite
    └── charts.py                       # Gráficos responsivos com Plotly
```

---

## Como o Feedback Financeiro e Nutricional Funciona

O aplicativo avalia cada compra sob **duas dimensões complementares**, exibidas em formato **gráfico (Plotly)** e **textual (diagnóstico objetivo e sem viés)**:

### 1. Dimensão Financeira
- **Distribuição por Categoria:** total gasto (`R$`) e participação percentual em 8 categorias (`Hortifrúti`, `Proteínas`, `Mercearia Básica`, `Laticínios`, `Bebidas`, `Ultraprocessados/Snacks`, `Limpeza/Higiene` e `Outros`), exibidos em gráfico de barras horizontais.
- **Índice de Essencialidade Financeira (%):** percentual do gasto destinado a itens essenciais versus itens não essenciais/supérfluos.
- **Monitoramento Histórico:** persistência em SQLite local (`data/compras.db`, criado automaticamente vazio na inicialização) com ticket médio, gasto acumulado e variação da compra atual em relação ao histórico.

### 2. Dimensão Nutricional (Classificação NOVA)
- **Perfil Nutricional dos Alimentos:** classifica cada alimento segundo a classificação NOVA do Guia Alimentar para a População Brasileira em *In natura / Minimamente processado*, *Processado* e *Ultraprocessado* (isolando itens *Não alimentícios* como limpeza/higiene para não distorcer a proporção alimentar).
- **Índice de Saudabilidade Nutricional (0–100%):** indicador determinístico calculado em `src/metrics.py` sobre o total de alimentos (`100%` para *In natura*, peso `0,5` para *Processado* e `0%` para *Ultraprocessado*).
- **Sinais de Açúcar Adicionado e Sódio Elevado:** sinalização conservadora (`sinal_acucar_sodio`) aplicada somente quando o tipo do produto torna o atributo evidente na descrição (ex.: refrigerantes, biscoitos recheados, salgadinhos, embutidos), sem inventar informações nutricionais.
- **Visualização e Tom Neutro:** gráfico de rosca (*donut*) do equilíbrio NOVA, gráfico temporal comparando essencialidade e ultraprocessados ao longo das compras, e sugestões práticas opcionais redigidas sem julgamentos morais.

---

## Como Instalar e Rodar

### 1. Criar e ativar o ambiente virtual

```bash
python -m venv venv
```

- **Windows (PowerShell):**
  ```powershell
  .\venv\Scripts\Activate.ps1
  ```
  > Se a política de execução do Windows bloquear o `Activate.ps1`, execute os comandos diretamente com o Python da `venv` (sem precisar alterar configurações do sistema):
  > ```powershell
  > .\venv\Scripts\python.exe -m pip install -r requirements.txt
  > .\venv\Scripts\python.exe -m streamlit run app.py
  > ```
- **Linux / macOS:**
  ```bash
  source venv/bin/activate
  ```

### 2. Instalar dependências

```bash
pip install -r requirements.txt
```

### 3. Configurar variáveis de ambiente (opcional)

Copie `.env.example` para `.env` e preencha sua chave caso deseje usar um modelo de IA via API (OpenAI ou Gemini via endpoint compatível):

```bash
cp .env.example .env
```

Conteúdo do `.env`:
```env
LLM_API_KEY=sua_chave_aqui
LLM_MODEL=gpt-4o-mini
```

> **Sem chave de API?** Não há problema: se `LLM_API_KEY` estiver vazia, o sistema ativa automaticamente o **analisador heurístico local** (`src/analyzer.py`), permitindo testar todo o fluxo sem custos nem configuração externa.

### 4. Executar a aplicação

```bash
streamlit run app.py
```

---

## Como Testar Sem Internet (Modo Fallback Offline)

Portais estaduais da SEFAZ frequentemente bloqueiam requisições automatizadas com CAPTCHA ou desafios anti-bot. Por isso, o projeto oferece três caminhos imediatos de teste offline:

1. **Notas de Exemplo em 1 Clique:** na aba **Nova Nota Fiscal** (ou na barra lateral), clique em **Analisar Exemplo #1**, **Analisar Exemplo #2** ou **Importar 2 notas de exemplo**. O arquivo `data/sample_nfce/exemplo_nota_rs.json` contém duas compras realistas em datas diferentes (`2026-11-18` e `2026-12-03`), permitindo testar tanto a análise individual quanto a aba **Histórico & Evolução de Gastos**.
2. **Upload de HTML ou XML salvo:** abra a URL do seu cupom fiscal no navegador, salve a página como `.html` (ou baixe o `.xml`) e faça o upload diretamente na aba **Nova Nota Fiscal**.
3. **Contingência Automática em Bloqueios SEFAZ:** se uma consulta online sofrer timeout ou CAPTCHA, a interface exibe um aviso amigável explicando o motivo e oferece um botão de 1 clique para carregar a nota de exemplo.

---

## Conceitos de IA Aplicados (Anti-Alucinação e Anti-Viés)

O módulo `src/analyzer.py` foi desenhado sob quatro princípios de engenharia de IA confiável:

1. **Saída Estruturada Estrita (Pydantic):** cada item é validado pelo schema `ItemCategorizadoLLM` contendo exatamente `descricao_original`, `nome_normalizado`, `categoria`, `perfil_nutricional`, `classificacao_financeira`, `sinal_acucar_sodio`, `confianca` (`alta`, `media`, `baixa`) e `evidencia`.
2. **Proibição de Alucinação e Sinalização de Incerteza:** o System Prompt proíbe inventar marcas, ingredientes ou atributos ausentes na sigla do cupom. Abreviações ambíguas (como `"ITEM PROMO CX 01"` na nota de exemplo #2) devem receber `confianca="baixa"` em vez de suposições, e `sinal_acucar_sodio` só é sinalizado quando evidente pela descrição do produto.
3. **Zero Matemática no LLM:** modelos de linguagem não realizam somas nem percentuais neste projeto. O fluxo executa em três etapas:
   - Etapa 1 (`analyzer.py`): classifica apenas os significados dos itens;
   - Etapa 2 (`metrics.py`): calcula deterministicamente todos os totais, índices de essencialidade, índice de saudabilidade nutricional (NOVA), alertas de açúcar/sódio e proporções em Python;
   - Etapa 3 (`analyzer.py`): entrega os números já consolidados para o modelo apenas redigir observações objetivas.
4. **Tom Neutro e Sem Viés:** o System Prompt proíbe julgamentos morais ou linguagem punitiva sobre hábitos de consumo, mantendo as observações factuais, empáticas e acompanhadas de sugestões práticas opcionais.

---

## Desenvolvimento com Antigravity (Tramontina) e Git

Este projeto foi estruturado e evoluído com apoio do **Antigravity (Tramontina)** aliado ao controle de versão com **Git**, adotando boas práticas de engenharia de software e IA aplicada:

- **Arquitetura modular e contratos tipados:** definição explícita de fronteiras entre leitura de QR Code (`src/qr_reader.py`), parsing resiliente de SEFAZ (`src/nfce_parser.py`), camada semântica com Pydantic (`src/analyzer.py`), métricas determinísticas em SQLite (`src/metrics.py`) e visualização (`src/charts.py`).
- **Iteração orientada a cenários reais:** aprimoramento contínuo do pipeline OpenCV (`QRCodeDetectorAruco` + recortes + contraste CLAHE) para lidar com fotos reais de cupons térmicos comprimidas via WhatsApp.
- **Versionamento e entrega limpa (.zip):** antes de compactar o projeto para entrega ou publicar no Git, garanta que arquivos sensíveis, bancos locais e caches (`.env`, `venv/`, `__pycache__/`, `*.db`, `.DS_Store`) não sejam incluídos.

### Gerando um `.zip` limpo para entrega

Com Git inicializado (respeitando o `.gitignore`):
```bash
git archive --format=zip --output=../nfce-monitor-entrega.zip HEAD
```

Ou via PowerShell (copiando apenas os arquivos do código-fonte e exemplos, sem `venv`, `.env`, `*.db` ou `__pycache__`):
```powershell
$dest = "..\nfce-monitor-limpo"
Remove-Item -Recurse -Force $dest -ErrorAction SilentlyContinue
robocopy . $dest /E /XD venv .venv __pycache__ .git /XF .env *.db *.pyc
Compress-Archive -Path "$dest\*" -DestinationPath "..\nfce-monitor-entrega.zip" -Force
```

---

## Melhorias Futuras

- **Normalização de preços por unidade de medida (R$/kg e R$/L):** comparar custo por quilo/litro entre compras diferentes para detectar variações de inflação pessoal por produto.
- **Dicionário colaborativo de abreviações regionais:** cache local em SQLite para memorizar confirmações manuais do usuário em itens marcados com `confianca="baixa"`.
- **Suporte ampliado a layouts estaduais de NFC-e:** extratores dedicados adicionais para particularidades de HTML das SEFAZ de outros estados além do padrão SVRS/RS.
- **Exportação de relatórios:** geração de resumo mensal em CSV/PDF a partir do banco `data/compras.db`.
