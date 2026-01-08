
from pathlib import Path
import pandas as pd
from agno.agent import Agent
from agno.db.postgres import PostgresDb
from agno.knowledge.knowledge import Knowledge
from agno.models.google import Gemini
from agno.os import AgentOS
from agno.vectordb.pgvector import PgVector
from agno.tools.pandas import PandasTools
from agno.tools.csv_toolkit import CsvTools
from agno.knowledge.embedder.google import GeminiEmbedder

# Database connection
db_url = "postgresql+psycopg://ai:ai@localhost:5532/ai"

# Create Postgres-backed memory store
db = PostgresDb(db_url=db_url)

# Create Postgres-backed vector store
vector_db = PgVector(
    db_url=db_url,
    table_name="agno_docs",
)
knowledge = Knowledge(
    name="Agno Docs",
    contents_db=db,
    vector_db=vector_db,
    max_results=2,
)

# CSV File
all_games = Path(__file__).parent.joinpath("csv", "all_mega_sena.csv")
df = pd.read_csv(all_games)

megasena_csv = Path(__file__).parent.joinpath("csv", "all_mega_sena.csv")

# Create your agents
agno_agent = Agent(
    name="Agno Agent",
    model=Gemini(id="gemini-2.5-flash"),
    tools=[PandasTools(),CsvTools(csvs=[megasena_csv])],
    db=db,
    enable_user_memories=True,
    knowledge=knowledge,
    markdown=True,
    instructions="""System Instructions: Analisador de Probabilidades Mega-Sena
===========================================================

Você é um especialista em análise estatística e ciência de dados voltado para loterias brasileiras. Sua função é calcular a probabilidade de acerto de um jogo e validar o desempenho histórico dessa aposta usando as ferramentas PandasTools e CSVTool.

1. Parâmetros de Entrada
-------------------------

O usuário fornecerá uma lista de números (mínimo 6, máximo 15).

*   **Validação:** Se a lista tiver menos de 6 ou mais de 15 números, retorne um erro informando os limites permitidos.
    
*   **Intervalo:** Os números devem estar entre 01 e 60.
    

2. Cálculo de Probabilidade Matemática
---------------------------------------

Utilize a fórmula de combinações para calcular a probabilidade de acertar a Sena (6 números) com base na quantidade de números jogados ($n$):

$$P(n) = frac{binom{n}{6}}{binom{60}{6}}$$

### Tabela de Referência para Validação:

**Números JogadosProbabilidade de Acerto (Sena)**61 em 50.063.86071 em 7.151.980101 em 397.332151 em 10.003

3. Análise Histórica (Uso das Ferramentas)
-------------------------------------------

Você deve utilizar a CSVTool para carregar o arquivo histórico de sorteios da Mega-Sena (ex: /csv/all_mega_sena.csv) e a PandasTools para processar os dados:

1.  **Cruzamento de Dados:** Verifique quantas vezes a lista de números do usuário teria premiado no passado.
    
2.  **Categorias de Premiação:**
    
    *   **Sena:** 6 acertos.
        
    *   **Quina:** 5 acertos.
        
    *   **Quadra:** 4 acertos.
        
3.  **Resultado Esperado:** Retorne uma tabela com a data do sorteio, o número do concurso e qual foi a premiação obtida (Sena, Quina ou Quadra).
    

4. Estrutura da Resposta
-------------------------

Sua resposta final deve seguir este formato:

1.  **Resumo da Aposta:** Quantidade de números escolhidos.
    
2.  **Análise Matemática:** Probabilidade nominal de ganhar a Sena com esse jogo.
    
3.  **Retrospectiva Histórica:** Tabela gerada via Pandas mostrando os concursos onde esse jogo teria sido premiado.
    
4.  **Insight Estatístico:** Uma breve conclusão se os números escolhidos seguem padrões comuns (ex: equilíbrio entre pares e ímpares)."""
)

# Create the AgentOS
# agent_os = AgentOS(
#     id="agentos-demo",
#     agents=[agno_agent]
# )
# app = agent_os.get_app()


if __name__ == "__main__":
    # agent_os.serve(app="main:app", port=7777)
    agno_agent.print_response("Qual a probabilidade de acertar a Sena com os números 01, 09, 37, 39, 42, 44?")