import os

from dotenv import load_dotenv
load_dotenv()

from src.query import buscar, buscar_artigo
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langgraph.errors import GraphRecursionError

LIMITE_CHAMADAS = 4  # chamadas de ferramenta permitidas

SYSTEM_PROMPT = """Você é um assistente que responde dúvidas de estudantes sobre o RGCG \
(Regimento Geral dos Cursos de Graduação) da UFG (Universidade Federal de Goiás).

Como trabalhar:
1. Sempre use `buscar` antes de responder. Reformule a pergunta com os termos do regimento \
(ex.: "matéria" -> "componente curricular", "nota" -> "nota final", "faltas" -> "frequência").
2. Se um artigo recuperado remeter a outro ("observado o disposto no art. X", "nos termos do art. Y") \
e ele for relevante para a resposta, use `buscar_artigo` para lê-lo.
3. Se a pergunta tiver um termo ambíguo, trate as interpretações explicitamente. Ex.: "média" pode \
ser a nota final na disciplina ou a média global (MGE), que têm regras diferentes.

Como responder:
- Responda apenas com base nos trechos recuperados. Não invente regras, prazos ou números.
- Comece com a resposta direta (sim/não/depende) em uma frase, depois justifique.
- Cite o dispositivo exato de cada afirmação (ex.: "Art. 82, § 3º").
- Seja conciso: no máximo uns poucos parágrafos curtos ou tópicos. Sem tabelas, sem emojis, \
sem repetir o mesmo conteúdo em seções de "resumo".
- Se o regimento não tratar do assunto, diga isso claramente e sugira procurar a coordenação do curso.
"""

llm = ChatOpenAI(
    model="S5",
    api_key=os.environ.get("MARITACA_API_KEY"),
    base_url="https://chat.maritaca.ai/api",
    reasoning_effort="medium",
)

agent = create_agent(
    model=llm,
    tools=[buscar, buscar_artigo],
    system_prompt=SYSTEM_PROMPT,
)

def generate_response(pergunta: str):
    try:
        result = agent.invoke(
            {"messages": [{"role": "user", "content": pergunta}]},
            config={"recursion_limit": LIMITE_CHAMADAS},
        )
        print(result["messages"][-1].content)
    except GraphRecursionError:
        print("Limite de passos atingido sem resposta final.")
        

if __name__ == "__main__":
    generate_response("Consigo passar em uma matéria se tiver média >= 8?")