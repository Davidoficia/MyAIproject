# Plano: aprendizado com web, professor externo e RL (decisões e rascunho)

Status: decisões tomadas (ver "Decidido"), implementação pendente. Primeiro: validar o protótipo de janela (proto/).

## Decidido
- **Orçamento de dados:** 130 milhões de caracteres por execução (piso da faixa de 130–260M). Leitura em fluxo, buffer pequeno na RAM, limite no total baixado.
- **Fontes:** Wikipédia pt (CC BY-SA), livros de domínio público (já no pipeline) e web via Common Crawl (mC4 / CulturaX), aceitando os termos do Common Crawl.
- **Professor externo (só pós-treino):** Albertina 100M PTBR (encoder, MIT, 100M parâmetros, 12 camadas, hidden 768). Motivo: é um modelo de preenchimento de máscara, parecido com o objetivo do Nx.
- **Tokenização:** BPE de 4000 (no protótipo: UNK 0% no teste, 1,44 token por palavra).

## Pontos de atenção
- A Albertina foi treinada com OSCAR-2301 (web, derivado do Common Crawl). Se o Nx também treinar nessa web, o professor já viu parte do texto. Para o teste de gramática, usar um corpus fora do treino dele (ex.: livros de domínio público).
- A Albertina tem 100M de parâmetros, bem acima de "alguns milhões". Se o custo de pontuar pares for alto, reavaliar.
- Aceitar Common Crawl exige registrar a proveniência de cada item (URL, data do snapshot) e respeitar robots.txt.

## 1. Web em fluxo, com orçamento fixo
- Leitura em fluxo (um item por vez), sem carregar tudo na memória.
- Orçamento fixo por execução: 130M caracteres. O modelo não decide o próprio limite.
- Deduplicação por trecho antes de contar o orçamento.
- Pendente: escolher o recorte do Common Crawl (idioma pt, domínio, data) e o código de leitura.

## 2. Professor externo (pós-treino)
- Papel: avaliar gramática e concordância, e servir de referência para o Nx.
- Dados de preferência: frases reais estragadas de forma controlada (troca de gênero, número, preposição, ordem). Sem dado gerado por IA.
- Pontuação: pseudo-log-verossimilhança (PLL) da frase original contra a estragada.
- Pendente: medir o acerto do professor num quiz de gramática com gabarito humano.

## 3. Reinforcement learning (sobre o Nx já treinado)
- Política: o próprio Nx, gerando por preenchimento.
- Recompensa: aceitabilidade pelo professor, menos penalidade de repetição e de trecho copiado do treino.
- Algoritmo: REINFORCE com linha de base média de grupo (tipo GRPO), com regularização pra não afastar muito do modelo de referência.
- Riscos: recompensa hackeada (frases curtas, pontuação), colapso de diversidade e juiz circular. Avaliar sempre com gabarito humano às cegas.
