# Plano: aprendizado com pesquisa na web e RL (rascunho, em aberto)

Status: desenho. Nada disso está implementado. Prioridade: primeiro o protótipo de janela (proto/).

## 1. Web em fluxo, com orçamento fixo
- O treino lê as fontes em fluxo (um item por vez, sem carregar tudo na memória).
- Orçamento fixo definido por humano, em bytes ou tokens, por execução. O modelo não decide o próprio limite.
- Fontes com licença aberta (Wikipédia, domínio público, CommonCrawl filtrado pt). Respeitar robots.txt e termos.
- Deduplicação por trecho antes de contar o orçamento.
- Pendente: qual o orçamento e quais fontes entram.

## 2. Modelo externo pequeno (só no pós-treino)
- Papel: avaliador de gramática e concordância, e professor do Nx.
- Dados de preferência saem de frases reais da Wikipédia estragadas de forma controlada (troca de gênero, número, preposição, ordem). Sem dado gerado por IA.
- Pendente: escolha do modelo e checagem da licença (a saída pode ser usada pra treinar outro modelo?).

## 3. Reinforcement learning (sobre o Nx já treinado)
- Política: o próprio Nx, gerando por preenchimento.
- Recompensa: aceitabilidade dada pelo modelo externo, menos penalidade de repetição e de trecho copiado do treino.
- Algoritmo: REINFORCE com linha de base média de grupo (tipo GRPO), com regularização pra não afastar muito do modelo de referência.
- Riscos: recompensa hackeada (frases curtas, pontuação), colapso de diversidade, juiz circular. Medir sempre com gabarito humano às cegas.

## 4. Tokenização
- BPE de 4000 (já medido: UNK 0% no teste, 1,44 token por palavra no protótipo).
