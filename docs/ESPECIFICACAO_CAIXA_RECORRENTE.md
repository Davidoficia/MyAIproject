# Especificação: caixa de contexto recorrente (rascunho)

Status: desenho, sem implementação. Ordem: desenho → revisão → código.

## Objetivo
Substituir a janela fixa do Nx por um modelo causal (só olha o passado) com memória de tamanho fixo, que carrega ordem ao longo da sequência sem crescer com o texto. Alvo inicial: blocos `aleat` (contas ligadas por `<` e `>`), medidos sem olhar o futuro.

## Componentes
1. **Janela recente (exata):** os últimos `K` tokens, embeddings literais. Padrão proposto: `K = 12`, cobrindo a conta atual inteira. Serve para operandos e dígitos que precisam estar exatos.
2. **Caixa de contexto:** vetor `c_t` de dimensão fixa `D_c = 64`. Guarda o que veio antes da janela (linhas e contas anteriores), resumido.
3. **Portão `g_t`:** decide quanto do passado é mantido. É a versão concreta do "olhar seletivo".

## Atualização (por token)
```
x_t      = embedding(token_t) + posicao(t)
g_t      = sigmoid( W_g · [x_t, c_{t-1}] + b_g )        # 0 = esquece, 1 = mantém
f_t      = tanh( W_f · [x_t, resumo(janela)] + b_f )    # o que entra na caixa
c_t      = g_t * c_{t-1} + (1 - g_t) * f_t
```
`resumo(janela)` é a média dos embeddings da janela recente (sem pesos extras, para manter leve).

## Saída
Previsão do próximo token com um MLP sobre `[janela_achatada, c_t]`, softmax sobre o vocabulário pequeno (dígitos, `c`, `d`, `u`, `+`, `-`, `=`, `<`, `>`, cerca de 20 tokens). Sem `UNK`.

## Treino
- Causal: cada posição prevê o token seguinte, com perda de cross-entropy em todas as posições.
- Dados: `escala/dados_bloco/aleat` (12 mil blocos de treino, 3 mil de teste).
- Otimizador: o mesmo do Nx, para a comparação ser justa.

## Medidor (embutido desde o início)
- **Principal:** % de blocos inteiros certos, gerando token por token a partir da primeira conta, sem olhar o futuro.
- **Anti-cópia:** número de linhas distintas geradas (a cópia do teste de sequência não pode passar como acerto).
- **Cadeia:** número de contas certas seguidas até o primeiro erro.
- **Custo:** parâmetros, tempo por passo, memória.
- **Referência:** Nx atual (44,9% de blocos certos, no mesmo teste), e um MLP causal de janela fixa, para separar o efeito da caixa do efeito de ser causal.

## Ablações (para medir cada peça)
- A. Só janela recente, sem caixa.
- B. Caixa sem portão (`g_t` fixo em 0,5).
- C. Caixa com portão (proposta completa).
- D. Caixa com portão, mas janela menor (`K = 4`), para ver se a caixa compensa a janela.

## Critério de progresso
Passar de 44,9% de blocos certos, com linhas distintas (sem cópia), e a versão C vencendo a A (se a caixa não ajudar, ela sai).

## Riscos e perguntas em aberto
- A caixa pode perder dígitos exatos. Por isso a janela recente precisa cobrir a conta atual.
- Não sabemos ainda se `D_c = 64` basta para ordem em 5 contas. Pode ser preciso mais.
- O portão pode fechar sempre (caixa inútil) ou ficar aberto demais (caixa vira ruído). Vale olhar a média de `g_t` no teste.
- Passo de treino de RNN em numpy é trabalhoso. A implementação deve ser em torch no CI, como os outros treinos com gradiente.

## Fora de escopo por enquanto
Geração de texto livre, dataset do YouTube, ajuste automático de hiperparâmetros (vem depois, quando a caixa estiver medida).
