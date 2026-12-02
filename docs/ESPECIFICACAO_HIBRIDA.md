# Especificação: arquitetura híbrida causal (rascunho)

Status: desenho, sem implementação. Ordem: desenho → revisão → código no CI (torch).
Complementa `docs/ESPECIFICACAO_CAIXA_RECORRENTE.md`.

## Motivação
Medido localmente (numpy, D = 64, uma cabeça): a atenção causal pura cresce de forma quadrática. De 512 a 4.096 tokens, o tempo vai de 6 ms para 311 ms e a memória de 2 MB para 134 MB. A caixa recorrente cresce linear e tem memória constante. A híbrida tenta manter o que a atenção faz bem (olhar com precisão para o que está perto) sem pagar o custo quadrático.

## Componentes
1. **Janela exata e causal:** últimos `K = 12` tokens, embeddings literais, mais posição.
2. **Caixa recorrente:** vetor `c_t` de dimensão 64, atualizado por portão, como na especificação da caixa.
3. **Atenção local:** atenção causal restrita aos últimos `W = 16` tokens (janela deslizante). Custo `O(n · W)`, não `O(n²)`.
4. **Cabeça de saída:** MLP sobre `[atenção_local, janela_achatada, c_t]`, softmax sobre o vocabulário de cerca de 20 tokens.

## Atualização (por token t)
```
x_t      = embedding(token_t) + posicao(t)
a_t      = atencao_causal(x_t, x[t-W+1 .. t])         # só o passado recente
g_t      = sigmoid( W_g · [x_t, c_{t-1}] + b_g )
f_t      = tanh( W_f · [x_t, resumo(janela)] + b_f )
c_t      = g_t * c_{t-1} + (1 - g_t) * f_t
y_t      = MLP( [a_t, janela_t, c_t] )
```

## Por que cada parte
- A atenção local cuida do que está perto e exige precisão.
- A caixa cuida do que está longe (linhas e contas anteriores), com custo constante.
- A janela exata garante que os operandos da conta atual não se percam no resumo.

## Treino
- Causal, cross-entropy em todas as posições.
- Dados: `escala/dados_bloco/aleat` (12 mil de treino, 3 mil de teste). Depois, `pad`, para checar cópia.
- Implementação em torch no CI, com a mesma semente e o mesmo número de passos que as outras versões.

## Comparações obrigatórias
| Versão | Componentes | Papel |
|---|---|---|
| Nx atual | janela simétrica, passes | referência (44,9% de blocos certos) |
| Atenção pura causal | atenção sobre tudo | teto de acerto, com custo quadrático |
| Só caixa | janela + caixa | o que a caixa faz sozinha |
| Só atenção local | janela + atenção de W | o que a atenção local faz sozinha |
| Híbrida | janela + caixa + atenção local | proposta |

## Medidor
- **Principal:** % de blocos inteiros certos, gerando token por token, sem olhar o futuro.
- **Anti-cópia:** linhas distintas geradas.
- **Cadeia:** contas certas seguidas até o primeiro erro.
- **Custo:** tempo, memória e parâmetros, medidos com a mesma passada do `custo.py`, para cada comprimento.
- **Escala:** o acerto em blocos com 5, 10 e 20 contas, para ver se a híbrida mantém o acerto quando o contexto cresce.

## Critério de progresso
- A híbrida passa de 44,9% de blocos certos.
- Ela fica perto da atenção pura (teto), mas com custo linear.
- A híbrida vence a versão só caixa e a só atenção local. Se não vencer, a parte que não ajuda sai.

## Riscos
- A atenção local com `W = 16` pode não cobrir dependências longas dentro do bloco, então a caixa precisa compensar.
- Mais componentes podem ser mais difíceis de treinar. Por isso as ablações são obrigatórias.
- Em celular, o tamanho do modelo importa tanto quanto a complexidade: vale medir os parâmetros de cada versão.

## Fora de escopo por enquanto
Geração de texto livre, dataset do YouTube, ajuste automático de hiperparâmetros.
