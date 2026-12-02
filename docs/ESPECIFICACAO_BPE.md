# Especificação: tokenização por subpalavras (BPE), rascunho

Status: desenho, sem implementação. Ordem: desenho → revisão → código.

## Problema
O Nx usa vocabulário de palavras inteiras, com 8 mil entradas. Na história de teste, 87 de 587 palavras (cerca de 15%) ficam fora do vocabulário e viram `UNK`. Palavras raras, flexões e nomes próprios são os casos mais comuns.

## Objetivo
Trocar o vocabulário de palavras por um de subpalavras (BPE), para que qualquer palavra seja montada com pedaços conhecidos, reduzindo `UNK` a quase zero, sem perder o formato das contas.

## Regra dos dígitos (obrigatória)
- Dígitos `0` a `9` e os símbolos das contas (`c`, `d`, `u`, `+`, `-`, `=`, `<`, `>`) são **sempre tokens de um caractere**.
- O BPE nunca junta dígitos. Assim, `0 C 3 D 4 U` continua com a mesma forma que o treino de contas usa.
- Essa regra se aplica só ao treino de contas. Para texto, o BPE trabalha livre, mas com os dígitos fixos.

## Tamanho do vocabulário
- Duas opções a testar: **8 mil** (mesmo tamanho do Nx atual, para comparação justa) e **16 mil** (mais cobertura).
- A comparação de tamanho precisa ser feita com o mesmo orçamento de treino.

## Treino do tokenizador
- Usar o corpus de texto disponível (Wikipédia pt, livros de domínio público, e futuramente os dados gerados e revisados).
- Não entrar com o texto da história de teste no treino do tokenizador, para não vazar o teste.
- Ferramenta: uma biblioteca de BPE (por exemplo, `tokenizers` ou `sentencepiece`), que o CI instala com pip.

## Teste de cobertura (antes de treinar o modelo)
- Medir a porcentagem de `UNK` na história de teste, com o vocabulário de palavras atual (linha de base: 15%) e com o BPE de 8 mil e de 16 mil.
- Medir também o número médio de tokens por palavra, porque BPE gera mais tokens por texto, e isso encarece a sequência.
- Só passa para o treino quem reduzir `UNK` a quase zero sem explodir o número de tokens.

## Comparações obrigatórias
| Versão | Tokenização | Papel |
|---|---|---|
| Nx atual | palavras, 8 mil | referência |
| Nx com BPE 8 mil | subpalavras, 8 mil | mesmo tamanho, muda só a tokenização |
| Nx com BPE 16 mil | subpalavras, 16 mil | mais cobertura |

Cada versão é treinada do zero, com a mesma semente e o mesmo número de passos.

## Medidor
- **Cobertura:** `UNK` na história e no teste.
- **Acerto:** palavra mascarada no teste da história (linha de base: 23,8% de top-1, 39,2% de top-5).
- **Geração:** continuação a partir do prefixo da história, com amostragem, para ver se sai menos salada de palavras.
- **Contas:** o acerto nas contas não pode cair, porque o BPE não mexe nos dígitos.
- **Custo:** tamanho do vocabulário e número de parâmetros da camada de saída.

## Critério de progresso
- `UNK` abaixo de 2% na história.
- Acerto no teste da história acima da linha de base.
- Contas com o mesmo acerto de antes (99,97% de referência).

## Riscos
- Mais tokens por texto deixa a sequência mais longa, o que pesa na janela e no custo.
- Um vocabulário maior espalha as palavras raras, e elas podem ficar com pouca informação no treino.
- Trocar o tokenizador invalida todos os checkpoints antigos. Por isso a comparação é sempre do zero.

## Fora de escopo por enquanto
Geração de texto livre, ajuste automático de hiperparâmetros, dados gerados pelo Gemini (eles entram depois, com o juiz e o filtro).
