# Especificação: modelo simbólico que entende melodia (rascunho)

Status: desenho, sem implementação. Ordem: desenho → revisão → código no CI (torch) → fine-tune no Kaggle.

## Objetivo
Primeiro, o modelo aprende a entender melodia monofônica (uma voz só). "Entender" aqui é testável: prever, preencher, classificar e comparar. Áudio, letra e geração de música completa ficam fora desta fase.

## Escopo
Dentro:
- Melodia monofônica extraída de MIDI simbólico (POP909: faixa de melodia; MAESTRO: voz principal, se necessário).
- Tarefas: previsão da próxima nota, infilling (preencher trecho no meio), tonalidade, contorno/intervalos, similaridade por embedding.

Fora (por enquanto):
- Áudio → MIDI, letra, polifonia, geração de música completa.

## Vocabulário de tokens (embedding composto)
Cada nota vira um vetor somando embeddings de campos separados. Sem BPE, sem vocabulário de texto.

| Campo | Valores | Observação |
|---|---|---|
| pitch | 0–127 (ou faixa útil) + PAD/BOS/EOS/MASK | MASK para infilling |
| duração | quantizada em posições (ex.: 1/16 a 4 tempos) | |
| posição no compasso | 0..N-1 (quantizada) | |
| tempo (BPM) | faixas discretas | opcional, token de condição |
| tom (tonalidade) | 24 tons (maior/menor) ou UNK | token de condição, com dropout |

Esses valores são propostas. A tabela final sai da etapa de limpeza de dados, depois da revisão.

## Arquitetura (proposta)
- Transformer decoder-only enxuto, 10–20M parâmetros no baseline.
- Embedding composto (soma dos campos acima).
- RoPE (posição relativa).
- Pre-LayerNorm.
- Máscara causal (previsão) e máscara de infilling (bidirecional nas bordas do buraco).
- Cabeças de saída por campo (sem softmax de texto). Weight tying onde fizer sentido.
- Tokens de condição no início, com dropout para funcionar com e sem rótulo.

## Dados
- Fonte primária: POP909 (melodia separada). Secundária: MAESTRO, se a melodia extraída for confiável.
- Limpeza: remove arquivo quebrado, duplicata e notas fora do range; quantiza.
- Split treino/validação por música, nunca por trecho (evita vazamento).
- Licença de cada dataset conferida antes do uso.
- Dataset tokenizado salvo em `.npy` ou `.bin`. Não vai no repo (tamanho).

## Tarefas e métricas
| Tarefa | Métrica | Baseline |
|---|---|---|
| Próxima nota | perplexidade / acerto top-1 | repetir a última nota |
| Infilling | acerto de pitch e duração no buraco | interpolação simples ou repetir o vizinho |
| Tonalidade | acurácia contra o rótulo do dataset | tonalidade mais frequente |
| Contorno/intervalos | acurácia de classificação | classe majoritária |
| Similaridade | recall@k em busca por embedding | busca por intervalos |

Além das métricas: escuta humana de amostras geradas (métrica sozinha engana).

## Critério de progresso
- O modelo supera os baselines triviais em todas as tarefas de validação.
- A escuta humana não acha as sequências geradas sem sentido.
- Se não superar, a arquitetura é revista antes de escalar.

## Plano de execução
1. Spec revisada (este arquivo).
2. Limpeza e tokenização do POP909 (CI, CPU).
3. Modelo pequeno + testes de shape, máscara causal e infilling (CI).
4. Treino pequeno no CI, checkpoint salvo como artefato/release.
5. Fine-tune no Kaggle (GPU), resultado de volta ao repo.
6. Avaliação e comparação com os baselines.

## Riscos
- Extração de melodia do POP909 pode ter ruído. Validar amostras antes do treino.
- Modelo grande demais para inferência no Termux (Redmi 10A, userland 32-bit). Medir parâmetros cedo.
- Limite de tempo do CI (~6h) e disco. Checkpoint frequente, treino retomável.
