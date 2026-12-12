# Nibble — especificação da arquitetura (v0, pra revisão)

Status: rascunho. Nada implementado ainda. Revisar antes do código.

## 1. Objetivo
Gerar imagens 32x32 RGB em formato cru, byte a byte e bit a bit, com um modelo pequeno.
- Treino: GitHub CI (PyTorch CPU), sem limite prático de memória além do runner.
- Inferência: Termux no Redmi 10A (numpy float32), com KV cache.
- Regra: inferência sem perda. Tudo em float32, sem quantização.

## 2. Dados
- Formato: uma imagem = 32 × 32 × 3 bytes = 3072 bytes, linha por linha, canal interleaved (R,G,B).
- Bits: cada byte = 8 bits, MSB primeiro.
- Fontes:
  - 32 fotos originais (`dataset.bin`, já pronto), tratadas como amostras de imagem inteira.
  - Fruits-360, só variedades "Apple ..." (8.538 amostras, `dataset_fruits360_apples.bin`).
    - Licença: o repositório do GitHub tem MIT, mas o dataset é citado como CC BY-SA 4.0. Confirmar no Mendeley antes de publicar qualquer coisa derivada.
- Divisão: train/val pelo split original do Fruits-360 (Training/Test). As 32 originais ficam só em treino.

## 3. Arquitetura (modo `hybrid`, padrão)

### 3.1 Tronco (byte a byte)
- Vocabulário de entrada: 256 bytes + 1 token BOS (id 256). Vocab = 257.
- Posição: embedding absoluto por posição no byte (0..3071), ou fatorado em linha (32) + coluna (32) + canal (3). Decidir na implementação pelo número de parâmetros (ver §6).
- d_model = 64, 2 camadas, 4 cabeças (d_head = 16).
- Bloco: pré-LayerNorm (eps 1e-5), atenção causal com janela deslizante de 256 bytes, MLP 64 → 256 → 64 com GELU (exato, erf).
- Saída do tronco: vetor h (d=64) por byte.

### 3.2 Atenção com janela e KV cache
- Máscara de treino: causal + janela de 256 (cada posição olha só as 256 anteriores, incluindo ela mesma).
- Cache de inferência: por camada, buffer circular de K e V com 256 entradas. Como os embeddings de posição já entram na entrada, o cache não precisa guardar posição.
- Custo por byte gerado: O(256 · d) por camada.

### 3.3 Cabeça de bit (8 passos por byte, sem atenção)
- Para o byte t, bit k (k = 0..7, MSB primeiro), com bits já gerados b_0..b_{k−1} do mesmo byte:
  - entrada: `h_t + E_bitpos[k] + Σ_{j<k} E_prevbit[j, b_j]`
  - MLP: 64 → 128 → 1, GELU, saída logit. Probabilidade = sigmoid(logit).
- Amostragem: bit a bit, usando a probabilidade. Seed fixo nos testes.
- Parâmetros da cabeça: poucos milhares.

### 3.4 Modos alternativos (flag `mode`)
- `hybrid` (padrão): tronco byte + cabeça bit (§3.3).
- `bit`: mesma arquitetura, mas o tronco roda a cada bit (sequência de 24.576, janela de 1024 bits). Mais lento, pra comparar qualidade.
- `byte`: tronco byte + cabeça softmax de 256 valores. Pra comparação.

## 4. Treino (PyTorch no CI)
- Loss: BCE sobre os bits (cabeça), com teacher forcing: os bits reais do byte alimentam a cabeça.
- Batch: amostras de imagens inteiras, sequência de 3072 bytes, com máscara de janela 256.
- Otimizador: AdamW, lr 3e-4, warmup curto, cosine decay. Valores iniciais, a ajustar.
- Checkpoints a cada época. Artefato final: `nibble_weights.npz` em float32, com nomes de tensor fixos.
- Limite do CI: ~6 h por job. Treino em etapas, retomando do checkpoint.
- Torch CPU fixo em versão exata (ex.: `torch==2.x.y`), pra reprodutibilidade.

## 5. Inferência (numpy no Termux)
- Carrega `nibble_weights.npz`.
- Forward igual ao do torch, mesma ordem de operações sempre que possível.
- Geração: para cada byte, roda o tronco com KV cache, depois 8 passos da cabeça de bit.
- Saída: arquivo PPM P6 32x32 (`header + bytes`), pra visualizar.

## 6. Parâmetros (estimativa)
- Tronco: embeddings + 2 camadas (~100k sem embedding de posição absoluta).
- Embedding de posição absoluto: 3072 × 64 ≈ 197k. Fatorado (linha, coluna, canal): ~2k. Preferir fatorado pra manter o modelo pequeno.
- Cabeça de bit: poucos milhares.
- Meta: ≤ 150k parâmetros no total.

## 7. Testes de paridade (obrigatórios antes de considerar a inferência "sem perda")
- T1. Forward numpy × torch, sequência inteira: diferença máxima absoluta nos logits ≤ 1e-5 (reportar o valor real).
- T2. Forward numpy com KV cache × forward numpy sem cache, passo a passo: ≤ 1e-5.
- T3. Geração com seed fixo: bits gerados pela numpy iguais aos do torch, para 1 imagem inteira.
- T4. Máscara de janela: cache e máscara explícita dão o mesmo resultado nas posições em que a janela se move (teste com sequência > 256).
- T5. Round-trip do formato: `dataset.bin` → bytes → bits → bytes, sem perda.
- Se T1–T3 falharem, a inferência não é sem perda. Parar e investigar antes de seguir.

## 8. Critérios de aceite (v0)
- Treino completa num job do CI abaixo de 6 h.
- Inferência numpy no Redmi gera uma imagem 32x32 em tempo razoável (meta: até ~1 min; medir e ajustar).
- Passa T1–T5.
- Comparação visual entre `hybrid`, `bit` e `byte` com o mesmo dataset e mesmo número de passos de treino.

## 9. Fora de escopo (por enquanto)
- Quantização (int8, etc.).
- Atenção completa sem janela.
- Dataset maior que Fruits-360 + originais.
- Grades de maçãs do chat (pendente: segmentação não confiável; decidir depois).

## 10. Perguntas abertas
- Embedding de posição: absoluto ou fatorado? (recomendado: fatorado)
- Janela: 256 bytes é suficiente pra uma linha (96 bytes) + folga? (recomendado: sim)
- Divisão train/val: usar o split do Fruits-360 ou separar parte das originais?
