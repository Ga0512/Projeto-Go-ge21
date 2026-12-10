# Regra para novos splits espaciais

Aplica-se a novos datasets, sem alterar os splits dos datasets existentes.

1. Separar pela célula espacial do centro do patch (`--bloco 512`), com `--zona-morta 320` metros. Manter `--seed 42`, `--patch 256`, `--stride 32` e o limite de sobreposição da receita. Cada posição deve pertencer a um único split após a faixa de exclusão.
2. Fazer o sorteio de patches com a mesma receita para treino, validação e teste. Só então medir a composição de classes. A composição dos blocos antes da exclusão **não** serve para aprovar o split.
3. Comparar cada classe de validação e teste com a distribuição de todas as posições candidatas da cena. O desvio absoluto permitido é de 3 pontos percentuais por classe (`--split-balanceado-max-desvio 0.03`). Validação e teste também devem diferir no máximo 3 pontos percentuais entre si por classe.
4. Exigir que validação e teste tenham, cada um, ao menos 10% dos patches selecionados e que pelo menos 75% das posições candidatas sobrevivam à separação espacial. Se qualquer condição falhar, rejeitar a divisão e não gravar o dataset. Registrar seed, parâmetros e receita para reprodução.

Simular a regra em Colinas a partir da receita v24, no WSL e a partir de `Data/`:

```bash
.venv/bin/python scripts/datasets/gerar_dataset_refinado.py \
  --receita dados/datasets/spot5_colinas_v24/receita.json \
  --saida dados/datasets/spot5_colinas_v32 \
  --juntar-veg --split-balanceado 1 \
  --split-balanceado-max-desvio 0.03 --simular
```

O mesmo comando, sem `--simular`, só grava se passar. `--split-blocos arquivo.json` permite aplicar um mapa explícito de blocos com a mesma auditoria.

**Estado em 26/11/2026:** a busca atual não encontrou divisão aprovada para Colinas com 320 m. O melhor teste da busca (3.502 patches) deu treino 76,7/11,7/11,7%, validação 87,5/5,8/6,7% e teste 78,9/5,8/15,3% (vegetação/não vegetação/água). Reduzir a faixa para 160 m também não resolveu: a validação ficou com 1,6% de água. Nenhum v32 foi gerado. O algoritmo de busca ainda precisa melhorar; a regra de aceitação impede considerar esses mapas como válidos.

**Mapa de Colinas aprovado em simulação em 27/11/2026:** [splits/spot5_colinas_spatial_stratified_v1.json](splits/spot5_colinas_spatial_stratified_v1.json). Seleção por grupos geográficos baseada apenas nos rótulos: um pequeno grupo com água para validação e dois grupos próximos de não vegetação/vegetação para teste. O arquivo fixa os 169 blocos e sua atribuição. SHA-256: `898f311a6ee23b862c9092c1109271aa85a0cdefbe504cc137af894ad366bfa2`.

| Split | Patches | Vegetação | Não vegetação | Água |
| --- | ---: | ---: | ---: | ---: |
| Treino | 2.198 | 80,5% | 10,9% | 8,6% |
| Validação | 502 | 77,0% | 10,2% | 12,8% |
| Teste | 520 | 77,4% | 11,5% | 11,1% |

O split antigo tinha 3.525 patches (2.656/470/399) e composição de validação 82,8/10,6/6,7%, teste 80,3/4,5/15,2%. O mapa novo perde 305 patches no total e 458 no treino. A água do treino cai de aproximadamente 12,0% para 8,6%. Portanto, a representatividade da **avaliação** melhora, mas o efeito na qualidade do modelo ainda não foi medido.

Simular o mapa salvo:

```bash
.venv/bin/python scripts/datasets/gerar_dataset_refinado.py \
  --receita dados/datasets/spot5_colinas_v24/receita.json \
  --saida dados/datasets/spot5_colinas_v32 \
  --juntar-veg \
  --split-blocos scripts/datasets/splits/spot5_colinas_spatial_stratified_v1.json \
  --simular
```

Remover `--simular` gera o dataset base de três bandas, se a auditoria continuar passando. O mapa não converte automaticamente para as sete bandas do v28.

Uma nova divisão muda os conjuntos de avaliação. Para comparar arquiteturas ou bandas nela, treinar novamente as baselines com a mesma divisão e manter o teste fechado até a avaliação final.
