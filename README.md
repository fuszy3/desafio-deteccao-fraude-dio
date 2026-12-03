# Detecção de Fraude em Cartão de Crédito com Machine Learning

Projeto desenvolvido para o desafio de detecção de fraude em transações reais de cartão de crédito, percorrendo o pipeline completo em Python: exploração do desbalanceamento, preparação dos dados, treino e comparação de modelos, avaliação com métricas adequadas, ajuste de limiar de decisão e explicabilidade com SHAP.

## 1. O Problema e Por Que o Desbalanceamento Muda a Avaliação

A base de dados contém transações de cartão de crédito com variáveis transformadas por PCA (`V1` a `V28`), além de `Time`, `Amount` (valor da transação) e `Class` (`0` para normal e `1` para fraude).

- **Desbalanceamento severo:** cerca de 99,83% das transações são normais e apenas ~0,17% são fraudes.
- **Por que a acurácia engana:** um modelo que classifica tudo como transação normal (`0`) atinge quase 99,83% de acurácia, mas não identifica nenhuma fraude.
- **Métricas focadas na classe de fraude (`1`):**
  - **Recall:** mede quantas fraudes reais o modelo conseguiu encontrar.
  - **Precisão:** mede quantas transações marcadas como fraude eram realmente fraude.
  - **F1-Score:** equilibra precisão e recall.
  - **Curva Precision-Recall:** mais informativa que a curva ROC em cenários muito desbalanceados, pois evita a impressão otimista gerada pela enorme quantidade de transações normais.

## 2. Preparação dos Dados

- **Leitura direta via URL:** os dados são carregados diretamente do link oficial com `pd.read_csv`, sem versionar o arquivo CSV no repositório.
- **Transformação logarítmica:** aplicação de `np.log1p` em `Amount` para suavizar valores extremos e lidar com valores zerados.
- **Divisão estratificada:** separação em treino e teste usando `stratify=y` para manter a proporção de fraudes em ambos os conjuntos.
- **Padronização:** uso de `StandardScaler` para colocar as variáveis na mesma escala, evitando vazamento de dados ao ajustar no treino e aplicar no teste (e dentro de `Pipeline` na etapa de ajuste).

## 3. Comparação dos Modelos (Classe de Fraude)

| Modelo | Precisão (Fraude) | Recall (Fraude) | F1-Score (Fraude) | Observações |
| :--- | :---: | :---: | :---: | :--- |
| Regressão Logística | Ver saída do notebook | Ver saída do notebook | Ver saída do notebook | Baseline linear |
| Random Forest (`class_weight='balanced'`) | Ver saída do notebook | Ver saída do notebook | Ver saída do notebook | Maior peso automático para a classe minoritária |
| XGBoost | Ver saída do notebook | Ver saída do notebook | Ver saída do notebook | Gradient boosting com balanceamento via `scale_pos_weight` |

## 4. Limiar de Decisão e Explicabilidade com SHAP

- **Limiar de decisão:** reduzir o corte de probabilidade de `0.5` para `0.3` busca ampliar o **recall** para capturar mais fraudes, avaliando o impacto na **precisão** e nos falsos alertas.
- **Importância das variáveis e SHAP:** além da importância global das variáveis no modelo baseado em árvores, o **SHAP** mostra o quanto cada variável
