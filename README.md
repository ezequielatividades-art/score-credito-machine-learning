# Score de Crédito com Machine Learning

Projeto de estudo em Python: modelo de classificação que prevê o score de crédito de clientes (**Bom / Ok / Ruim**) a partir de dados financeiros e de comportamento de pagamento.

> Base pública/simulada para fins de estudo — não são dados reais de banco ou clientes.

## O problema

Um banco precisa classificar clientes pelo score de crédito de forma automática e consistente. A pergunta do projeto: com o histórico financeiro do cliente, um modelo consegue prever se o score dele é Bom, Ok ou Ruim?

## Dados

- **100.000 registros** de **12.500 clientes** (8 meses por cliente), 25 colunas
- Variáveis: idade, profissão, salário anual, contas, cartões, juros, empréstimos, dias de atraso, dívida total, uso de crédito, histórico, investimento mensal, comportamento de pagamento, entre outras
- Alvo (`score_credito`): Standard/Ok 53,2% · Poor/Ruim 29,0% · Good/Bom 17,8%

## Método

1. Importação e inspeção da base com **Pandas**
2. Codificação das variáveis categóricas (profissão, mix de crédito, comportamento de pagamento) com **LabelEncoder** — um codificador por coluna, reaproveitado na base de novos clientes
3. Separação treino/teste (70/30) **por cliente** — cada cliente aparece em 8 meses da base; dividir por linha vazaria meses do mesmo cliente para os dois lados
4. Treinamento e comparação de dois modelos do **Scikit-learn**:
   - **Random Forest**
   - **KNN** (k-vizinhos mais próximos)
5. Avaliação por acurácia no conjunto de teste e previsão em 3 novos clientes

## Resultado

| Modelo | Acurácia (teste, divisão por cliente) |
|---|---|
| **Random Forest** | **67,99%** |
| KNN (padronizado) | 61,38% |

Na divisão aleatória por linha, os números sobem para 82,45% × 73,69% — mas é vazamento: o modelo reconhece cliente conhecido em vez de prever cliente novo. Referência: chutar sempre "Ok" daria ~53%.

Variáveis mais importantes no Random Forest: dívida total, juros do empréstimo, mix de crédito, idade do histórico de crédito e dias de atraso — ou seja, o modelo pesa mais o endividamento e o histórico do que, por exemplo, a profissão.

Previsão para os 3 novos clientes da base de exemplo: Ruim, Ruim, Ok.

## Limitações e próximos passos

- LabelEncoder impõe ordem artificial às categorias; testar One-Hot Encoding
- KNN sem normalização das variáveis tende a performar pior; testar com escala
- Avaliar além da acurácia: matriz de confusão e custo de errar um cliente Ruim como Bom

## Como rodar

```bash
pip install pandas scikit-learn
jupyter notebook score_credito.ipynb
```

Arquivos: `score_credito.ipynb` (notebook do projeto) e `novos_clientes.csv` (exemplo de previsão). A base principal de treino não está versionada pelo tamanho; o notebook espera um `clientes.csv` com a estrutura descrita acima.

## Autor

**Ezequiel Moreira** — operações, processos e dados.
[LinkedIn](https://www.linkedin.com/in/ezequielmarcossantosmoreira) · [GitHub](https://github.com/ezequielatividades-art)
