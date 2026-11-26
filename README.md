# Classificação de Gêneros de Filmes com Redes Neurais

Projeto desenvolvido para a disciplina de **Inteligência Artificial**, do curso de Bacharelado em Ciência da Computação do Instituto Federal de Goiás (IFG) – Campus Anápolis.

O objetivo do trabalho é classificar automaticamente o gênero de um filme a partir de seu título e de sua descrição (sinopse), utilizando técnicas de processamento de texto e redes neurais.

## Sobre o projeto

Foi implementada uma **Multilayer Perceptron (MLP)** utilizando NumPy, com duas camadas ocultas e camada de saída com Softmax para classificação multiclasse.

A implementação foi realizada manualmente, incluindo a propagação direta (*Forward Propagation*), a função de custo baseada em entropia cruzada, a regularização L2 e a retropropagação (*Backpropagation*), com o desenvolvimento das derivadas necessárias para o cálculo dos gradientes e a atualização dos pesos.

Também foram realizados experimentos com diferentes hiperparâmetros, funções de ativação e representações textuais, além de comparações com modelos e técnicas complementares.

## Como executar

O projeto foi desenvolvido e executado no **Google Colab**.

Para reproduzir os experimentos:

1. Abra o notebook `Projeto_3_IA.ipynb` no Google Colab.
2. Extraia o arquivo `.zip` dentro da pasta [`Dataset`](Dataset/train_data.csv.zip) deste repositório para obter o arquivo `.csv`.
3. Faça o upload do arquivo para o ambiente do Google Colab, utilizando a aba de arquivos à esquerda.
4. Certifique-se de que o arquivo esteja disponível com o nome `train_data.csv`, pois esse é o caminho utilizado na leitura dos dados pelo código.
5. Execute as células sequencialmente, respeitando a ordem original do notebook.

**Atenção ao tempo de execução:** a execução completa dos experimentos pode levar mais de **10 horas**. Algumas etapas possuem custo computacional elevado, principalmente o treinamento do Skip-Gram e os experimentos com Dropout.

O tempo pode variar de acordo com os recursos computacionais disponibilizados pelo Google Colab.

## 1. Estudo introdutório dos dados

Foi utilizado o *Genre Classification Dataset*, contendo aproximadamente 45.000 instâncias e 8 classes de gêneros cinematográficos.

A tarefa consiste em utilizar o título e a descrição de cada filme como entrada para prever seu respectivo gênero.

Um dos aspectos observados inicialmente foi o forte desbalanceamento entre as classes, com predominância de Drama e Documentary.

![Distribuição dos gêneros](Imagens/Dados/distribuicao_classes.png)

## 2. Limpeza e pré-processamento

Inicialmente, o título e a descrição dos filmes foram concatenados em um único texto, formando a entrada textual utilizada pelos modelos.

O pré-processamento incluiu:

- Conversão dos textos para letras minúsculas.
- Remoção de números, pontuações e caracteres especiais.
- Remoção de espaços desnecessários.
- Remoção de textos vazios após a limpeza.
- Utilização de stopwords padrão da língua inglesa.

### Análise das palavras mais frequentes

Foram analisadas as dez palavras mais frequentes de cada classe, antes e depois da remoção dos nomes dos gêneros.

**Antes da remoção dos nomes das classes:**

![Palavras antes da remoção](Imagens/Dados/palavras_antes_dataleakeged.png)

Por conta da aparição dos rótulos no corpus foi realizada a remoção dos nomes das próprias classes entre os termos desconsiderados pelo TF-IDF, buscando evitar vazamento do rótulo (*data leakage*).

**Depois da remoção dos nomes das classes:**

![Palavras depois da remoção](Imagens/Dados/palavras_depois_dataleakeged.png)

### Representação TF-IDF

Após a limpeza, os textos foram transformados em representações numéricas utilizando TF-IDF (*Term Frequency–Inverse Document Frequency*).

Foi utilizada validação cruzada estratificada com 5 folds. O ajuste do TF-IDF foi realizado separadamente em cada fold, utilizando somente os dados de treinamento correspondentes, evitando vazamento de informações entre treinamento e validação.

## 3. Grid Search

Foi realizada uma busca em grade (*Grid Search*) para avaliar diferentes configurações da MLP.

Foram investigadas as seguintes variações:

| Hiperparâmetro | Valores testados |
|---|---|
| Função de ativação | ReLU e Sigmoid |
| Regularização L2 | 0 e 0,0001 |
| Neurônios nas camadas ocultas | (32, 16), (64, 32), (128, 64) |
| Validação | 5-fold cross-validation |

O objetivo foi comparar as configurações e identificar aquelas que apresentaram melhor desempenho nos experimentos.

![Resultados do Grid Search](Imagens/Tabelas/resultados.png)

## 4. Curvas de aprendizado

A partir das configurações selecionadas, foram analisadas as curvas de aprendizado dos modelos.

Foram acompanhadas duas métricas principais durante as épocas de treinamento:

- Entropia cruzada (*Cross-Entropy*).
- Acurácia (*Accuracy*).

As curvas apresentam os resultados de treinamento, validação e teste, considerando a média dos cinco folds.

### ReLU com regularização L2

![Curvas ReLU com regularização](Imagens/Curvas/relu_com_reg.png)

### ReLU sem regularização

![Curvas ReLU sem regularização](Imagens/Curvas/relu_sem_l2.png)

### Sigmoid sem regularização

![Curvas Sigmoid sem regularização](Imagens/Curvas/sigmoid_sem_reg.png)

### Sigmoid com regularização L2

![Curvas Sigmoid com regularização](Imagens/Curvas/sigmoid_com_reg.png)

## 5. Heatmap de variância dos pesos

Foi realizada uma análise da variância dos pesos da rede neural ao longo do treinamento.

Para isso, foram armazenados os pesos das matrizes W1, W2 e W3 ao final de cada época, considerando os treinamentos realizados nos diferentes folds.

A análise foi realizada para as funções de ativação ReLU e Sigmoid.

### Matriz W1

![Heatmap W1](Imagens/HeatMap/W1.png)

### Matriz W2

![Heatmap W2](Imagens/HeatMap/W2.png)

### Matriz W3

![Heatmap W3](Imagens/HeatMap/W3.png)

## 6. Métricas de desempenho

Além da acurácia, foram utilizadas outras métricas para avaliar o desempenho da classificação multiclasse:

- Precisão (*Precision*).
- Revocação (*Recall*).
- F1-Score Macro.
- F1-Score Micro.
- AUROC Macro.

Também foi realizada uma comparação com um baseline utilizando `DummyClassifier` e a estratégia `stratified`, permitindo avaliar o desempenho da MLP em relação a uma classificação aleatória que respeita a distribuição das classes.

### Comparação com RSB

![Tabela Comparação RSB](Imagens/Tabelas/comparacao_RSB.png)

### Curva ROC

![Curva ROC](Imagens/Curvas/roc.png)

### Resultados das métricas por Classe

![Tabelas de métricas](Imagens/Tabelas/metricas_classe.png)

### Matrizes de confusão

Foram analisadas as matrizes de confusão dos modelos com ativação ReLU e Sigmoid, permitindo observar visualmente os resultados das métricas e a distribuição das classificações corretas e incorretas entre os gêneros.

![Matrizes de confusão](Imagens/Dados/Matrizes_confusao.png)

## 7. Nova representação dos dados: Skip-Gram

Em uma etapa posterior, foi investigada uma nova representação textual utilizando Skip-Gram, com o objetivo de complementar as informações extraídas pelo TF-IDF.

Foi utilizado o modelo Word2Vec, por meio da arquitetura Skip-Gram, para aprender representações vetoriais das palavras presentes nos textos de treinamento.

A configuração utilizada incluiu:

- Dimensão dos vetores: 32.
- Janela de contexto: 3.
- Épocas de treinamento: 5.

Os embeddings gerados foram organizados e concatenados à representação TF-IDF, formando uma nova entrada para a MLP.

Os resultados dessa abordagem foram comparados com aqueles obtidos utilizando somente TF-IDF.

### Tabela Resultados com SkipGram

![Tabela Resultados com SkipGram](Imagens/Tabelas/SkipGram.png)

Podemos observar que o SkipGram apresentou melhoras para nosso modelo com estes dados.

## 8. Comparação entre MLP manual e Keras

Também foi realizada uma comparação entre a implementação manual da MLP e uma implementação utilizando Keras.

Para tornar a comparação mais justa, foram utilizados os mesmos dados, arquitetura, parâmetros e pesos iniciais nos dois modelos.

A comparação permitiu observar o comportamento das duas implementações durante o treinamento e verificar os resultados obtidos em condições equivalentes.

## 9. Experimentos com Dropout

Por fim, foram realizados experimentos utilizando a técnica de Dropout na arquitetura da rede neural.

O Dropout desativa aleatoriamente uma fração dos neurônios durante o treinamento, alterando a quantidade de conexões ativas em cada atualização.

Foram investigadas as seguintes taxas:

- 0,0 (sem Dropout).
- 0,2.
- 0,5.

Os experimentos utilizaram a configuração selecionada anteriormente no Grid Search, permitindo comparar o desempenho com e sem a aplicação da técnica.

![Resultados dos experimentos com Dropout](Imagens/Tabelas/dropout.png)

## Apresentação do trabalho

Para consultar os slides utilizados na apresentação do projeto, acesse:

[**Visualizar apresentação do Projeto 3 – Inteligência Artificial**](Slide/Apresentação%20Projeto%203%20IA.pdf)

---

**Disciplina:** Inteligência Artificial  
**Instituição:** Instituto Federal de Goiás – Campus Anápolis  
**Curso:** Bacharelado em Ciência da Computação

**Autores:**
- Isaque Nascimento Rodrigues dos Santos
- Luiz Henrique de Souza Santos

**Data:** 23 de novembro de 2026.