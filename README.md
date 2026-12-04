# Produção e performance de uma usina solar — Outubro/2026

Projeto avaliativo de Machine Learning e Visão Computacional (SENAI/SC). O repositório acompanha três tabelas SCADA do PSID 2093517 e implementa as sete fases descritas no enunciado: EDA, limpeza, integração/engenharia de atributos, análise de performance, regressão, classificação e decisão financeira.

## Resumo executivo

A análise processou 90.540 leituras de inversores após retirar o rodapé que o exportador acrescentou à estação meteorológica; foram identificados 20 inversores, 8.880 leituras meteorológicas válidas e 31 dias no resumo. No cruzamento exato por horário, 240 leituras de inversor não encontraram registro da estação. As variáveis de geração foram usadas para compor o PR e o alvo, mas retiradas das preditoras do detector para evitar vazamento.

A energia diária apresentou correlação de Pearson **0,990** com a irradiação diária. O PR mensal mais baixo foi do inversor **2093517_1_9_3 (0,658)**, seguido por **2093517_1_4_2 (0,683)** e **2093517_1_7_3 (0,730)**. O primeiro também teve disponibilidade menor (**89,1%**) e temperatura interna média elevada (**56,8 °C**); isso justifica inspeção térmica e revisão de paradas/conexões, mas não prova sozinho uma falha específica. Os três cruzaram PR de 0,70 pela primeira vez em **11/10**. Em **14/10**, os 20 inversores ficaram abaixo da mediana individual do PR diário; é um sinal de evento sistêmico a confrontar com manutenção, clima e alarmes do SCADA.

A árvore de regressão com profundidade 12 obteve RMSE de teste **1,48 kW**, MAE **0,85 kW** e R² **0,998**. A estimativa baseada na diferença entre geração esperada e real nos intervalos classificados como baixa performance soma **12.257 kWh**, equivalentes a **R$ 6.128,49** pelo crédito de R$ 0,50/kWh. É uma estimativa contrafactual, sensível ao limiar PR<0,70 e ao modelo de referência.

No conjunto de teste, a melhor árvore classificadora em custo (profundidade ilimitada) gerou **R$ 160,37** de custo estimado, contra **R$ 262,18** para o melhor KNN (k=3). O custo unitário estimado de um falso negativo é **R$ 1,48**, acima dos R$ 0,60 de um falso positivo; ainda assim, no teste desta amostra, o custo agregado da árvore ficou menor. Recomenda-se a árvore como candidata a piloto, com revisão humana dos alertas, validação temporal e recalibração antes de operação.

> Limitações: a partição aleatória pode colocar horários próximos do mesmo inversor nos dois conjuntos; o conjunto cobre só um mês; a potência instalada inferida (DC) varia por inversor e difere da potência nominal AC de 125 kW; PR baixo e sensores não permitem confirmar sozinhos causa física. Os custos são por intervalo e não capturam o custo acumulado de falhas repetidas.

## Arquivos

- `projeto_usina_solar.ipynb`: notebook dividido explicitamente nas sete fases, com execução e visualizações.
- `analise_usina.py`: pipeline completo, reproduzível e comentado.
- `resultados/`: EDA, resumo executivo, métricas de modelos, relatórios, reconciliação diária de energia, PR por inversor/dia, ranking, diagnóstico e perdas por inversor. Os gráficos e matrizes de confusão são gerados localmente ao executar o notebook.
- `data/`: CSVs fornecidos para execução local. Não os envie ao GitHub; ultrapassam o limite de tamanho indicado pelo enunciado.
- `roteiro_video_7min.md`: roteiro de apresentação, não substitui a gravação obrigatória.

## Como executar

Requer Python 3.10 ou superior.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python analise_usina.py
jupyter lab projeto_usina_solar.ipynb
```

Mantenha os três CSVs em `data/` com os nomes originais. Se baixar os arquivos da pasta do curso, copie-os para essa pasta antes da execução. O projeto usa subamostragem aleatória manual, equivalente ao Random Under Sampling, para não depender de instalação adicional do imbalanced-learn. Toda aleatoriedade usa `random_state=42`.

## Dados e execução no GitHub

O enunciado informa que o link de download dos dados será publicado pelo professor. **Esse link não está no PDF enviado**; substitua este texto pelo link oficial quando estiver disponível. O ZIP de entrega deste trabalho contém uma cópia local dos CSVs para facilitar a execução, mas o repositório Git deve mantê-los fora do versionamento, como previsto em `.gitignore`.

Repositório público: [github.com/Barossi1989/projeto-usina-solar-senai](https://github.com/Barossi1989/projeto-usina-solar-senai). O histórico já contém commits semânticos e branches de EDA, modelagem e performance integradas à `main`, além da atualização documental. Para continuar o versionamento, use branches por etapa e registre mudanças reais antes de integrá-las à `main`.

## Dicionário dos atributos derivados

| Atributo | Cálculo / definição | Uso |
|---|---|---|
| `potencia_instalada_kwp` | Mediana por PSKEY de `DAILYYIELDTHEORETICAL / SLOPEDAILYIRRADIATION`, usando irradiação diária > 500 Wh/m² | Normalização e modelo de regressão |
| `potencia_ativa_kw` | `TOTALACTIVEPOWER / 1000` | Variável resposta da regressão e cálculo do PR |
| `pr_intervalo` | Potência ativa / (potência instalada × POA / 1000), somente POA ≥ 200 W/m² | Diagnóstico do intervalo |
| `baixa_performance` | 1 se `pr_intervalo < 0,70`; caso contrário 0 | Alvo do classificador |
| `hora_decimal` | hora + minuto/60 de `DEVICETIME` | Preditora temporal |
| `energia_intervalo_kwh` | Potência ativa em kW × 1/12 h | Integração de energia e perdas |

## Decisões de preparação

A estação inclui uma linha de texto `N row(s) affected` após os registros, removida pela falta de timestamp. Colunas totalmente vazias/constantes são eliminadas; `PRADIATIONH` é descartada por falta de definição confiável. Não se imputa mediana em irradiância: isso inventaria sol em períodos sem observação. O código de erro inteiro e valores físicos fora do limite de potência/irradiância são convertidos em nulos. Nulos de preditoras são removidos somente das amostras de modelagem, com as métricas de nulos preservadas no inventário EDA. A irradiância noturna próxima de zero é zerada, e as avaliações de PR restringem-se a POA ≥ 200 W/m².

## Links exigidos no AVA

1. URL pública do repositório GitHub: https://github.com/Barossi1989/projeto-usina-solar-senai
2. URL pública do vídeo de até 7 minutos (Google Drive ou YouTube, modo leitor): **gravar e inserir**.

Prazo descrito no enunciado: 25/01/2027, até 22h. Confirme data e regras no AVA antes do envio.
