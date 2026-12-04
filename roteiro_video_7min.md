# Roteiro para gravação — até 7 minutos

**0:00–0:40 | Problema e fontes**  
“Este projeto estima perdas de uma usina solar em outubro de 2026 e testa um alerta automático. Integrei a telemetria de 20 inversores com a estação meteorológica pelo horário e validei os totais com o resumo diário do SCADA.”

**0:40–1:35 | EDA e tratamento**  
Mostrar o histograma POA, série diária e boxplot. Explicar que o CSV meteorológico tinha uma linha de rodapé, que a irradiância noturna foi mantida como zero, e que não foi usada mediana para preencher irradiância. Campos sem definição como PRADIATIONH foram descartados. Nulos das preditoras foram removidos somente na modelagem.

**1:35–2:35 | Performance e correlação**  
Mostrar correlação energia-irradiação (r=0,990) e o mapa `resultados/mapa_pr_diario.png`. Destacar inversores 1_9_3, 1_4_2 e 1_7_3; 1_9_3 teve PR 0,658, disponibilidade 89,1% e temperatura interna média 56,8 °C. Dizer que estes são sinais de inspeção, não diagnóstico causal confirmado. Mostrar o sinal sistêmico em 14/10.

**2:35–3:35 | Regressão e perdas**  
Explicar que a regressão foi treinada apenas com POA ≥200 e intervalos não classificados como baixa performance, usando clima, hora e potência DC instalada. Correntes/potência ativa e contadores não entram porque carregam diretamente o resultado ou vazariam o alvo. A árvore com profundidade 12 teve RMSE de teste 1,48 kW e a perda estimada do mês foi 12.257 kWh ou R$6.128,49.

**3:35–5:20 | Detector e overfitting**  
Explicar que o alvo é PR<0,70. O classificador usa variáveis meteorológicas, hora, telemetria não geradora e One-Hot do inversor; o split foi estratificado, o teste permaneceu com prevalência real e somente o treino foi subamostrado. Mostrar as métricas por K e profundidade e as matrizes. A árvore ilimitada teve F1 de teste 0,869 e custo estimado de R$160,37; o KNN k=3 teve custo R$262,18.

**5:20–6:25 | Veredito financeiro**  
Um falso negativo custa em média R$1,48 no modelo, mais que R$0,60 do falso positivo. No teste, porém, a árvore teve menor custo total. Recomendar árvore para piloto supervisionado, acompanhando falsos negativos e recalibrando com novos meses. Alertar que o custo por intervalo não soma a repetição diária da falha.

**6:25–7:00 | Limitações e encerramento**  
Mencionar amostra de um mês, divisão aleatória potencialmente otimista por haver intervalos próximos nos dois conjuntos, e que temperatura/PR apontam hipóteses que precisam de inspeção técnica. Mostrar o README com link do repositório e encerrar.
